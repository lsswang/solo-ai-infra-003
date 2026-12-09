"""验收阶段编排与汇总。

阶段：
  run_build         调用 make 构建 C++ 共享库与原生自检程序，落 build_report.json
  run_selftest      运行 build/acq_native_selftest，落 selftest_report.json
  run_correctness   本地高精度数值对照 + 布局/倒序/非连续 + 坏窗隔离 +
                    单位换算往返 + 进程内拆批/重复投递去重，落 numerical_report.json
  run_replay_stage  告警场景分块投递 + 持久账本重放（CLI replay 调用两次）
  aggregate         读取全部阶段 JSON，独立把关并生成 acceptance_report.{json,md}
  run_all           `python -m acq.cli accept` 的一键等价路径
"""
from __future__ import annotations

import array
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from . import bench as bench_mod
from .dataset import chunked, layout_variants, make_layout_windows
from .model import AlarmLedger, load_thresholds
from .native import LIB_PATH, NativeKernel
from .pipeline import AcquisitionService
from .reference import (
    decimal_relative_error,
    high_precision_stats,
    legacy_naive_stats,
    scalar_process_buffer,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "thresholds.json"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")


def load_channels() -> list[dict]:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)["channels"]


class CheckCollector:
    def __init__(self):
        self.checks: list[dict] = []
        self.failures: list[str] = []

    def check(self, name: str, ok: bool, **metrics) -> bool:
        rec = {"name": name, "pass": bool(ok), **metrics}
        self.checks.append(rec)
        if not ok:
            self.failures.append(name)
        return bool(ok)

    def as_list(self) -> list[dict]:
        return self.checks


# ---------------------------------------------------------------------------
# 构建与原生自检
# ---------------------------------------------------------------------------

def run_build(reports_dir: str | Path = "reports") -> dict:
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    log_path = reports / "native_build.log"
    proc = subprocess.run(
        ["make", "-C", str(ROOT), "all"],
        capture_output=True, text=True,
        env={**os.environ, "CXXFLAGS": os.environ.get(
            "CXXFLAGS", "-O3 -std=c++17 -Wall -Wextra -Wpedantic -fPIC -DNDEBUG")},
    )
    log_path.write_text(
        f"$ make -C {ROOT} all\n\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}",
        encoding="utf-8")
    artifact = LIB_PATH
    sha = None
    size = None
    if artifact.exists():
        import hashlib
        h = hashlib.sha256()
        with artifact.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
        size = artifact.stat().st_size
    report = {
        "stage": "build", "generated_at": _now(),
        "ok": proc.returncode == 0 and artifact.exists(),
        "command": f"make -C {ROOT} all",
        "returncode": proc.returncode,
        "log": str(log_path),
        "native_artifact": {"path": str(artifact), "exists": artifact.exists(),
                            "size_bytes": size, "sha256": sha},
        "selftest_binary": str(ROOT / "build" / "acq_native_selftest"),
        "tail": (proc.stdout + proc.stderr)[-2000:],
    }
    write_json(reports / "build_report.json", report)
    return report


def run_selftest(reports_dir: str | Path = "reports") -> dict:
    reports = Path(reports_dir)
    bin_path = ROOT / "build" / "acq_native_selftest"
    log_path = reports / "native_selftest.log"
    if not bin_path.exists():
        run_build(reports)
    proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
    output = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    log_path.write_text(output, encoding="utf-8")
    ok = proc.returncode == 0 and "NATIVE_SELFTEST_OK" in proc.stdout
    report = {
        "stage": "selftest", "generated_at": _now(), "ok": ok,
        "binary": str(bin_path), "returncode": proc.returncode,
        "marker": "NATIVE_SELFTEST_OK" if "NATIVE_SELFTEST_OK" in proc.stdout else None,
        "log": str(log_path), "output_tail": output[-3000:],
    }
    write_json(reports / "selftest_report.json", report)
    return report


# ---------------------------------------------------------------------------
# 正确性总阶段
# ---------------------------------------------------------------------------

def run_correctness(reports_dir: str | Path = "reports") -> dict:
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    cc = CheckCollector()
    kernel = NativeKernel()

    # ---- 1) 高精度数值对照（全部 NumericCase 一批送入原生内核）----
    from .dataset import make_numeric_cases
    cases = make_numeric_cases()
    buf = array.array("d")
    specs = []
    offset = 0
    for c in cases:
        buf.extend(c.readings)
        specs.append(
            # 用 model.WindowSpec 正式描述符
            _spec(c.point_id, c.window_id, len(c.readings), 1, offset, c.threshold)
        )
        offset += len(c.readings)
    results = kernel.compute(buf, specs)
    # 同一批用纯解释器标量后端再算一遍：两条独立 FP64 实现的告警判定必须一致
    scalar_case_results = scalar_process_buffer(buf, specs, materialize_views=True)
    by_name = {c.name: r for c, r in zip(cases, results)}

    cat_stats: dict[str, dict] = {}
    case_records = []
    max_center_rel = 0.0
    max_strength_rel = 0.0
    zero_strength_cases = 0
    zero_strength_exact = 0
    far_ref_alarm_mismatch = 0
    native_scalar_alarm_mismatch = 0
    expected_alarm_fail = []
    near_boundary_notes = []

    for idx, (c, r) in enumerate(zip(cases, results)):
        mean_d, std_d = high_precision_stats(c.readings)
        ce = decimal_relative_error(r.center, mean_d)
        se = decimal_relative_error(r.strength, std_d)
        max_center_rel = max(max_center_rel, ce)
        max_strength_rel = max(max_strength_rel, se)
        if std_d == 0:
            zero_strength_cases += 1
            if r.strength == 0.0:
                zero_strength_exact += 1
        thr_d = Decimal(c.threshold)
        ref_alarm = bool(std_d >= thr_d)
        # 阈值与高精度强度的相对间距；小于 1e-10 视为 1-ULP 级贴边界，
        # FP64 服务按 strength_fp64 >= threshold_fp64 裁决即为规格语义，
        # 这种亚 ULP 分歧由幂次二精确边界三元组单独严格覆盖。
        gap = abs(std_d - thr_d) / max(abs(std_d), Decimal("1e-300"))
        alarm_match_ref = (r.alarm_level == int(ref_alarm))
        if not alarm_match_ref:
            if gap > Decimal("1e-10"):
                far_ref_alarm_mismatch += 1
            else:
                near_boundary_notes.append({
                    "name": c.name, "kernel_alarm": r.alarm_level,
                    "decimal_ref_alarm": int(ref_alarm),
                    "relative_gap": float(gap)})
        if r.alarm_level != scalar_case_results[idx].alarm_level:
            native_scalar_alarm_mismatch += 1
        if c.expected_alarm is not None and r.alarm_level != int(c.expected_alarm):
            expected_alarm_fail.append(c.name)
        st = cat_stats.setdefault(c.category, {
            "count": 0, "max_center_rel_err": 0.0, "max_strength_rel_err": 0.0})
        st["count"] += 1
        st["max_center_rel_err"] = max(st["max_center_rel_err"], ce)
        st["max_strength_rel_err"] = max(st["max_strength_rel_err"], se)
        case_records.append({
            "name": c.name, "category": c.category,
            "center": r.center, "strength": r.strength,
            "ref_center": float(mean_d), "ref_strength": float(std_d),
            "center_rel_err": ce, "strength_rel_err": se,
            "kernel_alarm": r.alarm_level, "reference_alarm": int(ref_alarm),
            "scalar_alarm": scalar_case_results[idx].alarm_level,
            "expected_alarm": c.expected_alarm,
            "alarm_matches_reference": alarm_match_ref,
            "boundary_relative_gap": float(gap),
        })

    cc.check("numeric_reference_rel_error_le_1e-8",
             max_strength_rel <= 1e-8 and max_center_rel <= 1e-8,
             max_strength_rel_err=max_strength_rel,
             max_center_rel_err=max_center_rel,
             tolerance=1e-8, case_count=len(cases), categories=cat_stats)
    cc.check("zero_reference_strength_output_exactly_zero",
             zero_strength_exact == zero_strength_cases and zero_strength_cases > 0,
             zero_ref_cases=zero_strength_cases, exact_zero_outputs=zero_strength_exact)
    cc.check("alarm_boundary_and_cross_impl_decisions",
             not expected_alarm_fail
             and native_scalar_alarm_mismatch == 0
             and far_ref_alarm_mismatch == 0,
             explicit_expected_failures=expected_alarm_fail,
             native_vs_scalar_alarm_mismatches=native_scalar_alarm_mismatch,
             far_from_boundary_ref_mismatches=far_ref_alarm_mismatch,
             near_ulp_boundary_notes=near_boundary_notes,
             note="精确边界（阈值=幂次二强度及上下 1 ULP）由 expected_alarm 严格断言；"
                  "全部用例原生/标量告警一致；远离边界窗与 Decimal 裁判一致")

    # ---- 2) 大底值加底等价性 ----
    equiv_violations = []
    equiv_groups = {}
    for c in cases:
        if c.equiv_group:
            equiv_groups.setdefault(c.equiv_group, []).append(c.name)
    for group, names in equiv_groups.items():
        # 每组 4 个：perturb/thr0, baseline/thr0, perturb/thr_far, baseline/thr_far
        def res_of(suffix_key):
            for n in names:
                if suffix_key in n:
                    return by_name[n]
            raise KeyError(suffix_key)
        p0 = res_of("perturb_only_thr0")
        b0 = res_of("with_baseline_thr0")
        pf = res_of("perturb_only_thr_far")
        bf = res_of("with_baseline_thr_far")
        for tag, a, b in (("thr0", p0, b0), ("thr_far", pf, bf)):
            denom = max(abs(a.strength), abs(b.strength), 1e-300)
            rel = abs(a.strength - b.strength) / denom
            if rel > 1e-12 or a.alarm_level != b.alarm_level:
                equiv_violations.append({"group": group, "pair": tag,
                                         "rel_diff": rel,
                                         "alarms": [a.alarm_level, b.alarm_level]})
    cc.check("stable_baseline_addition_equivalence",
             not equiv_violations, violations=equiv_violations,
             group_count=len(equiv_groups))

    # ---- 3) 极小波动未被归零（ULP 网格 + 地板扰动）----
    tiny = [r for c, r in zip(cases, results)
            if c.category in ("tiny_fluctuation", "large_baseline")
            and c.expect_strength is not None or c.category == "tiny_fluctuation"]
    zeroed = [c.name for c, r in zip(cases, results)
              if c.category == "tiny_fluctuation" and not (r.strength > 0.0)]
    tiny_max_err = max(
        (decimal_relative_error(r.strength, high_precision_stats(c.readings)[1])
         for c, r in zip(cases, results) if c.category == "tiny_fluctuation"),
        default=0.0)
    cc.check("tiny_representable_fluctuation_not_zeroed",
             not zeroed and tiny_max_err <= 1e-8,
             zeroed_windows=zeroed, tiny_max_strength_rel_err=tiny_max_err)

    # ---- 4) 旧朴素算法回归反证（证明现场 bug 可复现，交付算法已修复）----
    legacy_evidence = []
    legacy_bug_reproduced = False
    probe_names = [n for n in by_name
                    if "with_baseline_thr0" in n or n.startswith("ulp_grid_B1000")
                    or n.startswith("ulp_grid_B1e12")]
    for name in probe_names[:12]:
        c = next(x for x in cases if x.name == name)
        _, ref_std = high_precision_stats(c.readings)
        _, leg_std = legacy_naive_stats(c.readings)
        lerr = decimal_relative_error(leg_std, ref_std)
        bug = (ref_std > 0 and (leg_std == 0.0 or lerr > 1e-8))
        legacy_bug_reproduced |= bug
        legacy_evidence.append({"case": name, "ref_strength": float(ref_std),
                                 "legacy_strength": leg_std,
                                 "legacy_rel_err": lerr, "bug_reproduced": bug})
    cc.check("legacy_naive_cancellation_bug_reproduced_as_regression_witness",
             legacy_bug_reproduced, evidence=legacy_evidence[:8],
             note="旧 sum(x^2)/n-mean^2 在大底值小扰动下归零/失真；交付内核不使用该公式")

    # ---- 5) 布局 / 倒序 / 乱序 / 非连续 不变性与身份对应 ----
    lw = make_layout_windows()
    variants = layout_variants(lw)
    canonical_name = "contiguous_dense"
    canon = {(r.point_id, r.window_id): r
             for r in kernel.compute(*variants[canonical_name])}
    layout_report = {}
    layout_ok = True
    for vname, (vbuf, vspecs) in variants.items():
        if vname == canonical_name:
            layout_report[vname] = {"windows": len(vspecs), "max_stat_rel_diff": 0.0,
                                    "correspondence": True, "quality_alarm_match": True}
            continue
        vres = kernel.compute(vbuf, vspecs)
        vmap = {(r.point_id, r.window_id): r for r in vres}
        keys_ok = set(vmap) == set(canon) and len(vmap) == len(canon)
        max_rel = 0.0
        qa_match = True
        for key, cr in canon.items():
            vr = vmap.get(key)
            if vr is None:
                qa_match = False
                continue
            if vr.quality != cr.quality or vr.alarm_level != cr.alarm_level:
                qa_match = False
            if cr.quality == 0 and cr.strength != 0.0:
                max_rel = max(max_rel, abs(vr.strength - cr.strength) / abs(cr.strength))
                max_rel = max(max_rel, abs(vr.center - cr.center) / abs(cr.center))
            elif cr.strength == 0.0:
                if vr.strength != 0.0:
                    max_rel = max(max_rel, float("inf"))
        ok = keys_ok and qa_match and max_rel <= 1e-12
        layout_ok = layout_ok and ok
        layout_report[vname] = {
            "windows": len(vspecs), "key_correspondence": keys_ok,
            "quality_alarm_match": qa_match,
            "max_stat_rel_diff": None if max_rel == float("inf") else max_rel,
            "pass": ok,
        }
    # 标量直读在跨步布局上与原生对照
    s_planar = scalar_process_buffer(*variants["planar_strided"],
                                     materialize_views=False)
    n_planar = kernel.compute(*variants["planar_strided"])
    planar_cross_max = max(
        abs(a.strength - b.strength) / max(abs(b.strength), 1e-300)
        for a, b in zip(n_planar, s_planar) if a.quality == 0)
    cc.check("layout_reverse_shuffled_strided_noncontiguous_invariant",
             layout_ok and planar_cross_max <= 1e-12,
             variants=layout_report, scalar_vs_native_planar_max_rel=planar_cross_max)

    # ---- 6) 坏窗隔离 ----
    from .dataset import make_bad_windows_batch
    bad_buf, bad_specs, good_refs = make_bad_windows_batch()
    bad_res = kernel.compute(bad_buf, bad_specs)
    bad_scalar = scalar_process_buffer(bad_buf, bad_specs)
    expected_flags = [0, 0, 0, 0, 0, 0,
                      1, 2, 2, 2, 4, 4, 4]  # 6 好 + 空/NaN/+Inf/-Inf/越界/零步长/负计数
    bad_flag_ok = all(r.quality == q for r, q in zip(bad_res, expected_flags))
    bad_alarm_ok = all(r.alarm_level == 0 for r in bad_res[6:])
    good_errors = []
    for i, gw in enumerate(good_refs):
        md, sd = high_precision_stats(gw.readings)
        r = bad_res[i]
        good_errors.append(max(decimal_relative_error(r.center, md),
                               decimal_relative_error(r.strength, sd)))
    good_isolated = max(good_errors) <= 1e-8
    cross_flags = all(a.quality == b.quality and a.alarm_level == b.alarm_level
                      for a, b in zip(bad_res, bad_scalar))
    cc.check("empty_nonfinite_invalid_windows_flagged_and_isolated",
             bad_flag_ok and bad_alarm_ok and good_isolated and cross_flags,
             expected_flags=expected_flags,
             actual_flags=[r.quality for r in bad_res],
             actual_quality_names=[r.quality_name for r in bad_res],
             good_window_max_ref_rel_err=max(good_errors),
             scalar_native_flag_parity=cross_flags)

    # ---- 7) 安培->毫安->换回 单位往返（合格集严卡 + 转换边界证据集）----
    from .dataset import make_unit_scenario
    eligible, edge = make_unit_scenario()

    def _run_unit_group(group):
        """打包一组 UnitWindow 的 A 域与 mA 域缓冲并计算，返回逐窗证据。"""
        a_buf = array.array("d")
        a_specs = []
        m_buf = array.array("d")
        m_specs = []
        oa = om = 0
        for uw in group:
            a_buf.extend(uw.readings_a)
            a_specs.append(_spec(uw.point_id, uw.window_id, 32, 1, oa, uw.threshold_a))
            oa += 32
            y = tuple(x * 1000.0 for x in uw.readings_a)
            m_buf.extend(y)
            m_specs.append(_spec(uw.point_id, uw.window_id, 32, 1, om,
                                 uw.threshold_a * 1000.0))
            om += 32
        ra = kernel.compute(a_buf, a_specs)
        rm = kernel.compute(m_buf, m_specs)
        return ra, rm

    def _unit_evidence(group, ra, rm, *, strict_back_gate):
        ev = []
        max_back = 0.0
        max_ma = 0.0
        distinguishable = 0
        alarm_violations = []
        conversion_loss_max = 0.0
        for uw, r_a, r_m in zip(group, ra, rm):
            y = tuple(x * 1000.0 for x in uw.readings_a)
            mean_a, std_a = high_precision_stats(uw.readings_a)
            mean_m, std_m = high_precision_stats(y)
            # 转换本身的信息损失：把“转换后 FP64 值”的高精度统计缩回 A，
            # 与“原始 A FP64 值”的高精度统计之差（完美内核也无法消除）。
            loss = max(decimal_relative_error(mean_m / Decimal(1000), mean_a),
                       decimal_relative_error(std_m / Decimal(1000), std_a))
            conversion_loss_max = max(conversion_loss_max, loss)
            if len(set(y)) == len(set(uw.readings_a)) and len(set(y)) > 1 \
                    and max(y) - min(y) > 0:
                distinguishable += 1
            center_back = r_m.center / 1000.0
            strength_back = r_m.strength / 1000.0
            eb_c = decimal_relative_error(center_back, mean_a)
            eb_s = decimal_relative_error(strength_back, std_a)
            em = max(decimal_relative_error(r_m.center, mean_m),
                     decimal_relative_error(r_m.strength, std_m))
            max_back = max(max_back, eb_c, eb_s)
            max_ma = max(max_ma, em)
            alarm_back = int(strength_back >= uw.threshold_a)
            if not (r_a.alarm_level == r_m.alarm_level == alarm_back):
                alarm_violations.append({
                    "point_id": uw.point_id, "window_id": uw.window_id,
                    "direct_A": r_a.alarm_level, "in_mA": r_m.alarm_level,
                    "back_A": alarm_back})
            ev.append({"point_id": uw.point_id, "window_id": uw.window_id,
                       "back_rel_err": max(eb_c, eb_s),
                       "mA_ref_rel_err": em,
                       "conversion_loss_rel": loss,
                       "distinguishable": True})
        return {
            "windows": len(group), "distinguishable": distinguishable,
            "max_roundtrip_back_rel_err": max_back,
            "max_mA_vs_converted_ref_rel_err": max_ma,
            "max_conversion_intrinsic_loss_rel": conversion_loss_max,
            "alarm_violations": alarm_violations, "records": ev,
            "strict_back_gate": strict_back_gate,
        }

    res_a_e, res_m_e = _run_unit_group(eligible)
    elig_ev = _unit_evidence(eligible, res_a_e, res_m_e, strict_back_gate=True)
    res_a_g, res_m_g = _run_unit_group(edge)
    edge_ev = _unit_evidence(edge, res_a_g, res_m_g, strict_back_gate=False)

    unit_ok = (
        elig_ev["distinguishable"] == elig_ev["windows"]
        and elig_ev["max_roundtrip_back_rel_err"] <= 1e-8
        and elig_ev["max_mA_vs_converted_ref_rel_err"] <= 1e-8
        and not elig_ev["alarm_violations"]
        # 合格集的转换本征损失也必须远小于门限，证明样例确实“换算后变化可区分”
        and elig_ev["max_conversion_intrinsic_loss_rel"] <= 1e-9
        # 边界组：不坍缩、毫安域内核精确、告警仍由同一规则产出
        and edge_ev["distinguishable"] == edge_ev["windows"]
        and edge_ev["max_mA_vs_converted_ref_rel_err"] <= 1e-8
        and not edge_ev["alarm_violations"]
    )
    cc.check("unit_A_mA_roundtrip_eligible_samples_match_reference",
             unit_ok,
             eligible=({k: v for k, v in elig_ev.items() if k != "records"}),
             conversion_edge_group=({k: v for k, v in edge_ev.items() if k != "records"}),
             note="合格集按规格条件选取（换算后全部变化可区分且转换损失<1e-9），"
                  "换回 A 对原始 FP64 高精度参考 <=1e-8 且三路告警等价；"
                  "边界组仅作证：转换不坍缩、mA 域内核 <=1e-8")

    # 单位域旧算法反证（转换边界组的毫安大底值小扰动窗）
    unit_legacy_fail = 0
    unit_legacy_examples = []
    for uw in edge:
        y = tuple(x * 1000.0 for x in uw.readings_a)
        _, std_m = high_precision_stats(y)
        _, leg = legacy_naive_stats(y)
        lerr = decimal_relative_error(leg, std_m)
        if leg == 0.0 or lerr > 1e-8:
            unit_legacy_fail += 1
            if len(unit_legacy_examples) < 4:
                unit_legacy_examples.append({
                    "point_id": uw.point_id, "window_id": uw.window_id,
                    "ref_mA_strength": float(std_m), "legacy_mA_strength": leg,
                    "legacy_rel_err": lerr})
    cc.check("legacy_algorithm_unit_conversion_mismatch_witness",
             unit_legacy_fail > 0, legacy_failing_windows=unit_legacy_fail,
             examples=unit_legacy_examples,
             note="旧算法在毫安大底值小扰动上归零/失真，换算后强度与告警必然对不上")

    # ---- 8) 进程内拆批 + 重复投递 幂等去重 ----
    channels = load_channels()
    from .dataset import make_alarm_windows
    scenario = make_alarm_windows(channels)
    dedup_ledger_path = reports / "dedup_inprocess.jsonl"
    if dedup_ledger_path.exists():
        dedup_ledger_path.unlink()
    ledger = AlarmLedger(dedup_ledger_path)
    svc = AcquisitionService(backend="native", ledger=ledger, native_kernel=kernel)
    all_results = []
    for ci, chunk in enumerate(chunked(scenario, 7)):
        cbuf, cspecs = _pack_logical(chunk)
        res, _recs = svc.ingest(cbuf, cspecs, batch_id=f"inproc-split-{ci:02d}")
        all_results.extend(res)
    expected_alarms = sum(r.alarm_level for r in all_results)
    # 整场景重放（单批）
    full_buf, full_specs = _pack_logical(scenario)
    _, replay_recs = svc.ingest(full_buf, full_specs, batch_id="inproc-replay-full")
    # 同一批前 5 窗在一个批次内重复出现两次
    dup = scenario[:5] + scenario[:5]
    dup_buf, dup_specs = _pack_logical(dup)
    _, dup_recs = svc.ingest(dup_buf, dup_specs, batch_id="inproc-dup-in-batch")
    ledger_lines = sum(1 for _ in dedup_ledger_path.open("r", encoding="utf-8"))
    receipt_ids = [r.receipt_id for r in ledger.receipts]
    dedup_ok = (
        ledger.unique_count == expected_alarms
        and len(replay_recs) == 0 and len(dup_recs) == 0
        and ledger_lines == expected_alarms
        and len(set(receipt_ids)) == len(receipt_ids)
    )
    cc.check("split_batches_and_replay_no_duplicate_alarm",
             dedup_ok, scenario_windows=len(scenario),
             expected_alarm_windows=expected_alarms,
             ledger_unique_receipts=ledger.unique_count,
             ledger_jsonl_lines=ledger_lines,
             replay_new_receipts=len(replay_recs),
             dup_batch_new_receipts=len(dup_recs),
             unique_receipt_ids=len(set(receipt_ids)))
    ledger.close()

    report = {
        "stage": "numerics", "generated_at": _now(),
        "ok": not cc.failures, "failures": cc.failures,
        "kernel_version": kernel.version,
        "tolerance": 1e-8,
        "summary": {
            "numeric_cases": len(cases),
            "max_center_rel_err": max_center_rel,
            "max_strength_rel_err": max_strength_rel,
            "layout_variants": len(variants),
            "unit_eligible_windows": len(eligible),
            "unit_edge_windows": len(edge),
            "alarm_scenario_windows": len(scenario),
        },
        "category_metrics": cat_stats,
        "case_records": case_records,
        "checks": cc.as_list(),
    }
    write_json(reports / "numerical_report.json", report)
    return report


def _spec(pid, wid, count, stride, offset, threshold):
    from .model import WindowSpec
    return WindowSpec(pid, wid, count, stride, offset, threshold)


def _pack_logical(windows):
    """把 LogicalWindow 序列打包成 (array('d'), list[WindowSpec])。"""
    from .dataset import pack_contiguous
    return pack_contiguous(windows)


# ---------------------------------------------------------------------------
# 告警重放阶段（CLI replay；跨进程持久账本）
# ---------------------------------------------------------------------------

def run_replay_stage(reports_dir: str | Path, run_label: str,
                     ledger_path: str | Path,
                     report_path: str | Path | None = None,
                     chunk_size: int = 8) -> dict:
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(ledger_path)
    report_path = Path(report_path) if report_path else reports / f"replay_{run_label}.json"

    channels = load_channels()
    from .dataset import make_alarm_windows
    windows = make_alarm_windows(channels)

    ledger = AlarmLedger(ledger_path)  # 若文件已存在则加载既有键（重放去重）
    kernel = NativeKernel()
    svc = AcquisitionService(backend="native", ledger=ledger, native_kernel=kernel)

    batches = 0
    delivered = 0
    alarm_windows = 0
    new_receipts = 0
    for ci, chunk in enumerate(chunked(windows, chunk_size)):
        cbuf, cspecs = _pack_logical(chunk)
        res, recs = svc.ingest(cbuf, cspecs, batch_id=f"{run_label}-chunk-{ci:03d}")
        batches += 1
        delivered += len(res)
        alarm_windows += sum(r.alarm_level for r in res)
        new_receipts += len(recs)

    ledger_lines = sum(1 for _ in ledger_path.open("r", encoding="utf-8"))
    report = {
        "stage": "replay", "generated_at": _now(), "run_label": run_label,
        "ok": True,
        "ledger_path": str(ledger_path),
        "ledger_jsonl_lines": ledger_lines,
        "scenario_windows": len(windows),
        "batches": batches, "chunk_size": chunk_size,
        "windows_delivered": delivered,
        "alarm_windows_in_delivery": alarm_windows,
        "new_receipts_this_run": new_receipts,
        "ledger_unique_receipts": ledger.unique_count,
        "receipt_ids": [r.receipt_id for r in ledger.receipts],
    }
    ledger.close()
    write_json(report_path, report)
    return report


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def _load(name: str, reports: Path):
    p = reports / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def aggregate(reports_dir: str | Path = "reports") -> dict:
    reports = Path(reports_dir)
    build = _load("build_report.json", reports)
    selftest = _load("selftest_report.json", reports)
    numerics = _load("numerical_report.json", reports)
    bench = _load("benchmark_report.json", reports)
    replay1 = _load("replay_run1.json", reports)
    replay2 = _load("replay_run2.json", reports)

    failures: list[str] = []
    stage_status = {}

    stage_status["native_build"] = bool(build and build.get("ok"))
    if not stage_status["native_build"]:
        failures.append("原生构建阶段未通过或缺少 build_report.json")

    stage_status["native_selftest"] = bool(selftest and selftest.get("ok"))
    if not stage_status["native_selftest"]:
        failures.append("原生自检未通过或缺少 selftest_report.json")

    stage_status["numerical_crosscheck"] = bool(numerics and numerics.get("ok"))
    if not stage_status["numerical_crosscheck"]:
        failures.append("本地数值对照/布局/坏窗/单位/去重阶段存在失败项")

    stage_status["benchmark"] = bool(bench and bench.get("ok"))
    if bench:
        g = bench.get("gate", {})
        if not g.get("contiguous_pass"):
            failures.append("连续组中位数加速比未达 5x")
        if not g.get("strided_pass"):
            failures.append("跨步组中位数加速比未达 5x")
        if not bench.get("memory", {}).get("pass"):
            failures.append("额外常驻内存峰值超过 64 MiB")
    else:
        failures.append("缺少 benchmark_report.json")

    # 跨进程重放幂等
    replay_ok = False
    if replay1 and replay2:
        line_count = replay1.get("ledger_jsonl_lines")
        replay_ok = (
            replay1.get("new_receipts_this_run", 0) > 0
            and replay2.get("new_receipts_this_run") == 0
            and replay2.get("ledger_unique_receipts") == replay1.get("ledger_unique_receipts")
            and replay2.get("ledger_jsonl_lines") == line_count
        )
    stage_status["alarm_replay_idempotent"] = replay_ok
    if not replay_ok:
        failures.append("告警回执跨进程重放去重证据不完整（run1 应有新增，run2 应为 0）")

    overall = not failures
    report = {
        "schema": "acq-acceptance-report/1",
        "generated_at": _now(),
        "overall_pass": overall,
        "failures": failures,
        "stage_status": stage_status,
        "key_metrics": {
            "numeric_max_strength_rel_err": (numerics or {}).get("summary", {}).get(
                "max_strength_rel_err"),
            "bench": (bench or {}).get("groups"),
            "memory": (bench or {}).get("memory"),
            "replay_run1": {k: replay1.get(k) for k in (
                "scenario_windows", "alarm_windows_in_delivery",
                "new_receipts_this_run", "ledger_unique_receipts")} if replay1 else None,
            "replay_run2": {k: replay2.get(k) for k in (
                "new_receipts_this_run", "ledger_unique_receipts",
                "ledger_jsonl_lines")} if replay2 else None,
        },
        "artifacts": {
            "native_lib": str(LIB_PATH),
            "numerical_report": str(reports / "numerical_report.json"),
            "benchmark_report": str(reports / "benchmark_report.json"),
            "alarm_receipts_scenario": str(reports / "alarm_receipts.jsonl"),
            "bench_alarm_receipts": str(reports / "bench_alarm_receipts.jsonl"),
        },
    }
    write_json(reports / "acceptance_report.json", report)
    _write_markdown(reports / "acceptance_report.md", report, build, selftest,
                    numerics, bench, replay1, replay2)
    return report


def _fmt_ms(v):
    return f"{v:.2f}" if isinstance(v, (int, float)) else str(v)


def _write_markdown(path: Path, report: dict, build, selftest, numerics, bench,
                    replay1, replay2) -> None:
    lines = []
    lines.append("# 配电房采集验收报告")
    lines.append("")
    lines.append(f"- 生成时间：{report['generated_at']}")
    lines.append(f"- 总体结论：**{'PASS ✅' if report['overall_pass'] else 'FAIL ❌'}**")
    lines.append("")
    lines.append("## 阶段状态")
    lines.append("")
    lines.append("| 阶段 | 结果 |")
    lines.append("| --- | --- |")
    name_map = {
        "native_build": "真实原生构建 (C++17 → libacq_kernel.so)",
        "native_selftest": "原生内核自检 (NATIVE_SELFTEST_OK)",
        "numerical_crosscheck": "高精度数值对照 + 布局/坏窗/单位/拆批",
        "benchmark": "性能基准 (32768×32, 连续+跨步)",
        "alarm_replay_idempotent": "告警回执跨进程重放幂等",
    }
    for k, label in name_map.items():
        lines.append(f"| {label} | {'PASS' if report['stage_status'].get(k) else 'FAIL'} |")
    lines.append("")

    if numerics:
        s = numerics.get("summary", {})
        lines.append("## 本地数值对照（独立 Decimal 80 位参考，容差 1e-8）")
        lines.append("")
        lines.append(f"- 数值用例数：{s.get('numeric_cases')}；"
                     f"最大中心相对误差：`{s.get('max_center_rel_err'):.3e}`；"
                     f"最大强度相对误差：`{s.get('max_strength_rel_err'):.3e}`")
        lines.append(f"- 布局变体：{s.get('layout_variants')}；"
                     f"单位往返合格窗：{s.get('unit_eligible_windows')}"
                     f"（另有转换边界证据窗 {s.get('unit_edge_windows')}）；"
                     f"告警场景窗：{s.get('alarm_scenario_windows')}")
        lines.append("")
        lines.append("| 类别 | 用例数 | 最大强度相对误差 |")
        lines.append("| --- | ---: | ---: |")
        for cat, st in sorted((numerics.get("category_metrics") or {}).items()):
            lines.append(f"| {cat} | {st['count']} | {st['max_strength_rel_err']:.3e} |")
        lines.append("")

    if bench:
        lines.append("## 性能与尾延迟（单核固定，预热 5 次，实测 21 次取中位数）")
        lines.append("")
        lines.append("| 布局 | 原生中位 ms | 标量基线中位 ms | 加速比(对基线) | 加速比(对紧凑标量) | 原生 p95/p99 ms | 门槛 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for grp in ("contiguous", "strided"):
            g = bench["groups"][grp]
            n = g["native"]; b = g["scalar_baseline_views"]
            lines.append(
                f"| {grp} | {_fmt_ms(n['median_ms'])} | {_fmt_ms(b['median_ms'])} "
                f"| **{g['speedup_vs_baseline']:.2f}×** "
                f"| {g['speedup_vs_direct_scalar']:.2f}× "
                f"| {_fmt_ms(n['p95_ms'])} / {_fmt_ms(n['p99_ms'])} "
                f"| {'PASS' if g['gate_pass'] else 'FAIL'} (≥5×) |")
        m = bench.get("memory", {})
        lines.append("")
        lines.append(f"- 额外常驻内存峰值：**{m.get('extra_peak_rss_mib')} MiB** "
                     f"（上限 {m.get('extra_limit_mib')} MiB；进程峰值 "
                     f"{m.get('process_peak_rss_mib')} MiB，负载缓冲 "
                     f"{m.get('workload_buffers_mib')} MiB）")
        ar = bench.get("alarm_receipts", {})
        lines.append(f"- 基准实际告警回执：连续组 {ar.get('contiguous_receipts_written')} 条、"
                     f"跨步重放新增 {ar.get('strided_receipts_written')} 条、"
                     f"账本去重后 {ar.get('ledger_unique_receipts')} 条 → "
                     f"{'PASS' if ar.get('dedup_cross_layout_ok') else 'FAIL'}")
        env = bench.get("environment", {})
        lines.append(f"- 环境：{env.get('platform')} / {env.get('machine')} / "
                     f"Python {env.get('python_version')} / 绑定 CPU {env.get('pinned_cpu')} / "
                     f"内核 {env.get('native_artifact', {}).get('kernel_version')}")
        lines.append("")

    if replay1 and replay2:
        lines.append("## 告警回执与拆批/重放")
        lines.append("")
        lines.append(f"- 场景：{replay1.get('scenario_windows')} 窗 / "
                     f"{replay1.get('batches')} 批（每批 {replay1.get('chunk_size')} 窗），"
                     f"告警窗 {replay1.get('alarm_windows_in_delivery')} 个。")
        lines.append(f"- 第 1 次重放（新建账本）：新增回执 "
                     f"**{replay1.get('new_receipts_this_run')}** 条，"
                     f"JSONL {replay1.get('ledger_jsonl_lines')} 行。")
        lines.append(f"- 第 2 次重放（同一账本）：新增回执 "
                     f"**{replay2.get('new_receipts_this_run')}** 条，"
                     f"账本唯一回执 {replay2.get('ledger_unique_receipts')} 条。")
        lines.append("")

    if report["failures"]:
        lines.append("## 失败项")
        for f in report["failures"]:
            lines.append(f"- {f}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_all(reports_dir: str | Path = "reports") -> dict:
    """一键等价路径：构建 → 自检 → 数值 → 基准 → 两次重放 → 汇总。"""
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    if hasattr(os, "sched_getaffinity"):
        try:
            os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
        except OSError:
            pass
    run_build(reports)
    run_selftest(reports)
    run_correctness(reports)
    bench_mod.run_benchmark(reports)
    ledger = reports / "alarm_receipts.jsonl"
    if ledger.exists():
        ledger.unlink()
    run_replay_stage(reports, "run1", ledger, reports / "replay_run1.json")
    run_replay_stage(reports, "run2", ledger, reports / "replay_run2.json")
    return aggregate(reports)
