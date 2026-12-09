"""性能基准与尾延迟/内存/告警回执采集。

口径（与任务验收规格逐条对应）：
  - 固定 CPU、单线程：进程启动即把亲和性收敛到一个 CPU；原生内核本身单线程，
    并记录 OMP/BLAS 线程环境变量。
  -  workload：32,768 窗 × 32 个有效 FP64 读数；连续组与跨步组是同一逻辑输入
    的两种物理布局（同一批 FP64 值）。
  - 对比：Python 经 ctypes 正常调用 C++ 产物（NativeKernel.compute，含描述符
    整理、单次批量交接、结果物化） vs 纯解释器标量基线
    （reference.scalar_process_buffer，含逐窗视图整理与同构稳定统计）。
    计时区间均覆盖“输入整理 + 计算 + 返回结果”。
  - 预热 5 次后每组至少重复 5 次（实际 21 次），取中位数计算加速比；
    连续/跨步两组中位数加速比均须 >= 5。
  - 记录两组（及各后端）的 p50/p95/p99/max 尾延迟样本；
    用 /proc VmRSS 基线 + ru_maxrss 估算额外常驻峰值，上限 64 MiB。
  - 基准负载走真实 AcquisitionService + AlarmLedger，落实际告警回执 JSONL，
    并在连续/跨步两组间验证幂等去重。
"""
from __future__ import annotations

import hashlib
import gc
import json
import math
import os
import platform
import resource
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .dataset import make_bench_workload
from .model import AlarmLedger
from .native import LIB_PATH, NativeKernel, native_available
from .pipeline import AcquisitionService
from .reference import scalar_process_buffer

N_WINDOWS = 32768
READINGS_PER_WINDOW = 32
WARMUP = 5
REPEATS = 21
SPEEDUP_GATE = 5.0
EXTRA_RSS_LIMIT_MIB = 64.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def pin_single_cpu() -> int | None:
    """把当前进程亲和性收敛到当前允许的第一个 CPU（固定单核测试）。"""
    if not hasattr(os, "sched_getaffinity"):
        return None
    allowed = sorted(os.sched_getaffinity(0))
    target = allowed[0]
    try:
        os.sched_setaffinity(0, {target})
    except OSError:
        return None
    return target


def rss_kb() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, math.ceil(p * len(sorted_values)) - 1))
    return sorted_values[idx]


def timing_block(samples_s: list[float]) -> dict:
    ms = [s * 1000.0 for s in samples_s]
    ordered = sorted(ms)
    return {
        "median_ms": statistics.median(ms),
        "p50_ms": percentile(ordered, 0.50),
        "p95_ms": percentile(ordered, 0.95),
        "p99_ms": percentile(ordered, 0.99),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "mean_ms": statistics.fmean(ms),
        "stdev_ms": statistics.pstdev(ms) if len(ms) > 1 else 0.0,
        "samples_ms": [round(v, 6) for v in ms],
        "repeats": len(ms),
    }


def _time_repeats(fn, warmup: int = WARMUP, repeats: int = REPEATS) -> list[float]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return samples


def _cross_check(native_results, scalar_results) -> dict:
    assert len(native_results) == len(scalar_results)
    max_abs = 0.0
    max_rel = 0.0
    alarm_mismatch = 0
    quality_mismatch = 0
    for a, b in zip(native_results, scalar_results):
        if a.quality != b.quality:
            quality_mismatch += 1
        if a.alarm_level != b.alarm_level:
            alarm_mismatch += 1
        if a.quality == 0:
            da = abs(a.strength - b.strength)
            max_abs = max(max_abs, da)
            if b.strength != 0.0:
                max_rel = max(max_rel, da / abs(b.strength))
            elif a.strength != 0.0:
                max_rel = max(max_rel, float("inf"))
    return {
        "windows": len(native_results),
        "max_strength_abs_diff": max_abs,
        "max_strength_rel_diff": max_rel if max_rel != float("inf") else None,
        "quality_mismatches": quality_mismatch,
        "alarm_mismatches": alarm_mismatch,
        "native_alarms": sum(r.alarm_level for r in native_results),
        "scalar_alarms": sum(r.alarm_level for r in scalar_results),
        "ok": quality_mismatch == 0 and alarm_mismatch == 0 and max_rel < 1e-12,
    }


def collect_environment(pinned_cpu: int | None, kernel: NativeKernel | None) -> dict:
    aff = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    artifact = LIB_PATH
    sha = None
    size = None
    if artifact.exists():
        h = hashlib.sha256()
        with artifact.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
        size = artifact.stat().st_size
    return {
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "affinity_after_pin": aff,
        "pinned_cpu": pinned_cpu,
        "single_threaded_kernel": True,
        "thread_env": {
            k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                          "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
        "native_artifact": {
            "path": str(artifact),
            "exists": artifact.exists(),
            "size_bytes": size,
            "sha256": sha,
            "kernel_version": kernel.version if kernel else None,
        },
    }


def run_benchmark(reports_dir: str | Path = "reports") -> dict:
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    receipts_path = reports / "bench_alarm_receipts.jsonl"
    report_path = reports / "benchmark_report.json"

    pinned_cpu = pin_single_cpu()
    baseline_rss_kb = rss_kb()

    if not native_available():
        raise RuntimeError(f"原生库不存在: {LIB_PATH}；请先运行 `make native`")
    kernel = NativeKernel()

    wl = make_bench_workload(N_WINDOWS, READINGS_PER_WINDOW)

    # ---- 原生 vs 纯标量 的 FP64 同范围对照（计时前，逐组进行并立即释放，
    #      避免四份 32768 结果列表同时驻留推高内存峰值）----
    cross = {}
    for group, vbuf, vspecs in (
        ("contiguous", wl.values_contig, wl.specs_contig),
        ("strided", wl.values_strided, wl.specs_strided),
    ):
        nc = kernel.compute(vbuf, vspecs)
        sc = scalar_process_buffer(vbuf, vspecs, materialize_views=True)
        cross[group] = _cross_check(nc, sc)
        del nc, sc
        gc.collect()

    # ---- 计时：每个被比较的端到端函数各自包含整理+计算+返回 ----
    samples = {
        "native_contig": _time_repeats(
            lambda: kernel.compute(wl.values_contig, wl.specs_contig)),
        "scalar_views_contig": _time_repeats(
            lambda: scalar_process_buffer(wl.values_contig, wl.specs_contig,
                                          materialize_views=True)),
        "scalar_direct_contig": _time_repeats(
            lambda: scalar_process_buffer(wl.values_contig, wl.specs_contig,
                                          materialize_views=False)),
        "native_strided": _time_repeats(
            lambda: kernel.compute(wl.values_strided, wl.specs_strided)),
        "scalar_views_strided": _time_repeats(
            lambda: scalar_process_buffer(wl.values_strided, wl.specs_strided,
                                          materialize_views=True)),
        "scalar_direct_strided": _time_repeats(
            lambda: scalar_process_buffer(wl.values_strided, wl.specs_strided,
                                          materialize_views=False)),
    }

    blocks = {k: timing_block(v) for k, v in samples.items()}

    def ratio(base_key: str, nat_key: str) -> float:
        return blocks[base_key]["median_ms"] / blocks[nat_key]["median_ms"]

    speedups = {
        "contiguous": {
            "vs_scalar_baseline_views": ratio("scalar_views_contig", "native_contig"),
            "vs_scalar_direct": ratio("scalar_direct_contig", "native_contig"),
        },
        "strided": {
            "vs_scalar_baseline_views": ratio("scalar_views_strided", "native_strided"),
            "vs_scalar_direct": ratio("scalar_direct_strided", "native_strided"),
        },
    }
    gate = {
        "contiguous_speedup_vs_baseline": speedups["contiguous"]["vs_scalar_baseline_views"],
        "strided_speedup_vs_baseline": speedups["strided"]["vs_scalar_baseline_views"],
        "threshold": SPEEDUP_GATE,
        "contiguous_pass": speedups["contiguous"]["vs_scalar_baseline_views"] >= SPEEDUP_GATE,
        "strided_pass": speedups["strided"]["vs_scalar_baseline_views"] >= SPEEDUP_GATE,
    }

    # ---- 实际告警回执：真实服务 + 持久幂等账本；连续组先落账，跨步组重放同批。
    #      大批量账本仅保留去重键，回执正本逐行写入 JSONL，控制常驻内存。----
    ledger = AlarmLedger(receipts_path, reset=True, retain_receipts=False)
    svc = AcquisitionService(backend="native", ledger=ledger, native_kernel=kernel)
    res_c, rec_c = svc.ingest(wl.values_contig, wl.specs_contig,
                              batch_id="bench-contiguous-32768x32")
    contig_alarms = sum(r.alarm_level for r in res_c)
    del res_c
    res_s, rec_s = svc.ingest(wl.values_strided, wl.specs_strided,
                              batch_id="bench-strided-32768x32")
    strided_alarms = sum(r.alarm_level for r in res_s)
    del res_s
    ledger_unique = ledger.unique_count
    ledger.close()
    gc.collect()

    # 回执样例直接从 JSONL 正本读取（轻量账本不驻留全部回执对象）
    sample_receipts = []
    try:
        with receipts_path.open("r", encoding="utf-8") as fh:
            for _ in range(3):
                line = fh.readline().strip()
                if line:
                    sample_receipts.append(json.loads(line))
    except OSError:
        pass

    receipt_summary = {
        "receipts_path": str(receipts_path),
        "contiguous_alarm_windows": contig_alarms,
        "contiguous_receipts_written": len(rec_c),
        "strided_alarm_windows": strided_alarms,
        "strided_receipts_written": len(rec_s),
        "ledger_unique_receipts": ledger_unique,
        "dedup_cross_layout_ok": len(rec_s) == 0
        and ledger_unique == len(rec_c),
        "sample_receipts": sample_receipts,
    }

    # ---- 内存：全阶段结束后取进程峰值常驻，相对基准样本计额外增量 ----
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    extra_peak_mib = max(peak_rss_kb - baseline_rss_kb, 0) / 1024.0
    memory = {
        "baseline_vm_rss_mib": round(baseline_rss_kb / 1024.0, 2),
        "process_peak_rss_mib": round(peak_rss_kb / 1024.0, 2),
        "extra_peak_rss_mib": round(extra_peak_mib, 2),
        "extra_limit_mib": EXTRA_RSS_LIMIT_MIB,
        "workload_buffers_mib": round(
            (len(wl.values_contig) + len(wl.values_strided)) * 8 / 1024 / 1024, 2),
        "measurement": "ru_maxrss(peak) minus VmRSS sampled after interpreter/imports, before workload",
        "pass": extra_peak_mib <= EXTRA_RSS_LIMIT_MIB,
    }

    failures = []
    if not gate["contiguous_pass"]:
        failures.append(f"连续组加速比 {gate['contiguous_speedup_vs_baseline']:.2f}x < 5")
    if not gate["strided_pass"]:
        failures.append(f"跨步组加速比 {gate['strided_speedup_vs_baseline']:.2f}x < 5")
    if not memory["pass"]:
        failures.append(f"额外常驻峰值 {memory['extra_peak_rss_mib']} MiB > 64 MiB")
    for grp, ck in cross.items():
        if not ck["ok"]:
            failures.append(f"{grp} 原生/标量对照不一致: {ck}")
    if not receipt_summary["dedup_cross_layout_ok"]:
        failures.append("基准两组告警回执跨布局去重失败")

    report = {
        "stage": "bench",
        "generated_at": _now_iso(),
        "ok": not failures,
        "failures": failures,
        "methodology": {
            "workload": "32768 windows x 32 valid FP64 readings",
            "timed_region": "input organization (descriptor packing / view materialization) + kernel compute + result materialization",
            "warmup_repeats": WARMUP,
            "measured_repeats": REPEATS,
            "speedup_definition": "median pure-interpreter scalar baseline ms / median native ctypes ms",
            "baseline_backend": "acq.reference.scalar_process_buffer(materialize_views=True), anchor-shift compensated scalar",
            "native_backend": "acq.native.NativeKernel -> build/libacq_kernel.so (C++17)",
            "cpu_policy": "single pinned CPU, single-threaded kernel",
        },
        "environment": collect_environment(pinned_cpu, kernel),
        "cross_check": cross,
        "groups": {
            "contiguous": {
                "native": blocks["native_contig"],
                "scalar_baseline_views": blocks["scalar_views_contig"],
                "scalar_direct_indexed": blocks["scalar_direct_contig"],
                "speedup_vs_baseline": speedups["contiguous"]["vs_scalar_baseline_views"],
                "speedup_vs_direct_scalar": speedups["contiguous"]["vs_scalar_direct"],
                "gate_threshold": SPEEDUP_GATE,
                "gate_pass": gate["contiguous_pass"],
            },
            "strided": {
                "native": blocks["native_strided"],
                "scalar_baseline_views": blocks["scalar_views_strided"],
                "scalar_direct_indexed": blocks["scalar_direct_strided"],
                "speedup_vs_baseline": speedups["strided"]["vs_scalar_baseline_views"],
                "speedup_vs_direct_scalar": speedups["strided"]["vs_scalar_direct"],
                "gate_threshold": SPEEDUP_GATE,
                "gate_pass": gate["strided_pass"],
            },
        },
        "gate": gate,
        "memory": memory,
        "alarm_receipts": receipt_summary,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    return report
