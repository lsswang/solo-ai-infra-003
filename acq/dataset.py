"""确定性验收数据生成（无外部数据、无随机种子依赖外部状态）。

覆盖验收要求的全部样本类别：
  - 大底值 + 极小/ULP 级扰动（含与扰动同格的可精确表示底值）
  - 小尺度波动、恒定窗、成对正负扰动、贴近告警边界（1 ULP 邻域）
  - 连续 / 乱序描述符 / 倒序读数 / 跨步平面 / 带间隙行 / 任意非连续布局
  - 空窗、NaN、±Inf、越界、零步长等坏窗
  - 安培↔毫安单位换算样例（换算后所有观测变化仍可区分）
  - 每路可配置阈值的告警场景（拆批/重放去重用）
  - 32,768×32 性能负载（连续组与跨步组同一逻辑输入）
"""
from __future__ import annotations

import array
import math
import random
from dataclasses import dataclass
from typing import Sequence

from .model import WindowSpec

SEED = 20261209

# 性能负载的每测点参数表（8 路循环）：稳定底值 / 扰动幅度 / 告警阈值
BENCH_BASES = (1000.0, 5000.0, 1.0, 1e-3, 1e6, 250.0, 0.0, 100000.0)
BENCH_AMPS = (1e-9, 1e-6, 0.01, 1e-7, 1e-3, 0.5, 1e-8, 1e-4)
BENCH_THRESHOLDS = (1e-10, 1e-5, 0.02, 1e-8, 1e-2, 1.0, 0.0, 1e-3)


def pow2(exp: int) -> float:
    return math.ldexp(1.0, exp)


def ulp(x: float) -> float:
    """FP64 在 x 所在二进区间的最小间距。"""
    return math.ldexp(1.0, math.frexp(abs(x))[1] - 53)


@dataclass(frozen=True)
class LogicalWindow:
    point_id: int
    window_id: int
    readings: tuple[float, ...]
    threshold: float


@dataclass(frozen=True)
class NumericCase:
    name: str
    category: str
    point_id: int
    window_id: int
    readings: tuple[float, ...]
    threshold: float
    expected_alarm: bool | None = None
    expect_strength: float | None = None
    equiv_group: str | None = None


@dataclass(frozen=True)
class UnitWindow:
    point_id: int
    window_id: int
    readings_a: tuple[float, ...]   # 安培域实际读入 FP64
    threshold_a: float               # 该测点安培域非负阈值


# ---------------------------------------------------------------------------
# 数值对照用例
# ---------------------------------------------------------------------------

def _pair_case(name, category, pid, wid, baseline, delta, threshold,
              expected_alarm=None, equiv_group=None) -> NumericCase:
    return NumericCase(
        name=name, category=category, point_id=pid, window_id=wid,
        readings=(baseline + delta, baseline - delta),
        threshold=threshold, expected_alarm=expected_alarm,
        expect_strength=delta, equiv_group=equiv_group,
    )


def make_numeric_cases() -> list[NumericCase]:
    cases: list[NumericCase] = []
    wid = 0

    # 1) 恒定读数：强度必须严格为 0、中心严格等于该值。
    for idx, b in enumerate((0.0, 1.0, pow2(-20), 1000.0, 1e6, 1e9, 1e12)):
        wid += 1
        cases.append(NumericCase(
            name=f"constant_B{b:g}", category="constant",
            point_id=100 + idx, window_id=wid, readings=(b,) * 32,
            threshold=0.01, expected_alarm=False, expect_strength=0.0,
        ))
    wid += 1
    cases.append(NumericCase(
        name="constant_threshold_zero_boundary", category="boundary",
        point_id=199, window_id=wid, readings=(250.0,) * 32,
        threshold=0.0, expected_alarm=True, expect_strength=0.0,
    ))

    # 2) 成对正负扰动 + 精确边界（阈值等于 d / 上 1 ULP / 下 1 ULP）。
    d1 = pow2(-40)  # 9.09e-13，B=1000 时为 8 ULP，B±d 均为可精确表示格点
    for tag, thr, exp in (
        ("at", d1, True),
        ("above_1ulp", math.nextafter(d1, math.inf), False),
        ("below_1ulp", math.nextafter(d1, 0.0), True),
    ):
        wid += 1
        cases.append(_pair_case(
            f"large_baseline_1000_d2^-40_{tag}", "large_baseline",
            201, wid, 1000.0, d1, thr, expected_alarm=exp))

    d2 = pow2(-10)
    for tag, thr, exp in (
        ("at", d2, True),
        ("above_1ulp", math.nextafter(d2, math.inf), False),
        ("below_1ulp", math.nextafter(d2, 0.0), True),
    ):
        wid += 1
        cases.append(_pair_case(
            f"extreme_baseline_1e12_d2^-10_{tag}", "large_baseline",
            202, wid, 1e12, d2, thr, expected_alarm=exp))

    # 3) 小尺度：基准 2^-20（约 9.5e-7），扰动 2^-30（约 9.3e-10）。
    cs = pow2(-20)
    ds = pow2(-30)
    for tag, thr, exp in (
        ("thr_zero", 0.0, True),
        ("at_d", ds, True),
        ("above_1ulp", math.nextafter(ds, math.inf), False),
    ):
        wid += 1
        cases.append(_pair_case(
            f"small_scale_c2^-20_d2^-30_{tag}", "small_scale",
            203, wid, cs, ds, thr, expected_alarm=exp))

    wid += 1
    cases.append(_pair_case(
        "zero_baseline_paired_d2^-20", "small_scale", 204, wid,
        0.0, pow2(-20), pow2(-20), expected_alarm=True))

    # 4) 同一扰动整体 + 可精确表示稳定底值的等价性组（32 读数、零和整数格扰动）。
    mpat = (4, -3, 2, -4, 1, -2, 3, -1, 2, -2, 1, -1, 3, -3, 0, 0,
            4, -4, 2, -2, 1, -1, 3, -3, 2, -2, 1, -1, 0, 0, 1, -1)
    assert sum(mpat) == 0 and len(mpat) == 32

    for group, (base, step) in {
        "equiv_B1000_grid2^-40": (1000.0, pow2(-40)),
        "equiv_B1e6_grid2^-30": (1e6, pow2(-30)),
    }.items():
        perturb = tuple(m * step for m in mpat)
        widened = tuple(base + m * step for m in mpat)  # base 与 step 同格，结果精确
        for variant, readings, thr, exp in (
            ("perturb_only_thr0", perturb, 0.0, True),
            ("with_baseline_thr0", widened, 0.0, True),
            ("perturb_only_thr_far", perturb, 1.0, False),
            ("with_baseline_thr_far", widened, 1.0, False),
        ):
            wid += 1
            cases.append(NumericCase(
                name=f"{group}_{variant}", category="baseline_equivalence",
                point_id=210 if "perturb_only" in variant else 211,
                window_id=wid, readings=readings, threshold=thr,
                expected_alarm=exp, equiv_group=group))

    # 5) ULP 级真实随机波动：底值网格上的整数 ULP 扰动，绝不能被归零。
    rng = random.Random(SEED + 1)
    for gi, base in enumerate((1000.0, 1e6, 1e12)):
        u = ulp(base)
        for rep in range(4):
            wid += 1
            ms = [rng.randint(-6, 6) for _ in range(32)]
            if not any(m != 0 for m in ms):
                ms[0] = 3
            readings = tuple(base + m * u for m in ms)
            cases.append(NumericCase(
                name=f"ulp_grid_B{base:g}_rep{rep}", category="tiny_fluctuation",
                point_id=220 + gi, window_id=wid, readings=readings,
                threshold=0.0, expected_alarm=True))

    # 6) 贴近告警边界的 32 读数工程窗（幅度取阈值的精确/邻域比例，带稳定底值）。
    for bi, (base, t) in enumerate(((12.5, 0.05), (400.0, 0.2), (0.001, 0.002), (5000.0, 1.0))):
        for tag, amp, exp in (
            ("well_below", t * 0.25, False),
            ("at_threshold_paired", t, None),       # 确定性计算后与参考裁决比对
            ("well_above", t * 2.0, True),
        ):
            wid += 1
            readings = tuple(
                (base + amp) if j % 2 == 0 else (base - amp) for j in range(32)
            )
            cases.append(NumericCase(
                name=f"boundary32_B{base:g}_T{t:g}_{tag}", category="boundary",
                point_id=230 + bi, window_id=wid, readings=readings,
                threshold=t, expected_alarm=exp))

    # 7) 常规现实尺度随机窗（多量级），全部参与 1e-8 裁判与告警裁决一致性检查。
    param_table = (
        (12.5, 0.02), (100.0, 0.5), (400.0, 0.01), (800.0, 2.0),
        (1500.0, 0.1), (1e-3, 1e-7), (1e-6, 1e-9), (250.0, 5e-4),
        (1e5, 1e-3), (5000.0, 1e-6), (0.5, 1e-4), (2000.0, 0.05),
    )
    for k in range(48):
        base, amp = param_table[k % len(param_table)]
        r = random.Random(SEED + 100 + k)
        readings = tuple(base + r.uniform(-amp, amp) for _ in range(32))
        wid += 1
        near = (k % 2 == 0)
        threshold = amp * (0.5 if near else 1.2)
        cases.append(NumericCase(
            name=f"realistic_{k:03d}_B{base:g}_amp{amp:g}", category="realistic",
            point_id=300 + (k % 8), window_id=wid, readings=readings,
            threshold=threshold, expected_alarm=None))

    return cases


# ---------------------------------------------------------------------------
# 布局变体（同一逻辑窗集合的不同物理布局/到达次序）
# ---------------------------------------------------------------------------

def make_layout_windows(n: int = 96, w: int = 32) -> list[LogicalWindow]:
    """构造 n 个等长 32 读数的逻辑窗，数值混入大底值/小尺度/边界。"""
    rng = random.Random(SEED + 7)
    out: list[LogicalWindow] = []
    for i in range(n):
        kind = i % 6
        if kind == 0:
            base, amp = 1000.0, pow2(-40)          # 大底值极小扰动
            readings = tuple(base + (amp if j % 2 == 0 else -amp) for j in range(w))
            thr = amp
        elif kind == 1:
            base, amp = 2 ** -20, 2 ** -30         # 小尺度
            readings = tuple(base + rng.uniform(-amp, amp) for _ in range(w))
            thr = 0.0
        elif kind == 2:
            base, amp = 400.0, 0.2                 # 贴近阈值
            readings = tuple(base + (amp if j % 2 == 0 else -amp) for j in range(w))
            thr = 0.2
        elif kind == 3:
            base, amp = 12.5, 0.02
            readings = tuple(base + rng.uniform(-amp, amp) for _ in range(w))
            thr = 0.01
        elif kind == 4:
            readings = (1e6,) * w                  # 恒定大底
            thr = 1.0
        else:
            base, amp = 0.0, 0.01
            readings = tuple(rng.uniform(-amp, amp) for _ in range(w))
            thr = 0.005
        out.append(LogicalWindow(point_id=400 + (i % 12), window_id=i,
                                 readings=readings, threshold=thr))
    return out


def pack_contiguous(windows: Sequence[LogicalWindow]) -> tuple[array.array, list[WindowSpec]]:
    """密集连续打包：窗 i 紧随窗 i-1，stride=1。"""
    buf = array.array("d")
    specs: list[WindowSpec] = []
    offset = 0
    for w in windows:
        buf.extend(w.readings)
        specs.append(WindowSpec(w.point_id, w.window_id, len(w.readings), 1,
                                offset, w.threshold))
        offset += len(w.readings)
    return buf, specs


def layout_variants(windows: Sequence[LogicalWindow]) -> dict[str, tuple[array.array, list[WindowSpec]]]:
    """返回 {变体名: (FP64 缓冲, 描述符列表)}；所有变体逻辑上是同一批窗。"""
    n = len(windows)
    w = len(windows[0].readings)
    assert all(len(win.readings) == w for win in windows)
    variants: dict[str, tuple[array.array, list[WindowSpec]]] = {}

    # 1) 连续密集（基准布局）
    variants["contiguous_dense"] = pack_contiguous(windows)

    # 2) 同一连续缓冲，描述符（到达次序）确定性乱序
    buf_c, specs_c = variants["contiguous_dense"]
    shuffled = list(specs_c)
    random.Random(SEED + 21).shuffle(shuffled)
    variants["descriptor_shuffled"] = (buf_c, shuffled)

    # 3) 连续缓冲内倒序读数：offset 指向末元素，stride=-1
    rev_specs = [
        WindowSpec(s.point_id, s.window_id, s.count, -1,
                   s.offset + s.count - 1, s.threshold)
        for s in specs_c
    ]
    variants["readings_reversed"] = (buf_c, rev_specs)

    # 4) 跨步平面（时间主序转置）：buf[j*N+i] = 窗 i 第 j 读数；stride=N
    planar = array.array("d", [0.0]) * (n * w)
    for j in range(w):
        for i, win in enumerate(windows):
            planar[j * n + i] = win.readings[j]
    planar_specs = [
        WindowSpec(win.point_id, win.window_id, w, n, i, win.threshold)
        for i, win in enumerate(windows)
    ]
    variants["planar_strided"] = (planar, planar_specs)

    # 5) 带间隙行布局：每行 pitch=48（32 读数 + 16 间隙），间隙填 NaN
    pitch = 48
    pitched = array.array("d", [math.nan]) * (n * pitch)
    for i, win in enumerate(windows):
        base = i * pitch
        for j, x in enumerate(win.readings):
            pitched[base + j] = x
    pitched_specs = [
        WindowSpec(win.point_id, win.window_id, w, 1, i * pitch, win.threshold)
        for i, win in enumerate(windows)
    ]
    variants["pitched_gaps_nan"] = (pitched, pitched_specs)

    # 6) 任意非连续散落布局：每窗随机填充 0..7 个空位，全部空位填 NaN
    rng = random.Random(SEED + 33)
    scattered = array.array("d")
    scatter_specs: list[WindowSpec] = []
    cursor = 0
    nan_row = array.array("d", [math.nan])
    for win in windows:
        pad = rng.randint(0, 7)
        if pad:
            scattered.extend(nan_row * pad)
            cursor += pad
        off = cursor
        scattered.extend(win.readings)
        scatter_specs.append(WindowSpec(win.point_id, win.window_id, w, 1,
                                         off, win.threshold))
        cursor += w
    variants["scattered_noncontiguous"] = (scattered, scatter_specs)

    return variants


def make_bad_windows_batch() -> tuple[array.array, list[WindowSpec], list[LogicalWindow]]:
    """构造含各类坏窗的单批数据；好窗与坏窗交错，验证隔离。

    返回 (缓冲, 描述符, 逻辑好窗参照)。缓冲前段放 6 个好窗（各 32），
    坏窗描述符指向同一缓冲的不同位置（含专门的 NaN/Inf 数据区）。
    """
    rng = random.Random(SEED + 44)
    good: list[LogicalWindow] = []
    buf = array.array("d")
    specs: list[WindowSpec] = []
    offset = 0
    for i in range(6):
        base, amp = (100.0, 0.5)[i % 2], (0.02, 0.01)[i % 2]
        readings = tuple(base + rng.uniform(-amp, amp) for _ in range(32))
        good.append(LogicalWindow(500 + i, i, readings, 0.01))
        buf.extend(readings)
        specs.append(WindowSpec(500 + i, i, 32, 1, offset, 0.01))
        offset += 32

    # 专门的坏值数据区
    nan_region = array.array("d", [1.0, math.nan, 2.0, 3.0])
    inf_region = array.array("d", [1.0, math.inf, 2.0, 3.0])
    ninf_region = array.array("d", [1.0, -math.inf, 2.0, 3.0])
    base_nan = len(buf)
    buf.extend(nan_region)
    base_inf = len(buf)
    buf.extend(inf_region)
    base_ninf = len(buf)
    buf.extend(ninf_region)
    tail_start = len(buf)
    buf.extend(array.array("d", [1.0] * 64))

    # 坏窗（与好窗交错编号，point_id 用 510+）
    specs.append(WindowSpec(510, 100, 0, 1, 0, 0.01))                 # 空窗
    specs.append(WindowSpec(511, 101, 4, 1, base_nan, 0.01))          # NaN
    specs.append(WindowSpec(512, 102, 4, 1, base_inf, 0.01))          # +Inf
    specs.append(WindowSpec(513, 103, 4, 1, base_ninf, 0.01))         # -Inf
    specs.append(WindowSpec(514, 104, 32, 1, tail_start + 40, 0.01))  # 越界
    specs.append(WindowSpec(515, 105, 4, 0, base_nan, 0.01))          # 零步长
    specs.append(WindowSpec(516, 106, -4, 1, base_nan, 0.01))         # 负计数
    return buf, specs, good


# ---------------------------------------------------------------------------
# 单位换算场景（安培 -> 毫安 ×1000 -> 换回 ÷1000）
# ---------------------------------------------------------------------------

def make_unit_scenario() -> tuple[list[UnitWindow], list[UnitWindow]]:
    """安培域单位换算场景，返回 (eligible, edge) 两组。

    eligible：常规配电电流尺度，×1000 后转换舍入相对波动远小于 1e-8
    （转换损失可忽略），按规格“换算前后仍可区分全部观测变化的样例”
    对“换回 A 后 vs 安培域高精度参考”严卡 1e-8，并要求三路告警等价。
    edge：刻意贴近 FP64 换算分辨极限的大底值极小扰动窗，用于证明
    换算不坍缩、毫安域内核仍与该域高精度参考一致、旧朴素算法失败；
    其“换回 vs 原 A 参考”的差异主要来自 ×1000 本身的 FP 舍入，
    不属于规格承诺的合格样例，单独记录证据而非计入严格门。
    """
    # (point_id, 稳定底值 A, 扰动幅度 A, 阈值 A) —— 转换余量均在 1e-10 以下
    table = (
        (601, 12.5, 0.02, 0.05),
        (602, 100.0, 0.5, 0.20),
        (603, 400.0, 0.01, 0.05),
        (604, 800.0, 2.0, 1.00),
        (605, 0.001, 1e-7, 0.0002),
        (606, 250.0, 5e-4, 0.01),
        (607, 5000.0, 0.1, 1.00),
        (608, 0.5, 1e-4, 0.001),
    )
    eligible: list[UnitWindow] = []
    wid = 0
    for pid, base, amp, thr in table:
        for k in range(12):
            r = random.Random(SEED + 200 + pid * 10 + k)
            if k % 2 == 0:
                readings = tuple(
                    base + (amp if j % 2 == 0 else -amp) for j in range(32)
                )
            else:
                readings = tuple(base + r.uniform(-amp, amp) for _ in range(32))
            eligible.append(UnitWindow(pid, wid, readings, thr))
            wid += 1

    # 转换边界证据组：1000 A 底值 + 1e-6 A 扰动（×1000 后信号仅约数千 ULP）
    edge: list[UnitWindow] = []
    for k in range(8):
        pid = 610
        base, amp, thr = 1000.0, 1e-6, 1e-5
        r = random.Random(SEED + 900 + k)
        if k % 2 == 0:
            readings = tuple(
                base + (amp if j % 2 == 0 else -amp) for j in range(32)
            )
        else:
            readings = tuple(base + r.uniform(-amp, amp) for _ in range(32))
        edge.append(UnitWindow(pid, wid, readings, thr))
        wid += 1
    return eligible, edge


# ---------------------------------------------------------------------------
# 告警场景（拆批 / 重放幂等）
# ---------------------------------------------------------------------------

def make_alarm_windows(channels: Sequence[dict], per_channel: int = 16) -> list[LogicalWindow]:
    """按 config 通道阈值生成确定性告警场景；每通道含低于/等于/高于阈值窗。"""
    baselines = (12.5, 12.6, 12.4, 400.0, 401.0, 399.0, 50.0, 50.2,
                 600.0, 0.005, 0.02, 1500.0)
    windows: list[LogicalWindow] = []
    wid = 0
    for ci, ch in enumerate(channels):
        pid = int(ch["point_id"])
        t = float(ch["threshold"])
        base = baselines[ci % len(baselines)]
        for k in range(per_channel):
            if t == 0.0:
                amp = (0.01, 0.05, 0.2, 1.0)[k % 4]
            else:
                level = k % 4
                if level == 0:
                    amp = t * 0.25
                elif level == 1:
                    amp = t * 2.0
                elif level == 2:
                    amp = t
                else:
                    amp = math.nextafter(t, 0.0)
            start_positive = (k % 2 == 0)
            readings = tuple(
                (base + amp) if (j % 2 == 0) == start_positive else (base - amp)
                for j in range(32)
            )
            windows.append(LogicalWindow(pid, wid, readings, t))
            wid += 1
    return windows


def chunked(seq: Sequence, size: int) -> list[list]:
    return [list(seq[i:i + size]) for i in range(0, len(seq), size)]


# ---------------------------------------------------------------------------
# 性能负载（32,768 窗 × 32 读数；连续组与跨步组同一逻辑输入）
# ---------------------------------------------------------------------------

@dataclass
class BenchWorkload:
    n_windows: int
    readings_per_window: int
    values_contig: array.array
    specs_contig: list[WindowSpec]
    values_strided: array.array
    specs_strided: list[WindowSpec]
    thresholds: tuple[float, ...]


def make_bench_workload(n_windows: int = 32768, w: int = 32) -> BenchWorkload:
    state = SEED & 0x7FFFFFFF

    def next_u() -> float:
        nonlocal state
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        return state / 0x7FFFFFFF * 2.0 - 1.0

    values_contig = array.array("d")
    specs_contig: list[WindowSpec] = []
    for i in range(n_windows):
        pid = i % len(BENCH_BASES)
        base = BENCH_BASES[pid]
        amp = BENCH_AMPS[pid]
        thr = BENCH_THRESHOLDS[pid]
        specs_contig.append(WindowSpec(pid, i, w, 1, i * w, thr))
        for _ in range(w):
            u = next_u()
            values_contig.append(base + (u * amp if amp != 0.0 else 0.0))

    # 跨步平面布局：buf[j*N + i] = 窗 i 第 j 个读数（与连续组同一批 FP64 值）
    values_strided = array.array("d", [0.0]) * (n_windows * w)
    for j in range(w):
        base_idx = j * n_windows
        for i in range(n_windows):
            values_strided[base_idx + i] = values_contig[i * w + j]
    specs_strided = [
        WindowSpec(i % len(BENCH_BASES), i, w, n_windows, i,
                   BENCH_THRESHOLDS[i % len(BENCH_BASES)])
        for i in range(n_windows)
    ]
    return BenchWorkload(n_windows, w, values_contig, specs_contig,
                         values_strided, specs_strided, BENCH_THRESHOLDS)
