"""数值参考与纯解释器标量实现。

- high_precision_stats：以“实际读入的 FP64 值”为输入，用 Decimal(prec=80)
  按每个 FP64 的精确二进制值计算算术均值与总体标准差，作为独立高精度裁判。
- scalar_process_buffer：纯 Python 解释器标量后端，与原生内核同一 Welford 语义、
  同一 ABI 描述符布局，输出相同的 WindowResult 范围；
  materialize_views=True 时逐窗整理 Python 视图（复现旧客户端“整理视图”开销），
  这是性能对比的指定标量基线；False 为紧凑直读变体（附加对照）。
- legacy_naive_stats：复现现场旧算法 sum(x^2)/n - mean^2 的灾难性相消，
  仅用于验收报告中的回归反证，不参与交付路径。
"""
from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Sequence

from .model import (
    ALARM_RAISED,
    QUALITY_EMPTY,
    QUALITY_INVALID,
    QUALITY_NONFINITE,
    QUALITY_OK,
    WindowResult,
    WindowSpec,
)

# 高精度参考的有效十进制位数；80 位足以把 FP64 输入的统计误差压到 1e-30 量级。
REF_PRECISION = 80
getcontext().prec = REF_PRECISION

_D0 = Decimal(0)
_D1 = Decimal(1)


def high_precision_stats(values: Sequence[float]) -> tuple[Decimal, Decimal]:
    """返回 (精确均值, 精确总体标准差)，输入为实际读入的 FP64 float。

    Decimal(float) 给出该二进制浮点数的精确十进制值，而非其短十进制表示。
    """
    n = len(values)
    if n == 0:
        raise ValueError("high_precision_stats 不接受空窗")
    ds = [Decimal(x) for x in values]
    n_dec = Decimal(n)
    mean = sum(ds, _D0) / n_dec
    var = sum((x - mean) * (x - mean) for x in ds) / n_dec
    return mean, var.sqrt()


def reference_float_stats(values: Sequence[float]) -> tuple[float, float]:
    """高精度参考结果转 FP64（仅用于便捷断言；正式误差比较在 Decimal 域进行）。"""
    mean_d, std_d = high_precision_stats(values)
    return float(mean_d), float(std_d)


def decimal_relative_error(fp_value: float, ref_value: Decimal) -> float:
    """FP64 输出相对高精度参考的相对误差；参考为 0 时返回绝对误差。"""
    if ref_value == 0:
        return abs(Decimal(fp_value) - _D0)
    return float(abs(Decimal(fp_value) - ref_value) / abs(ref_value))


def welford_scalar(values: Sequence[float]) -> tuple[float, float]:
    """纯解释器 Welford：返回 (mean, population_std)，要求全部有限且非空。

    保留作为对照工具；注意在“大底值 + ULP 级扰动”下其均值舍入可能使
    强度相对误差超过 1e-8（见 acceptance 数值报告中的算法对照），
    交付基线与原生内核统一使用 stable_scalar_stats 的锚定平移算法。
    """
    n = len(values)
    mean = 0.0
    m2 = 0.0
    k = 0
    for x in values:
        k += 1
        delta = x - mean
        mean += delta / k
        delta2 = x - mean
        m2 += delta * delta2
    return mean, math.sqrt(m2 / n)


def stable_scalar_stats(values: Sequence[float]) -> tuple[float, float]:
    """纯解释器稳定统计，与 native/acq_kernel.cpp 的锚定平移补偿两遍法同构。

    返回 (center 原坐标均值, strength 总体标准差)。要求非空且全部有限。
    大底值场景下相对误差 ~1e-16，满足 1e-8 验收门。热循环内联 Neumaier
    补偿更新，避免逐元素函数调用。
    """
    n = len(values)
    anchor = values[0]

    # 第一遍：y = x - anchor 的 Neumaier 补偿求和
    sy = 0.0
    cy = 0.0
    for x in values:
        v = x - anchor
        t = sy + v
        if abs(sy) >= abs(v):
            cy += (sy - t) + v
        else:
            cy += (v - t) + sy
        sy = t
    mean_y = (sy + cy) / n

    # 第二遍：离均差平方和的 Neumaier 补偿累加
    sq = 0.0
    cq = 0.0
    for x in values:
        d = (x - anchor) - mean_y
        q = d * d
        t = sq + q
        if abs(sq) >= abs(q):
            cq += (sq - t) + q
        else:
            cq += (q - t) + sq
        sq = t
    strength = math.sqrt((sq + cq) / n)
    return anchor + mean_y, strength


def legacy_naive_stats(values: Sequence[float]) -> tuple[float, float]:
    """旧现场算法复现：E[x^2] - E[x]^2，负方差被 clamp 为 0。

    大底值 + 小扰动时发生灾难性相消：结果可能为负（被钳零）或严重失真，
    单位换算放大后告警等级随之错乱。仅用于回归证据。
    """
    n = len(values)
    total = 0.0
    total_sq = 0.0
    for x in values:
        total += x
        total_sq += x * x
    mean = total / n
    var = total_sq / n - mean * mean
    if var < 0.0:
        var = 0.0  # 旧服务的“防负”处理：直接归零 —— 正是异常来源之一
    return mean, math.sqrt(var)


def _alarm_for(strength: float, threshold: float) -> int:
    if threshold >= 0.0 and strength >= threshold:
        return ALARM_RAISED
    return 0


def scalar_process_buffer(
    values: Sequence[float],
    specs: Sequence[WindowSpec],
    *,
    materialize_views: bool = True,
) -> list[WindowResult]:
    """纯解释器标量后端：按描述符逐窗计算，输出与原生后端同范围。

    values 为扁平 FP64 缓冲（array('d') 或 list[float]）。
    materialize_views=True 时先把每窗读数整理成 Python list（旧视图整理模式，
    计入计时）；False 时直接按下标标量递推（紧凑对照）。
    """
    n_values = len(values)
    out: list[WindowResult] = []
    for spec in specs:
        pid, wid, count, stride, offset, threshold = spec
        if count == 0:
            out.append(WindowResult(pid, wid, 0, QUALITY_EMPTY, 0.0, 0.0,
                                    threshold, 0))
            continue
        if count < 0 or stride == 0 or offset < 0:
            out.append(WindowResult(pid, wid, count, QUALITY_INVALID,
                                    math.nan, math.nan, threshold, 0))
            continue
        abs_stride = abs(stride)
        span = (count - 1) * abs_stride
        lo = offset if stride > 0 else offset - span
        hi = offset + span if stride > 0 else offset
        if lo < 0 or hi >= n_values:
            out.append(WindowResult(pid, wid, count, QUALITY_INVALID,
                                    math.nan, math.nan, threshold, 0))
            continue

        if materialize_views:
            view = [values[offset + j * stride] for j in range(count)]
            if any(not math.isfinite(x) for x in view):
                out.append(WindowResult(pid, wid, count, QUALITY_NONFINITE,
                                        math.nan, math.nan, threshold, 0))
                continue
            center, strength = stable_scalar_stats(view)
        else:
            # 紧凑直读变体：不物化视图，按描述符两遍锚定平移补偿统计。
            anchor = values[offset]
            if not math.isfinite(anchor):
                out.append(WindowResult(pid, wid, count, QUALITY_NONFINITE,
                                        math.nan, math.nan, threshold, 0))
                continue
            sy = cy = 0.0
            bad = False
            for j in range(count):
                x = values[offset + j * stride]
                if not math.isfinite(x):
                    bad = True
                    break
                v = x - anchor
                t = sy + v
                if abs(sy) >= abs(v):
                    cy += (sy - t) + v
                else:
                    cy += (v - t) + sy
                sy = t
            if bad:
                out.append(WindowResult(pid, wid, count, QUALITY_NONFINITE,
                                        math.nan, math.nan, threshold, 0))
                continue
            mean_y = (sy + cy) / count
            sq = cq = 0.0
            for j in range(count):
                x = values[offset + j * stride]
                d = (x - anchor) - mean_y
                q = d * d
                t = sq + q
                if abs(sq) >= abs(q):
                    cq += (sq - t) + q
                else:
                    cq += (q - t) + sq
                sq = t
            center = anchor + mean_y
            strength = math.sqrt((sq + cq) / count)

        out.append(WindowResult(
            point_id=pid, window_id=wid, count=count, quality=QUALITY_OK,
            center=center, strength=strength, threshold=threshold,
            alarm_level=_alarm_for(strength, threshold),
        ))
    return out
