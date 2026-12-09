"""C++ 原生产物的 ctypes 绑定。

调用约定（与 native/acq_kernel.h 一致的并行数组 ABI）：
  acq_batch(values, n_values, window_ids, point_ids, counts, strides, offsets,
            thresholds, n_windows,
            out_center, out_strength, out_quality, out_alarm,
            out_point_id, out_window_id) -> int32

Python 侧每次 compute() 完成“输入整理”：把 WindowSpec 列表压成紧凑 typed arrays，
分配输出数组，单次 ctypes 调用处理整批窗（无逐窗交接），再把结果物化为
与标量后端完全相同的 WindowResult 列表。
"""
from __future__ import annotations

import ctypes
import os
import array
from pathlib import Path
from typing import Sequence

from .model import (
    QUALITY_EMPTY,
    QUALITY_INVALID,
    QUALITY_NONFINITE,
    QUALITY_OK,
    WindowResult,
    WindowSpec,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIB = ROOT / "build" / "libacq_kernel.so"
LIB_PATH = Path(os.environ.get("ACQ_NATIVE_LIB", str(DEFAULT_LIB)))

_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_INT64_P = ctypes.POINTER(ctypes.c_int64)
_C_UINT32_P = ctypes.POINTER(ctypes.c_uint32)


class NativeKernelError(RuntimeError):
    pass


def native_library_path() -> Path:
    return LIB_PATH


def native_available() -> bool:
    return LIB_PATH.exists()


class NativeKernel:
    """加载并封装 build/libacq_kernel.so；单实例可反复处理多批。"""

    def __init__(self, lib_path: str | os.PathLike | None = None):
        path = Path(lib_path) if lib_path is not None else LIB_PATH
        if not path.exists():
            raise NativeKernelError(
                f"原生库不存在: {path}；请先运行 `make native` 或 `python3 -m acq.cli build`"
            )
        self.path = path
        self._lib = ctypes.CDLL(str(path))
        self._lib.acq_batch.argtypes = [
            _C_DOUBLE_P,   # values
            ctypes.c_int64,  # n_values
            _C_INT64_P,    # window_ids
            _C_INT32_P,    # point_ids
            _C_INT32_P,    # counts
            _C_INT32_P,    # strides
            _C_INT64_P,    # offsets
            _C_DOUBLE_P,   # thresholds
            ctypes.c_int32,  # n_windows
            _C_DOUBLE_P,   # out_center
            _C_DOUBLE_P,   # out_strength
            _C_UINT32_P,   # out_quality
            _C_INT32_P,    # out_alarm
            _C_INT32_P,    # out_point_id echo
            _C_INT64_P,    # out_window_id echo
        ]
        self._lib.acq_batch.restype = ctypes.c_int32
        try:
            self.version = self._lib.acq_kernel_version()
            self._lib.acq_kernel_version.restype = ctypes.c_char_p
            self.version = self._lib.acq_kernel_version().decode("utf-8")
        except AttributeError:
            self.version = "acq-kernel-cpp/unknown"

    @staticmethod
    def _ptr(arr: array.array, ctype):
        # from_buffer 与原 array 共享内存（零拷贝）；调用期间 arr 必须存活。
        return (ctype * len(arr)).from_buffer(arr)

    def compute(
        self,
        values: array.array | Sequence[float],
        specs: Sequence[WindowSpec],
    ) -> list[WindowResult]:
        """整批计算。values 建议为 array('d')；specs 为窗描述符序列。"""
        n = len(specs)
        if n == 0:
            return []

        if not isinstance(values, array.array):
            values = array.array("d", values)
        if values.typecode != "d":
            values = array.array("d", values)

        # ---- 输入整理：元数据压成紧凑并行数组（列表推导，单次遍历）----
        wids = array.array("q", [s.window_id for s in specs])
        pids = array.array("i", [s.point_id for s in specs])
        counts = array.array("i", [s.count for s in specs])
        strides = array.array("i", [s.stride for s in specs])
        offsets = array.array("q", [s.offset for s in specs])
        thresholds = array.array("d", [s.threshold for s in specs])

        # ---- 输出数组 ----
        out_center = array.array("d", [0.0]) * n
        out_strength = array.array("d", [0.0]) * n
        out_quality = array.array("I", [0]) * n
        out_alarm = array.array("i", [0]) * n
        out_pid = array.array("i", [0]) * n
        out_wid = array.array("q", [0]) * n

        rc = self._lib.acq_batch(
            self._ptr(values, ctypes.c_double),
            len(values),
            self._ptr(wids, ctypes.c_int64),
            self._ptr(pids, ctypes.c_int32),
            self._ptr(counts, ctypes.c_int32),
            self._ptr(strides, ctypes.c_int32),
            self._ptr(offsets, ctypes.c_int64),
            self._ptr(thresholds, ctypes.c_double),
            n,
            self._ptr(out_center, ctypes.c_double),
            self._ptr(out_strength, ctypes.c_double),
            self._ptr(out_quality, ctypes.c_uint32),
            self._ptr(out_alarm, ctypes.c_int32),
            self._ptr(out_pid, ctypes.c_int32),
            self._ptr(out_wid, ctypes.c_int64),
        )
        if rc != 0:
            raise NativeKernelError(f"acq_batch 致命错误码 rc={rc}")

        # ---- 返回结果物化（与标量后端同范围），并校验身份回显 ----
        centers = out_center.tolist()
        strengths = out_strength.tolist()
        qualities = out_quality.tolist()
        alarms = out_alarm.tolist()
        echo_pids = out_pid.tolist()
        echo_wids = out_wid.tolist()
        spec_pids = pids.tolist()
        spec_wids = wids.tolist()
        spec_counts = counts.tolist()
        spec_thr = thresholds.tolist()

        results: list[WindowResult] = []
        for i in range(n):
            if echo_pids[i] != spec_pids[i] or echo_wids[i] != spec_wids[i]:
                raise NativeKernelError(
                    f"原生输出身份回显错位 @{i}: "
                    f"spec=({spec_pids[i]},{spec_wids[i]}) echo=({echo_pids[i]},{echo_wids[i]})"
                )
            results.append(WindowResult(
                point_id=spec_pids[i],
                window_id=spec_wids[i],
                count=spec_counts[i],
                quality=qualities[i],
                center=centers[i],
                strength=strengths[i],
                threshold=spec_thr[i],
                alarm_level=alarms[i],
            ))
        return results


def quality_from_native(q: int) -> int:
    return {
        0: QUALITY_OK,
        1: QUALITY_EMPTY,
        2: QUALITY_NONFINITE,
        4: QUALITY_INVALID,
    }.get(q, q)
