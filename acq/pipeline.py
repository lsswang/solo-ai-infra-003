"""上层入口：采集服务把一批 (FP64 缓冲 + 窗描述符) 交给后端统计，
再按每路阈值判定并通过幂等账本落告警回执。

后端：
  native  —— build/libacq_kernel.so（交付路径，单次 ctypes 批量调用）
  scalar  —— 纯解释器标量基线（同一稳定算法、同一输出范围）
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .model import AlarmLedger, AlarmReceipt, WindowResult, WindowSpec
from .native import NativeKernel, native_available
from .reference import scalar_process_buffer


class AcquisitionService:
    """单线程采集验收服务。

    用法：
        svc = AcquisitionService(backend="native", ledger=AlarmLedger(path))
        results, receipts = svc.ingest(values, specs, batch_id="b1")
    同一 (point_id, window_id) 的窗无论拆批、重复还是进程重放，
    ledger.consider 都保证至多一条回执。
    """

    def __init__(self, backend: str = "native", ledger: AlarmLedger | None = None,
                 native_kernel: NativeKernel | None = None):
        self.backend_name = backend
        self.ledger = ledger
        if backend == "native":
            self.kernel = native_kernel or NativeKernel()
        elif backend == "scalar":
            self.kernel = None
        else:
            raise ValueError(f"未知后端: {backend!r}（支持 'native' / 'scalar'）")

    def compute(self, values, specs: Sequence[WindowSpec],
                *, scalar_views: bool = True) -> list[WindowResult]:
        if self.backend_name == "native":
            return self.kernel.compute(values, specs)
        return scalar_process_buffer(values, specs, materialize_views=scalar_views)

    def ingest(self, values, specs: Sequence[WindowSpec],
               batch_id: str = "", *, scalar_views: bool = True
               ) -> tuple[list[WindowResult], list[AlarmReceipt]]:
        results = self.compute(values, specs, scalar_views=scalar_views)
        receipts: list[AlarmReceipt] = []
        if self.ledger is not None:
            for r in results:
                rec = self.ledger.consider(r, batch_id=batch_id)
                if rec is not None:
                    receipts.append(rec)
        return results, receipts


def build_default_service(ledger_path: str | Path | None = None,
                          *, reset_ledger: bool = False,
                          backend: str = "native") -> AcquisitionService:
    ledger = AlarmLedger(ledger_path, reset=reset_ledger) if ledger_path else None
    return AcquisitionService(backend=backend, ledger=ledger)


def ensure_native_built(root: Path | None = None) -> Path:
    """供 CLI/脚本在未构建时给出明确错误；构建由 `acq.cli build` 或 Makefile 完成。"""
    from .native import DEFAULT_LIB
    if not native_available():
        raise RuntimeError(
            f"未找到原生库 {DEFAULT_LIB}；请先执行 `make native` "
            f"或 `python3 -m acq.cli build`"
        )
    return DEFAULT_LIB
