"""数据模型：质量标记、窗描述符、窗结果、告警回执与持久化幂等账本。"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple, Sequence

# 与 native/acq_kernel.h 的 ACQ_Q_* 位掩码严格一致
QUALITY_OK = 0
QUALITY_EMPTY = 1 << 0
QUALITY_NONFINITE = 1 << 1
QUALITY_INVALID = 1 << 2

QUALITY_NAMES = {
    QUALITY_OK: "OK",
    QUALITY_EMPTY: "EMPTY",
    QUALITY_NONFINITE: "NON_FINITE",
    QUALITY_INVALID: "INVALID",
}

ALARM_NONE = 0
ALARM_RAISED = 1


class WindowSpec(NamedTuple):
    """一个窗在扁平 FP64 采集缓冲中的寻址描述。

    readings 位于 values[offset + j*stride]，j=0..count-1；
    stride 允许为负（倒序）。threshold 为该测点配置的非负告警阈值（输入单位）。
    """

    point_id: int
    window_id: int
    count: int
    stride: int
    offset: int
    threshold: float


class WindowResult(NamedTuple):
    """逐窗输出，字段范围在原生与纯解释器两条路径间完全一致。"""

    point_id: int
    window_id: int
    count: int
    quality: int
    center: float
    strength: float
    threshold: float
    alarm_level: int

    @property
    def ok(self) -> bool:
        return self.quality == QUALITY_OK

    @property
    def quality_name(self) -> str:
        return QUALITY_NAMES.get(self.quality, f"UNKNOWN({self.quality})")

    def to_dict(self) -> dict:
        return {
            "point_id": self.point_id,
            "window_id": self.window_id,
            "count": self.count,
            "quality": self.quality,
            "quality_name": self.quality_name,
            "center": self.center,
            "strength": self.strength,
            "threshold": self.threshold,
            "alarm_level": self.alarm_level,
        }


def content_fingerprint(center: float, strength: float, threshold: float, quality: int) -> str:
    """用 FP64 的精确十六进制位模式生成内容指纹（同输入必同指纹）。"""
    raw = f"{quality}|{center.hex()}|{strength.hex()}|{threshold.hex()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def dedup_key(point_id: int, window_id: int) -> str:
    return f"{point_id}:{window_id}"


@dataclass(frozen=True)
class AlarmReceipt:
    """一条实际告警回执（append-only JSONL 的一行）。"""

    receipt_id: str
    dedup_key: str
    point_id: int
    window_id: int
    alarm_level: int
    threshold: float
    strength: float
    center: float
    quality: int
    content_sha256: str
    batch_id: str
    seq: int

    def to_jsonl(self) -> str:
        return json.dumps(
            {
                "receipt_id": self.receipt_id,
                "dedup_key": self.dedup_key,
                "point_id": self.point_id,
                "window_id": self.window_id,
                "alarm_level": self.alarm_level,
                "threshold": self.threshold,
                "strength": self.strength,
                "center": self.center,
                "quality": self.quality,
                "content_sha256": self.content_sha256,
                "batch_id": self.batch_id,
                "seq": self.seq,
            },
            ensure_ascii=False,
            sort_keys=True,
        )


class AlarmLedger:
    """告警回执幂等账本。

    - 以 (point_id, window_id) 为去重键：同一窗拆批交付、重复投递或进程重放，
      都只会产生一条回执。
    - 持久化为 append-only JSONL；打开时加载既有键，因此跨进程重放也不重复。
    - reset=True 时先截断（用于基准等需要全新账本的阶段）。
    """

    def __init__(self, path: str | os.PathLike | None = None, *, reset: bool = False,
                 retain_receipts: bool = True):
        self.path = Path(path) if path is not None else None
        # retain_receipts=False 时只保留去重键（值为 None），回执正本在 JSONL；
        # 适合大批量基准（上万回执）下控制常驻内存。
        self.retain_receipts = retain_receipts
        self._seen: dict[str, AlarmReceipt | None] = {}
        self._seq = 0
        self._fh = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if reset and self.path.exists():
                self.path.unlink()
            if self.path.exists():
                with self.path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        rec = AlarmReceipt(
                            receipt_id=obj["receipt_id"],
                            dedup_key=obj["dedup_key"],
                            point_id=obj["point_id"],
                            window_id=obj["window_id"],
                            alarm_level=obj["alarm_level"],
                            threshold=obj["threshold"],
                            strength=obj["strength"],
                            center=obj["center"],
                            quality=obj["quality"],
                            content_sha256=obj["content_sha256"],
                            batch_id=obj["batch_id"],
                            seq=obj["seq"],
                        )
                        self._seen[rec.dedup_key] = rec if retain_receipts else None
                        self._seq = max(self._seq, rec.seq)
            self._fh = self.path.open("a", encoding="utf-8")

    @property
    def receipts(self) -> list[AlarmReceipt]:
        return [r for r in self._seen.values() if r is not None]

    @property
    def unique_count(self) -> int:
        return len(self._seen)

    def has(self, key: str) -> bool:
        return key in self._seen

    def consider(self, result: WindowResult, batch_id: str = "") -> AlarmReceipt | None:
        """对一条窗结果落告警回执；非合法窗或未达阈值返回 None；重复窗返回 None。"""
        if result.quality != QUALITY_OK or result.alarm_level != ALARM_RAISED:
            return None
        key = dedup_key(result.point_id, result.window_id)
        if key in self._seen:
            return None
        self._seq += 1
        fingerprint = content_fingerprint(
            result.center, result.strength, result.threshold, result.quality
        )
        receipt_id = hashlib.sha256(
            f"{key}|{fingerprint}".encode("utf-8")
        ).hexdigest()[:32]
        rec = AlarmReceipt(
            receipt_id=receipt_id,
            dedup_key=key,
            point_id=result.point_id,
            window_id=result.window_id,
            alarm_level=result.alarm_level,
            threshold=result.threshold,
            strength=result.strength,
            center=result.center,
            quality=result.quality,
            content_sha256=fingerprint,
            batch_id=batch_id,
            seq=self._seq,
        )
        self._seen[key] = rec if self.retain_receipts else None
        if self._fh is not None:
            self._fh.write(rec.to_jsonl() + "\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())
        return rec

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "AlarmLedger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_thresholds(config_path: str | os.PathLike) -> dict[int, float]:
    """读取 config/thresholds.json，返回 {point_id: threshold}，并校验非负。"""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    out: dict[int, float] = {}
    for ch in cfg.get("channels", []):
        pid = int(ch["point_id"])
        thr = float(ch["threshold"])
        if not (thr >= 0.0):  # 拒绝 NaN 与负数
            raise ValueError(f"测点 {pid} 的告警阈值必须为非负数，得到 {thr!r}")
        out[pid] = thr
    return out
