#!/usr/bin/env bash
# =============================================================================
# 配电房采集验收程序 —— 从空工程可重放的一键验收入口
#
# 依次跑通：真实原生构建 -> 原生自检 -> 本地高精度数值对照（含布局/坏窗/
# 单位换算/拆批去重）-> 32768x32 性能基准（连续+跨步、尾延迟、内存、回执）
# -> 告警场景两次跨进程重放（第二次不得新增回执）-> 汇总验收报告。
#
# 用法：  bash scripts/run_acceptance.sh
# 依赖：  bash、python3(>=3.9，仅标准库)、g++/make；无需联网、无需 pip。
# 产物：  reports/ 下各阶段 JSON/日志、alarm_receipts.jsonl、
#         bench_alarm_receipts.jsonl、acceptance_report.{json,md}；
#         build/ 下原生 .so 与自检二进制。
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# 原生内核单线程；同时固定常见数值库线程数，保证“单线程”口径。
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

mkdir -p reports build

# 固定到单个 CPU（若环境提供 taskset）；Python 基准进程内也会再次自钉亲和性。
PIN=()
if command -v taskset >/dev/null 2>&1; then
  PIN=(taskset -c 0)
fi

PY="${PYTHON:-python3}"

echo "=============================================================="
echo " 配电房采集验收  ROOT=$ROOT"
echo " Python: $($PY --version 2>&1)  | CPU pin: ${PIN[*]:-（无 taskset，进程内自钉）}"
echo "=============================================================="

echo; echo "== [1/7] 真实原生构建 (C++17 -> build/libacq_kernel.so + 自检) =="
"${PIN[@]}" "$PY" -m acq.cli build

echo; echo "== [2/7] 原生内核独立自检 =="
"${PIN[@]}" "$PY" -m acq.cli selftest

echo; echo "== [3/7] 本地数值对照 / 布局倒序非连续 / 坏窗隔离 / 单位往返 / 拆批去重 =="
"${PIN[@]}" "$PY" -m acq.cli numerics

echo; echo "== [4/7] 性能基准 32768 窗 x 32 读数（连续+跨步，预热5/重复21，尾延迟+内存+回执） =="
"${PIN[@]}" "$PY" -m acq.cli bench

echo; echo "== [5/7] 告警回执重放 第 1 次（全新持久账本，应产生全部回执） =="
rm -f reports/alarm_receipts.jsonl
"${PIN[@]}" "$PY" -m acq.cli replay \
  --run-label run1 \
  --ledger reports/alarm_receipts.jsonl \
  --report reports/replay_run1.json

echo; echo "== [6/7] 告警回执重放 第 2 次（同一账本/同一批窗，新增必须为 0） =="
"${PIN[@]}" "$PY" -m acq.cli replay \
  --run-label run2 \
  --ledger reports/alarm_receipts.jsonl \
  --report reports/replay_run2.json

echo; echo "== [7/7] 汇总验收报告并独立把关 =="
"${PIN[@]}" "$PY" -m acq.cli aggregate

echo; echo "=============================================================="
echo " 验收完成。报告："
echo "   reports/acceptance_report.md   （人读）"
echo "   reports/acceptance_report.json （机读）"
echo "   reports/alarm_receipts.jsonl   （告警回执）"
echo "   reports/bench_alarm_receipts.jsonl （基准负载回执）"
echo "=============================================================="
