"""acq 命令行入口。

子命令：
  build       调用 Makefile 构建 C++ 共享库与原生自检程序
  selftest    运行原生内核自检可执行文件
  numerics    本地高精度数值对照 + 布局/坏窗/单位/进程内去重 -> numerical_report.json
  bench       32768x32 性能基准/尾延迟/内存/基准回执 -> benchmark_report.json
  replay      按 config 阈值生成告警场景并分块投递到持久账本（可重复运行验证幂等）
  aggregate   汇总各阶段 JSON -> acceptance_report.{json,md}，失败则退出码 1
  accept      一键跑完全部阶段并汇总（等价于 scripts/run_acceptance.sh 的进程内路径）

示例：
  python3 -m acq.cli build
  bash scripts/run_acceptance.sh
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _cmd_build(args) -> int:
    from . import acceptance
    rep = acceptance.run_build(args.reports)
    print(f"[build] ok={rep['ok']} artifact={rep['native_artifact']['path']}")
    print(f"[build] log: {rep['log']}")
    return 0 if rep["ok"] else 1


def _cmd_selftest(args) -> int:
    from . import acceptance
    rep = acceptance.run_selftest(args.reports)
    print(rep.get("output_tail", ""))
    print(f"[selftest] ok={rep['ok']} marker={rep.get('marker')}")
    return 0 if rep["ok"] else 1


def _cmd_numerics(args) -> int:
    from . import acceptance
    rep = acceptance.run_correctness(args.reports)
    s = rep.get("summary", {})
    print(f"[numerics] ok={rep['ok']} cases={s.get('numeric_cases')} "
          f"max_strength_rel_err={s.get('max_strength_rel_err'):.3e}")
    for chk in rep["checks"]:
        print(f"  [{'PASS' if chk['pass'] else 'FAIL'}] {chk['name']}")
    if rep["failures"]:
        print(f"[numerics] failures: {rep['failures']}", file=sys.stderr)
        return 1
    print(f"[numerics] report: {Path(args.reports) / 'numerical_report.json'}")
    return 0


def _cmd_bench(args) -> int:
    from . import bench as bench_mod
    rep = bench_mod.run_benchmark(args.reports)
    g = rep["gate"]
    print(f"[bench] ok={rep['ok']}")
    print(f"  contiguous  median native={rep['groups']['contiguous']['native']['median_ms']:.2f}ms "
          f"scalar={rep['groups']['contiguous']['scalar_baseline_views']['median_ms']:.2f}ms "
          f"speedup={g['contiguous_speedup_vs_baseline']:.2f}x pass={g['contiguous_pass']}")
    print(f"  strided     median native={rep['groups']['strided']['native']['median_ms']:.2f}ms "
          f"scalar={rep['groups']['strided']['scalar_baseline_views']['median_ms']:.2f}ms "
          f"speedup={g['strided_speedup_vs_baseline']:.2f}x pass={g['strided_pass']}")
    print(f"  extra RSS peak={rep['memory']['extra_peak_rss_mib']} MiB "
          f"(limit {rep['memory']['extra_limit_mib']}) pass={rep['memory']['pass']}")
    ar = rep["alarm_receipts"]
    print(f"  alarm receipts: {ar['ledger_unique_receipts']} unique "
          f"(contig wrote {ar['contiguous_receipts_written']}, "
          f"strided new {ar['strided_receipts_written']})")
    if rep["failures"]:
        print(f"[bench] failures: {rep['failures']}", file=sys.stderr)
        return 1
    print(f"[bench] report: {Path(args.reports) / 'benchmark_report.json'}")
    return 0


def _cmd_replay(args) -> int:
    from . import acceptance
    rep = acceptance.run_replay_stage(
        args.reports, args.run_label, args.ledger, args.report,
        chunk_size=args.chunk_size)
    print(f"[replay:{args.run_label}] windows={rep['scenario_windows']} "
          f"batches={rep['batches']} alarm_windows={rep['alarm_windows_in_delivery']} "
          f"new_receipts={rep['new_receipts_this_run']} "
          f"ledger_unique={rep['ledger_unique_receipts']} "
          f"lines={rep['ledger_jsonl_lines']}")
    print(f"[replay] report: {args.report}")
    return 0


def _cmd_aggregate(args) -> int:
    from . import acceptance
    rep = acceptance.aggregate(args.reports)
    print("=" * 72)
    print(f"ACCEPTANCE OVERALL: {'PASS' if rep['overall_pass'] else 'FAIL'}")
    for k, v in rep["stage_status"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    if rep["failures"]:
        for f in rep["failures"]:
            print(f"  - {f}", file=sys.stderr)
        print(f"[aggregate] report: {Path(args.reports) / 'acceptance_report.json'}")
        return 1
    print(f"[aggregate] {Path(args.reports) / 'acceptance_report.md'}")
    print(f"[aggregate] {Path(args.reports) / 'acceptance_report.json'}")
    return 0


def _cmd_accept(args) -> int:
    """一键验收：委托给规范的分阶段重放脚本。

    脚本以独立进程依次运行 build/selftest/numerics/bench/replay/aggregate，
    使基准阶段的 RSS 测量口径干净、各阶段产物与文档一致。
    """
    import os
    import subprocess
    root = Path(__file__).resolve().parent.parent
    script = root / "scripts" / "run_acceptance.sh"
    env = {**os.environ, "PYTHONPATH": f"{root}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    proc = subprocess.run(["bash", str(script)], cwd=str(root), env=env)
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m acq.cli",
        description="配电房采集验收程序：数值对照 / 原生构建 / 性能基准 / 告警回执")
    # 所有子命令共享 --reports（可放在子命令之后）
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--reports", default="reports",
                        help="报告与回执输出目录（默认 reports，相对工程根）")
    sub = p.add_subparsers(dest="command", required=True)

    pb0 = sub.add_parser("build", parents=[parent], help="构建 C++ 原生产物")
    pb0.set_defaults(func=_cmd_build)
    ps = sub.add_parser("selftest", parents=[parent], help="运行原生内核自检")
    ps.set_defaults(func=_cmd_selftest)
    pn = sub.add_parser("numerics", parents=[parent], help="数值对照与可靠性检查")
    pn.set_defaults(func=_cmd_numerics)

    pb = sub.add_parser("bench", parents=[parent],
                        help="性能基准与尾延迟/内存/回执")
    pb.set_defaults(func=_cmd_bench)

    pr = sub.add_parser("replay", parents=[parent],
                        help="告警场景分块投递与持久账本重放")
    pr.add_argument("--run-label", default="run")
    pr.add_argument("--ledger", required=True, help="告警回执 JSONL 账本路径")
    pr.add_argument("--report", required=True, help="本次重放报告 JSON 路径")
    pr.add_argument("--chunk-size", type=int, default=8)
    pr.set_defaults(func=_cmd_replay)

    pa = sub.add_parser("aggregate", parents=[parent], help="汇总阶段报告并把关")
    pa.set_defaults(func=_cmd_aggregate)

    pac = sub.add_parser("accept", parents=[parent],
                          help="一键运行全部阶段并汇总（委托 scripts/run_acceptance.sh）")
    pac.set_defaults(func=_cmd_accept)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
