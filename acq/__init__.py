"""配电房采集验收程序（acq）。

模块划分：
  model      质量标记、窗描述符/结果、告警回执与幂等账本
  reference  独立高精度参考（Decimal 精确吃入 FP64）与纯解释器标量基线、旧算法复现
  native     C++ 产物（build/libacq_kernel.so）的 ctypes 绑定
  dataset    确定性验收数据生成（大底值/小尺度/边界/布局/坏窗/单位换算/告警场景）
  pipeline   上层入口：批量整理 -> 后端计算 -> 阈值判定 -> 幂等告警回执
  bench      32768x32 性能基准、尾延迟、常驻内存、基准告警回执
  acceptance 各验收阶段与汇总报告
  cli        命令行入口：build/selftest/numerics/bench/replay/aggregate/accept

仅使用 Python 标准库；原生计算由 native/ 下的 C++17 产物提供。
"""

__version__ = "1.0.0"
