# 配电房采集验收程序（acq-acceptance）

配电房本地采集客户端把多路电流监测的短窗读数连续送入计算服务。本工程交付一套
**可从空工程确定性重放**的采集验收程序：真实 C++17 原生计算产物经 Python
`ctypes` 正常调用，配合独立高精度参考、纯解释器标量基线、布局/坏窗/单位/
拆批去重检查、32,768×32 性能基准与实际告警回执，一键跑通
**本地数值对照 → 真实原生构建 → 上层入口 → 告警回执** 全链路。

> 最近一次干净重放（`make clean && rm -rf reports && bash scripts/run_acceptance.sh`，
> 单核 `taskset -c 0`，aarch64 / Python 3.11.2 / g++ 12.2，预热 5、实测 21 次取中位）：
> 数值最大强度相对误差 **1.17e-16**（门限 1e-8）；
> 连续组加速 **8.30×**、跨步组 **6.90×**（门限 ≥5×；对紧凑直读标量为 8.55×/6.96×）；
> 额外常驻峰值 **47.38 MiB**（上限 64 MiB）；
> 告警场景 192 窗/104 告警，首次重放 104 条回执、第二次重放 0 条新增；
> 基准负载 12,288 条回执且跨布局去重正确。多次重放比值稳定在约 6.4~8.7×
> （随机器负载波动，报告保留全部 21 个样本）。完整机读结果见
> [`reports/acceptance_report.json`](reports/acceptance_report.json) 与
> [`reports/acceptance_report.md`](reports/acceptance_report.md)（每次运行重新生成）。

## 1. 一键重放

```bash
# 无需联网、无需 pip、无需 numpy；仅需 python3(>=3.9)、g++、make、bash
bash scripts/run_acceptance.sh
# 等价入口：
make accept                 # 构建后调用同一脚本
python3 -m acq.cli accept    # 委托同一分阶段脚本
```

脚本按 7 个阶段执行，任一硬门失败即以非零码退出：

| 阶段 | 命令（脚本内） | 产物 |
| --- | --- | --- |
| 1 真实原生构建 | `python3 -m acq.cli build`（内部 `make all`） | `build/libacq_kernel.so`、`build/acq_native_selftest`、`reports/build_report.json`、`reports/native_build.log` |
| 2 原生自检 | `python3 -m acq.cli selftest` | `reports/selftest_report.json`、`reports/native_selftest.log`（标记 `NATIVE_SELFTEST_OK`） |
| 3 数值与可靠性对照 | `python3 -m acq.cli numerics` | `reports/numerical_report.json`、`reports/dedup_inprocess.jsonl` |
| 4 性能/尾延迟/内存/回执 | `python3 -m acq.cli bench` | `reports/benchmark_report.json`、`reports/bench_alarm_receipts.jsonl` |
| 5 告警重放第 1 次 | `python3 -m acq.cli replay --run-label run1 --ledger reports/alarm_receipts.jsonl --report reports/replay_run1.json` | `reports/alarm_receipts.jsonl`、`replay_run1.json` |
| 6 告警重放第 2 次 | 同上 `--run-label run2`（同一账本） | `reports/replay_run2.json` |
| 7 汇总把关 | `python3 -m acq.cli aggregate` | `reports/acceptance_report.{json,md}` |

也可单独运行任一阶段，例如：

```bash
make native                 # 只构建原生产物
python3 -m acq.cli selftest
python3 -m acq.cli numerics
python3 -m acq.cli bench
python3 -m acq.cli aggregate
```

## 2. 现场问题与数值解法

现场现象：读数平稳，但叠加较大稳定底值后，同一波动算出的强度出现负值/归零；
安培↔毫安换算后部分窗强度与告警等级对不上；大量时间耗在逐窗交接与视图整理。

根因是旧算法在原始大底值坐标上做

```
mean = Σx/n ;  var = Σx²/n − mean² ;  std = sqrt(max(0, var))
```

`Σx²/n` 与 `mean²` 是两个 ~B² 的大数，其差却是 ~σ² 的小量，FP64 相消后
相对误差可远超 1e-8；负方差被“防负”钳成 0，于是极小但真实的波动被归零、
告警等级随之翻转。单位 ×1000 把底值数值再放大三个数量级，相消更严重，
换算回 /1000 也救不回已经丢失的信息。本工程的反证数据（验收中自动复现）：

| 样例 | 高精度参考强度 | 旧朴素算法 | 本交付内核 |
| --- | ---: | ---: | ---: |
| 底值 1000 + 成对扰动 2⁻⁴⁰（~9.1e-13） | 9.0949e-13 | **0（归零）** | 9.0949e-13（误差 0） |
| 32 读数零和整数格扰动 @B=1000 | 2.0337e-12 | **0** | 2.0337e-12（rel 4.9e-17） |
| ULP 级随机网格 @B=1e12 | 4.3719e-4 | **0** | 4.3719e-4（rel 4.6e-17） |
| 5000 ± 1e-6 均匀 32 点 | 5.7423e-7 | **0** | 5.7423e-7（rel 2.1e-17） |

> 探针还表明：直接在原始坐标上使用普通 Welford 递推，在“扰动只有底值几个
> ULP”时均值舍入会带来 1e-2~1e-7 的强度相对误差，**同样过不了 1e-8**。
> 因此交付内核采用更稳的方法（见 `native/acq_kernel.cpp`）：

1. **首值锚定平移**：`y_j = x_j − a`（`a` 为窗内首个读值）。波动远小于底值时
   两数同量级，FP 减法按 Sterbenz 引理精确，稳定底值被整体消去——同一扰动加上
   任意可精确表示的底值，平移后的 `y` 完全相同，强度与告警天然等价；
   ULP 级真实波动也不会被均值舍入吞掉。
2. **Neumaier 补偿求和**求 `mean(y)`，再在小坐标上补偿累加离均差平方和，
   `strength = sqrt(S/n)`（总体标准差，ddof=0），中心读数回原坐标 `a + mean(y)`。
3. 所有统计以**实际读入的 FP64 值**为输入；独立裁判用 Python `Decimal`（80 位
   精度，`Decimal(float)` 取每个二进制浮点数的精确值）重算均值/标准差，
   在 Decimal 域比较，门限相对误差 **1e-8**；参考为零（恒定窗）时要求输出
   严格为 `0.0`。

## 3. 验收规格 → 程序证据映射

| 规格要求 | 实现与证据 |
| --- | --- |
| 中心=完整窗算术均值；强度=完整窗总体标准差；单位与输入一致 | `native/acq_kernel.cpp`（`acq_batch`）、`acq/reference.py::high_precision_stats`；`numerical_report.json` 98 个用例最大误差 1.17e-16 |
| 以实际读入 FP64 为高精度参考输入，相对误差 ≤1e-8；参考为零输出为零 | Decimal 80 位裁判逐用例比对；`numeric_reference_rel_error_le_1e-8`、`zero_reference_strength_output_exactly_zero` 两项 PASS |
| 恒定读数无漂移；成对正负扰动不改变围绕的基准 | `constant` 7 例强度严格 0、中心严格等于底值；`large_baseline`/`boundary` 幂次二成对例中心=基准、强度=扰动 |
| 同一扰动加可精确表示稳定底值，强度与告警等价 | `baseline_equivalence` 8 例（两组格点扰动，扰动-only vs 加底）强度相对差 ≤1e-12、告警一致；检查 `stable_baseline_addition_equivalence` |
| 可表示范围内的极小真实波动不得归零 | `tiny_fluctuation` 12 例（B=1000/1e6/1e12 的整数 ULP 网格）全部 `strength>0`，最大 rel 9.2e-17；检查 `tiny_representable_fluctuation_not_zeroed` |
| 不同到达次序同一判定 | 描述符确定性乱序变体与基准逐窗比对，统计差 0、质量/告警一致 |
| 换算前后仍可区分全部变化的样例，单位换回与参考一致 | `unit_A_mA_roundtrip_eligible_samples_match_reference`：96 个合格窗（转换本征损失 ≤1e-9）换回 A 最大 rel **2.36e-11**，三路告警（直算 A / mA 判定 / 换回判定）零分歧；另设 8 个转换边界证据窗量化 ×1000 舍入极限 |
| 不同布局/倒序/非连续输入，输出对应原测点与窗 | 6 种布局：连续密集、描述符乱序、读数倒序（stride=-1）、跨步平面（stride=N）、带 NaN 间隙行（pitch=48）、随机散落非连续；原生 ABI 回显 `point_id/window_id` 并在绑定中断言；`layout_..._invariant` PASS，倒序最大差 4.6e-15 |
| 空窗/非有限值明确标识，坏窗不污染别的结果 | 质量位 `OK/EMPTY/NON_FINITE/INVALID`；13 窗混合批（6 好 + 空/NaN/+Inf/-Inf/越界/零步长/负计数）标志精确，6 个好窗对 Decimal 最大误差 9.3e-17；原生与标量标志完全一致 |
| 每路可配置非负阈值；合法窗达到阈值才告警；含等于边界 | `config/thresholds.json`（12 路，加载时校验非负）；阈值=幂次二强度及上下 1 ULP 的精确三元组断言 inclusive `>=`；阈值 0 通道恒告警 |
| 同一窗拆批/重放不重复告警 | `AlarmLedger` 以 `(point_id,window_id)` 为键、append-only JSONL 持久化；进程内拆批+批内重复+整场景重放（192 窗/104 告警）仅 104 条；跨进程两次 `replay`：run1 104 新增、run2 0 新增；基准两组布局同批也只 12,288 条 |
| 固定 CPU、单线程；32,768 窗×32 读数；Python 调原生 vs 纯解释器标量；计时含整理与返回；预热后 ≥5 次；连续/跨步中位加速 ≥5× | `acq/bench.py`：进程自钉单核（脚本另用 `taskset -c 0`），内核无线程；预热 5、实测 21；计时区间覆盖描述符/视图整理+计算+结果物化；`benchmark_report.json` 连续 8.30×、跨步 6.90×（另附对紧凑直读标量 8.55×/6.96×） |
| 额外常驻内存峰值 ≤64 MiB | `ru_maxrss − 基线 VmRSS` 口径，47.38 MiB；报告含基线/峰值/缓冲明细 |
| 记录两组尾延迟与实际告警回执 | 每组每后端 21 个端到端样本的 median/p50/p95/p99/min/max/全样本；`bench_alarm_receipts.jsonl` 12,288 条真实回执 |
| 本地数值对照、真实原生构建、上层入口、告警回执同时跑通 | `scripts/run_acceptance.sh` 七阶段顺序执行，`aggregate` 独立读各阶段 JSON 把关，写 `acceptance_report.json/md`，全 PASS 才退出 0 |

## 4. 目录结构

```
/workspace
├── scripts/run_acceptance.sh      # 从空工程一键重放的规范入口（taskset 单核）
├── Makefile                       # make all / native / selftest / numerics / bench / accept / clean
├── config/thresholds.json         # 12 个测点的非负告警阈值（可改，验收确定性重放）
├── native/
│   ├── acq_kernel.h               # 纯 C ABI 与质量位/告警常量
│   ├── acq_kernel.cpp             # 锚定平移+Neumaier 补偿内核（acq_batch）
│   └── selftest.cpp               # 原生独立自检（构建为 build/acq_native_selftest）
├── acq/
│   ├── model.py                   # Quality 位、WindowSpec/WindowResult、AlarmReceipt、幂等 Ledger
│   ├── reference.py               # Decimal 高精度裁判、稳定纯标量基线、旧朴素算法复现
│   ├── native.py                  # ctypes 绑定（并行数组 ABI、零拷贝、身份回显校验）
│   ├── dataset.py                 # 确定性数据：98 数值用例/6 布局/坏窗/单位/192 告警场景/32768 负载
│   ├── pipeline.py                # 上层 AcquisitionService（后端切换 + 回执落账）
│   ├── bench.py                   # 基准/尾延迟/内存/基准回执
│   ├── acceptance.py              # 各阶段检查与 aggregate 汇总
│   └── cli.py                     # build/selftest/numerics/bench/replay/aggregate/accept
└── reports/                       # 运行后生成（已 gitignore）：报告 JSON/MD、日志、回执 JSONL
```

## 5. 性能口径说明（避免“只算内核”的偏向）

- **同一输入、同一输出范围**：原生与标量消费同一 `array('d')` 扁平缓冲与同一组
  `WindowSpec`，返回同构的 `WindowResult` 列表（8 字段）；计时前先做逐窗
  FP64 对照（质量/告警完全一致、强度相对差 0~1e-16）。
- **计时包含整理与返回**：原生侧每次计时都执行 `WindowSpec → 紧凑并行
  array` 打包、输出数组分配、单次 `acq_batch` 交接、输出 `.tolist()` 与
  `WindowResult` 物化；标量侧每次计时都执行逐窗视图整理（列表推导 gather）、
  两遍稳定标量统计与同样的结果物化。库加载与一次性初始化在预热前完成，不计入样本。
- **两组布局**：`contiguous` 为密集 `[窗0×32][窗1×32]…`（stride=1）；
  `strided` 为时间主序转置的平面布局 `buf[j*N+i]`，窗内相邻读数步长
  `stride=N=32768`（缓存不友好，模拟多通道采集缓冲的跨步访问）。
- **统计量**：每后端 5 次预热后重复 21 次，报告全部样本与 p50/p95/p99/max；
  加速比 = 标量基线中位耗时 / 原生中位耗时，门槛按**指定标量基线**
  （`scalar_process_buffer(materialize_views=True)`，与内核同构的稳定算法）
  判定，两组均须 ≥5。报告同时给出对“紧凑直读、不物化视图”标量变体的加速比
  作为更保守的参照（最后一次干净重放 8.55× / 6.96×，仍全部过线）。
- **内存**：基准为独立 CLI 进程运行；`extra_peak_rss_mib =
  ru_maxrss（KiB）− 导入后、负载前的 VmRSS`。大批量回执账本仅保留去重键，
  回执正本在 JSONL。

## 6. 告警回执与幂等语义

- 回执字段：`receipt_id`（由 `(point_id,window_id)` 与内容 FP64 位指纹派生的
  确定性 SHA256 前缀）、`dedup_key="point_id:window_id"`、测点/窗 id、
  `alarm_level`、`threshold/strength/center`、`quality`、`content_sha256`、
  `batch_id`、`seq`；每行一个 JSON，追加写并 `flush+fsync`。
- 去重键是窗的身份：同一窗无论拆成多批、在一批内重复出现、还是新进程重放
  同一夹具，账本加载既有键后都不会再产生回执。验收用两次独立 `replay` 进程
  固化该证据（`replay_run1.json` / `replay_run2.json`）。
- 只有 `quality==OK` 且 `strength >= threshold`（阈值非负，等号告警）的窗
  才产生回执；空窗/非有限/非法窗只打质量标记。

## 7. 环境与复现备注

- 依赖：Python ≥ 3.9（仅标准库；**不依赖 numpy**）、C++17 编译器（g++/clang++）、
  GNU make、bash、`taskset`（可选，缺失时 Python 内 `sched_setaffinity` 自钉）。
- 已验证环境：Linux 6.8 aarch64、g++ 12.2.0、Python 3.11.2（CPython）。
  所有数据由固定种子确定性生成，重复运行数值结果一致；计时数值随机器负载
  波动，报告保留全部样本，门槛按中位数判定并留有余量。
- 想调整规模/重复次数：改 `acq/bench.py` 顶部 `N_WINDOWS / READINGS_PER_WINDOW /
  WARMUP / REPEATS / SPEEDUP_GATE / EXTRA_RSS_LIMIT_MIB`；阈值改
  `config/thresholds.json`（`replay` 与进程内去重场景自动读取）。
- 原生 ABI 见 `native/acq_kernel.h`，也可用任意 ctypes/cffi 宿主直接调用
  `build/libacq_kernel.so`；`python3 -m acq.cli selftest` 是不依赖 Python 的
  原生侧回归。
