/*
 * 配电房采集验收 —— 原生逐窗统计内核 (C++17)
 *
 * 设计要点（对应验收规格）：
 *  - 中心读数 = 完整窗算术平均值；波动强度 = 完整窗总体标准差 (ddof=0)。
 *  - 以首读值锚定平移 + Neumaier 补偿两遍 FP64 计算，不在大底值坐标上做
 *    sum(x^2)-n*mean^2 相消，也避免普通 Welford 均值在 ULP 级扰动下的舍入偏差；
 *    因而“大稳定底值 + 极小扰动”不会出现负值/归零，加可精确表示的底值后
 *    强度与告警等价，真实极小波动不会被归零。
 *  - 每个窗由描述符描述：values[offset + j*stride]，stride 允许为负（倒序），
 *    支持连续、跨步平面、带间隙行布局、任意非连续偏移。
 *  - 空窗 / 非有限值 / 非法描述符逐窗打质量标记并隔离，绝不影响同批其他窗。
 *  - 告警仅对“已确认合法窗”判定：strength >= threshold（阈值非负，含等于边界）。
 *
 * ABI 为纯 C 接口，便于 Python ctypes 正常调用；单线程、无全局可变状态。
 */
#ifndef ACQ_KERNEL_H
#define ACQ_KERNEL_H

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/* 质量位掩码（与 acq/model.py 中 Quality 保持一致） */
#define ACQ_Q_OK         0u   /* 合法完整窗 */
#define ACQ_Q_EMPTY      1u   /* 空窗：count == 0 */
#define ACQ_Q_NONFINITE  2u   /* 窗内存在 NaN / +Inf / -Inf */
#define ACQ_Q_INVALID    4u   /* 描述符非法或寻址越界 */

#define ACQ_ALARM_NONE   0
#define ACQ_ALARM_RAISED 1

/* 返回值：0 成功；负值表示整批致命参数错误（空指针 / n_windows<0 / 容量不足）。
 * 逐窗问题通过 out_quality 表达，不会使整批失败。 */
int32_t acq_batch(const double* values,
                  int64_t n_values,
                  const int64_t* window_ids,
                  const int32_t* point_ids,
                  const int32_t* counts,
                  const int32_t* strides,
                  const int64_t* offsets,
                  const double* thresholds,
                  int32_t n_windows,
                  double* out_center,
                  double* out_strength,
                  uint32_t* out_quality,
                  int32_t* out_alarm,
                  int32_t* out_point_id,
                  int64_t* out_window_id);

const char* acq_kernel_version(void);

#ifdef __cplusplus
}
#endif

#endif /* ACQ_KERNEL_H */
