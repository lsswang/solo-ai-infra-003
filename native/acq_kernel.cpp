/*
 * acq_kernel.cpp —— 见 acq_kernel.h 的接口约定。
 * 编译产物：build/libacq_kernel.so（Python ctypes 调用）
 *          build/acq_native_selftest（native/selftest.cpp 链接本目标文件）
 *
 * 数值方法（验收 1e-8 的关键）：
 *   不直接在原始大底值坐标上做均值/方差，而是以窗内首个读值 a 为锚点平移：
 *       y_j = x_j - a
 *   当波动相对底值很小时，x_j 与 a 同数量级，FP 减法按 Sterbenz 引理精确，
 *   稳定底值被整体消去 —— 同一扰动加上任意可精确表示的底值，y 完全相同，
 *   故强度与告警等价；ULP 级的极小真实波动也不会被均值舍入吞掉。
 *   随后在小坐标 y 上用 Neumaier 补偿求和求均值、补偿求平方和，
 *   总体标准差 sqrt(S/n)；中心读数回原坐标为 a + mean(y)。
 *   该方法对“大底值 + 极小扰动”的相对误差约 1e-16，远优于 1e-8 要求；
 *   也避免了 sum(x^2)-n*mean^2 的灾难性相消（旧现场负值/归零根因）。
 */
#include "acq_kernel.h"

#include <cmath>
#include <cstdint>

namespace {

/* Neumaier 补偿求和累加器。 */
struct CompensatedSum {
    double sum = 0.0;
    double comp = 0.0;

    void add(double v) {
        const double t = sum + v;
        if (std::fabs(sum) >= std::fabs(v)) {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }

    double value() const { return sum + comp; }
};

}  // namespace


extern "C" int32_t acq_batch(const double* values,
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
                            int64_t* out_window_id) {
    if (values == nullptr || window_ids == nullptr || point_ids == nullptr ||
        counts == nullptr || strides == nullptr || offsets == nullptr ||
        thresholds == nullptr || out_center == nullptr || out_strength == nullptr ||
        out_quality == nullptr || out_alarm == nullptr ||
        out_point_id == nullptr || out_window_id == nullptr) {
        return -1;
    }
    if (n_windows < 0 || n_values < 0) {
        return -2;
    }

    for (int32_t i = 0; i < n_windows; ++i) {
        /* 先回显身份，保证任何布局/乱序下输出都能对回原测点与窗。 */
        out_point_id[i] = point_ids[i];
        out_window_id[i] = window_ids[i];
        out_alarm[i] = ACQ_ALARM_NONE;
        out_quality[i] = ACQ_Q_OK;
        out_center[i] = 0.0;
        out_strength[i] = 0.0;

        const int32_t count = counts[i];
        const int32_t stride = strides[i];
        const int64_t offset = offsets[i];
        const double threshold = thresholds[i];

        /* 空窗：明确标识，统计量定义为 0（质量位已说明其无效，不参与告警）。 */
        if (count == 0) {
            out_quality[i] = ACQ_Q_EMPTY;
            continue;
        }

        /* 非法描述符：负长度、零步长。 */
        if (count < 0 || stride == 0) {
            out_quality[i] = ACQ_Q_INVALID;
            out_center[i] = std::nan("");
            out_strength[i] = std::nan("");
            continue;
        }

        /* 寻址范围校验（stride 可为负，表示倒序读取）。 */
        const int64_t stride64 = static_cast<int64_t>(stride);
        const int64_t abs_stride = stride64 < 0 ? -stride64 : stride64;
        const int64_t span = static_cast<int64_t>(count - 1) * abs_stride;
        const int64_t lo = (stride64 > 0) ? offset : offset - span;
        const int64_t hi = (stride64 > 0) ? offset + span : offset;
        if (offset < 0 || lo < 0 || hi >= n_values) {
            out_quality[i] = ACQ_Q_INVALID;
            out_center[i] = std::nan("");
            out_strength[i] = std::nan("");
            continue;
        }

        /*
         * 锚定平移 + 补偿两遍统计。
         * 第一遍：取首值为锚，扫描有限性并对 y=x-a 做补偿求和。
         */
        const double anchor = values[offset];  /* j=0；负 stride 时即倒序末元素 */
        if (!std::isfinite(anchor)) {
            out_quality[i] = ACQ_Q_NONFINITE;
            out_center[i] = std::nan("");
            out_strength[i] = std::nan("");
            continue;
        }

        CompensatedSum y_sum;
        bool saw_nonfinite = false;
        for (int32_t j = 0; j < count; ++j) {
            const double x = values[offset + static_cast<int64_t>(j) * stride64];
            if (!std::isfinite(x)) {
                saw_nonfinite = true;
                break;
            }
            y_sum.add(x - anchor);
        }
        if (saw_nonfinite) {
            /* 坏窗隔离：不产出统计、不告警，同批其他窗在各自迭代中独立计算。 */
            out_quality[i] = ACQ_Q_NONFINITE;
            out_center[i] = std::nan("");
            out_strength[i] = std::nan("");
            continue;
        }

        const double mean_y = y_sum.value() / static_cast<double>(count);

        /* 第二遍：在平移坐标上求离均差平方和（补偿累加）。 */
        CompensatedSum sq_sum;
        for (int32_t j = 0; j < count; ++j) {
            const double x = values[offset + static_cast<int64_t>(j) * stride64];
            const double y = x - anchor;
            const double d = y - mean_y;
            sq_sum.add(d * d);
        }

        out_center[i] = anchor + mean_y;
        /* 总体标准差（除以完整窗计数 count，ddof=0）。 */
        out_strength[i] = std::sqrt(sq_sum.value() / static_cast<double>(count));

        /* 已确认合法窗才参与告警；阈值由每路配置保证非负。 */
        if (threshold >= 0.0 && out_strength[i] >= threshold) {
            out_alarm[i] = ACQ_ALARM_RAISED;
        }
    }

    return 0;
}

extern "C" const char* acq_kernel_version(void) {
    return "acq-kernel-cpp/1.1.0 (anchor-shift neumaier-fp64, c++17)";
}
