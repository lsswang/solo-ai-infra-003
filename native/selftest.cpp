/*
 * selftest.cpp —— 原生内核的独立自检可执行文件。
 * 直接链接 acq_kernel.o，覆盖：恒定窗零强度、大底值+极小扰动、成对正负扰动、
 * 边界阈值（含等于）、空窗/NaN/越界隔离、跨步与倒序、身份回显。
 * 全部通过打印 NATIVE_SELFTEST_OK 并以 0 退出。
 */
#include "acq_kernel.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_failures = 0;

static void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("NATIVE_SELFTEST_FAIL: %s\n", what);
        ++g_failures;
    }
}

static bool almost_eq(double a, double b, double rel = 1e-12) {
    if (b == 0.0) return a == 0.0;
    return std::fabs(a - b) <= rel * std::fabs(b);
}

/* 一次批处理的简易封装，返回第 0 个窗结果。 */
struct One {
    double center = 0.0, strength = 0.0, threshold = 0.0;
    uint32_t quality = 0;
    int32_t alarm = -1, pid = -1;
    int64_t wid = -1;
};

static One run_one(const std::vector<double>& values, int32_t pid, int64_t wid,
                   int32_t count, int32_t stride, int64_t offset, double threshold) {
    std::vector<int64_t> wids{wid};
    std::vector<int32_t> pids{pid}, counts{count}, strides{stride};
    std::vector<int64_t> offsets{offset};
    std::vector<double> thrs{threshold};
    One o;
    double oc = 0, os = 0;
    uint32_t oq = 99;
    int32_t oa = -1, opid = -1;
    int64_t owid = -1;
    int32_t rc = acq_batch(values.data(), static_cast<int64_t>(values.size()),
                           wids.data(), pids.data(), counts.data(), strides.data(),
                           offsets.data(), thrs.data(), 1,
                           &oc, &os, &oq, &oa, &opid, &owid);
    check(rc == 0, "acq_batch return code");
    o.center = oc; o.strength = os; o.quality = oq; o.alarm = oa; o.pid = opid; o.wid = owid;
    return o;
}

int main() {
    std::printf("kernel version: %s\n", acq_kernel_version());

    /* 1) 恒定读数：中心即该值，强度严格为 0，无告警（阈值 > 0）。 */
    {
        std::vector<double> v(32, 1000.0);
        One r = run_one(v, 7, 1, 32, 1, 0, 0.001);
        check(r.quality == ACQ_Q_OK, "constant quality ok");
        check(r.center == 1000.0, "constant center exact");
        check(r.strength == 0.0, "constant strength exactly zero");
        check(r.alarm == ACQ_ALARM_NONE, "constant no alarm");
        check(r.pid == 7 && r.wid == 1, "identity echo");
    }

    /* 2) 大底值 1e12 + 可表示极小成对扰动 d=2^-10（=8*ulp? 这里 d 远大于 ulp）。 */
    {
        const double B = 1e12;
        const double d = std::ldexp(1.0, -10);  /* 2^-10，精确 */
        std::vector<double> v = {B + d, B - d};
        One r = run_one(v, 1, 2, 2, 1, 0, d);
        check(r.quality == ACQ_Q_OK, "large-baseline quality");
        check(almost_eq(r.center, B, 1e-15), "large-baseline center ~ B");
        check(r.strength == d, "large-baseline strength bit-exact d (no cancellation)");
        check(r.alarm == ACQ_ALARM_RAISED, "boundary equality raises alarm");

        One r_above = run_one(v, 1, 2, 2, 1, 0, std::nextafter(d, std::numeric_limits<double>::infinity()));
        check(r_above.alarm == ACQ_ALARM_NONE, "threshold one ulp above -> no alarm");

        One r_below = run_one(v, 1, 2, 2, 1, 0, std::nextafter(d, 0.0));
        check(r_below.alarm == ACQ_ALARM_RAISED, "threshold one ulp below -> alarm");
    }

    /* 3) 小尺度：基准 2^-20，扰动 2^-30，强度必须存活且精确。 */
    {
        const double c = std::ldexp(1.0, -20);
        const double d = std::ldexp(1.0, -30);
        std::vector<double> v = {c - d, c + d};
        One r = run_one(v, 2, 3, 2, 1, 0, 0.0);
        check(r.strength == d && r.strength > 0.0, "tiny fluctuation not zeroed");
        check(r.alarm == ACQ_ALARM_RAISED, "threshold 0 -> legal window alarms");
    }

    /* 4) 空窗 / NaN / Inf / 越界：标记正确且不告警。 */
    {
        std::vector<double> v(32, 1.0);
        One e = run_one(v, 3, 4, 0, 1, 0, 0.01);
        check(e.quality == ACQ_Q_EMPTY && e.strength == 0.0 && e.alarm == 0, "empty flagged");

        std::vector<double> nanv = {1.0, std::nan(""), 2.0, 3.0};
        One n = run_one(nanv, 3, 5, 4, 1, 0, 0.01);
        check(n.quality == ACQ_Q_NONFINITE && std::isnan(n.strength) && n.alarm == 0, "nan flagged");

        std::vector<double> infv = {1.0, std::numeric_limits<double>::infinity(), 2.0};
        One inf = run_one(infv, 3, 6, 3, 1, 0, 0.01);
        check(inf.quality == ACQ_Q_NONFINITE, "+inf flagged");

        One oob = run_one(v, 3, 7, 32, 1, 30, 0.01);  /* offset 30 + 31 越界 */
        check(oob.quality == ACQ_Q_INVALID && std::isnan(oob.strength), "out-of-range flagged");

        One zero_stride = run_one(v, 3, 8, 4, 0, 0, 0.01);
        check(zero_stride.quality == ACQ_Q_INVALID, "zero stride flagged");
    }

    /* 5) 跨步平面布局：buf[j*N+i]，窗 i 的 stride=N, offset=i；与连续结果一致。 */
    {
        const int N = 4, W = 8;
        std::vector<double> logical(N * W);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < W; ++j)
                logical[i * W + j] = 100.0 + (i + 1) * 0.5 + ((j % 2) ? 0.25 : -0.25) * (i + 1);
        std::vector<double> planar(N * W);
        for (int j = 0; j < W; ++j)
            for (int i = 0; i < N; ++i)
                planar[j * N + i] = logical[i * W + j];

        std::vector<int64_t> wids{N - 1};
        std::vector<int32_t> pids{9}, counts{W}, strides{N};
        std::vector<int64_t> offsets{N - 1};
        std::vector<double> thrs{1e9};  /* 不告警，只看统计 */
        double oc = 0, os = 0; uint32_t oq = 0; int32_t oa = 0, opid = 0; int64_t owid = 0;
        int32_t rc = acq_batch(planar.data(), (int64_t)planar.size(), wids.data(), pids.data(),
                              counts.data(), strides.data(), offsets.data(), thrs.data(), 1,
                              &oc, &os, &oq, &oa, &opid, &owid);
        check(rc == 0 && oq == ACQ_Q_OK, "planar strided ok");

        One cont = run_one(logical, 9, N - 1, W, 1, (N - 1) * W, 1e9);
        check(almost_eq(oc, cont.center, 1e-14), "strided center matches contiguous");
        check(almost_eq(os, cont.strength, 1e-14), "strided strength matches contiguous");
    }

    /* 6) 倒序读取：offset 指向末元素，stride=-1，结果与正序相同。 */
    {
        std::vector<double> v = {1.0, 2.0, 3.0, 4.0};
        One fwd = run_one(v, 1, 9, 4, 1, 0, 1e9);
        One rev = run_one(v, 1, 9, 4, -1, 3, 1e9);
        check(rev.quality == ACQ_Q_OK, "negative stride ok");
        check(almost_eq(rev.center, fwd.center, 1e-15), "reverse center invariant");
        check(almost_eq(rev.strength, fwd.strength, 1e-15), "reverse strength invariant");
    }

    if (g_failures == 0) {
        std::printf("NATIVE_SELFTEST_OK\n");
        return 0;
    }
    std::printf("NATIVE_SELFTEST_FAILED count=%d\n", g_failures);
    return 1;
}
