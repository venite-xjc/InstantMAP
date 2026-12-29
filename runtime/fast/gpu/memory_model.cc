// Aggregate observations in image order. No keypoint sorting or track packing.
#include <cstdint>
#include <memory>
#include <new>

struct Accumulator {
    std::uint32_t sum[3]{};
    int last_view = -1;
};

// Reproduce np.rint(sum / length), including ties, without depending on the
// rounding mode of a host application embedding the reconstruction pipeline.
static std::uint8_t average(std::uint32_t sum, std::uint32_t length) {
    const auto q = sum / length, twice = 2 * (sum % length);
    return static_cast<std::uint8_t>(q + (twice > length || (twice == length && (q & 1))));
}

extern "C" int color_tracks(int views, int stride, int points,
        const std::int32_t* ids, const std::int32_t* sizes,
        const std::uintptr_t* colors, std::int32_t* counts,
        std::int32_t* lengths, std::uint8_t* rgb) {
    if (views < 1 || views > 4096 || stride < 1 || stride > 8192 || points < 1) return 1;
    std::unique_ptr<Accumulator[]> accum(new (std::nothrow) Accumulator[points]);
    if (!accum) return 2;
    for (int p = 0; p < points; ++p) lengths[p] = 0;
    for (int i = 0; i < views; ++i) {
        const auto* row = ids + i * stride;
        const auto* pixels = reinterpret_cast<const std::uint8_t*>(colors[i]);
        int support = 0;
        for (int j = 0; j < stride; ++j) {
            const int p = row[j];
            if (p == -1) continue;
            if (p < 0 || p >= points || j >= sizes[i]) return 3;
            auto& a = accum[p];
            if (a.last_view == i) return 4;
            a.last_view = i;
            for (int c = 0; c < 3; ++c) a.sum[c] += pixels[3*j + c];
            ++lengths[p];
            ++support;
        }
        if (!support) return 5;
        counts[i] = support;
    }
    for (int p = 0; p < points; ++p) {
        if (lengths[p] < 2) return 6;
        for (int c = 0; c < 3; ++c) rgb[3*p + c] = average(accum[p].sum[c], lengths[p]);
    }
    return 0;
}
