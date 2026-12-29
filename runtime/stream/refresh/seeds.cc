// One pass over retained tracks. A point gets its newest training color.
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <vector>

extern "C" int seed_cloud(int n, int stride, int count, int rows, double scale,
        const std::int32_t* frames, const std::int32_t* ids, const std::uint8_t* rgb,
        const double* xyz, float* out_points, float* out_rgb) {
    std::vector<const std::uint8_t*> latest(count);
    for (int i = 0; i < n; ++i) {
        int f = frames[i];
        // The caller selects the train-only frame list. Phone mode
        // has no evaluation subset and can legitimately include frame zero.
        if (f < 0 || f >= rows) return -1;
        auto base = static_cast<std::size_t>(f) * stride;
        for (int j = 0; j < stride; ++j) {
            auto p = ids[base+j];
            if (p < 0) continue;
            if (p >= count) return -2;
            latest[p] = rgb + 3 * (base+j);
        }
    }
    int size = 0;
    for (int p = 0; p < count; ++p) {
        auto color = latest[p];
        auto point = xyz + 3 * p;
        if (!color || !std::isfinite(point[0]) || !std::isfinite(point[1]) ||
                !std::isfinite(point[2])) continue;
        for (int j = 0; j < 3; ++j) {
            out_points[3*size+j] = static_cast<float>(point[j] * scale);
            out_rgb[3*size+j] = static_cast<float>(color[j] / 255.0);
        }
        ++size;
    }
    return size;
}
