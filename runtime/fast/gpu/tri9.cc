// connect_tracks stores candidates in order, with keys increasing within
// each track. solve_tracks only deletes keys and renumbers surviving tracks
// in that same order. Reuse this ordering for both BA consumers.
#include <cstdint>
#include <cstring>
#include <limits>

extern "C" int pack_ordered(int n, int pitch, int points, int count,
        const int32_t* links, const int32_t* assignment, const double* coords,
        int32_t* obs, int32_t* offsets, double* uv) {
    if (n <= 0 || pitch <= 0 || points <= 0 || count <= 0 ||
        n > std::numeric_limits<int>::max() / pitch || count > n * pitch)
        return -1;
    int current = -1, previous = -1, used = 0;
    for (int i = 0; i < count; ++i) {
        const int key = links[i];
        if (key < 0 || key >= n * pitch) return -2;
        const int id = assignment[key];
        if (id == -1) continue;
        if (id != current) {
            if (id != current + 1 || id >= points) return -3;
            offsets[++current] = used;
            previous = -1;
        }
        const int camera = key / pitch;
        if (camera <= previous) return -4;
        previous = camera;
        obs[2LL * used] = camera;
        obs[2LL * used + 1] = id;
        std::memcpy(uv + 2LL * used, coords + 2LL * key, 2 * sizeof(double));
        ++used;
    }
    if (current + 1 != points) return -5;
    offsets[points] = used;
    return used;
}
