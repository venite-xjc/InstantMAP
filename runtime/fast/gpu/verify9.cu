// The verifier and its pair-number-dependent RANSAC samples are identical
// to v8. Only the way we return inliers to the host changes.
#include "verify.cu"
#include <climits>
#include <cstring>

namespace {
constexpr int kThreads = 128;

// One warp owns a complete row. Load each chunk before writing its
// surviving keys to the left. The original feature order breaks ties in
// downstream track building and must not depend on block scheduling.
__global__ void packRows(int count, int k, const int* sizes, int* keys, int* offsets) {
    int p = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (p >= count) return;
    int lane = threadIdx.x & 31, n = sizes[p], kept = 0;
    int* row = keys + p * k;
    for (int i = 0; i < n; i += 32) {
        int key = i + lane < n ? row[i + lane] : -1;
        unsigned mask = __ballot_sync(~0u, key >= 0);
        int dst = kept + __popc(mask & ((1u << lane) - 1u));
        __syncwarp();
        if (key >= 0) row[dst] = key;
        __syncwarp();
        kept += __popc(mask);
    }
    // Same acceptance test as fast_pose.edges after rejecting outliers.
    if (!lane) offsets[p + 1] = kept >= 16 ? kept : 0;
}

// A few thousand row counts. No device-wide scan workspace or host prefix.
__global__ void scanRows(int count, int* offsets) {
    int lane = threadIdx.x, base = 0;
    if (!lane) offsets[0] = 0;
    for (int i = 1; i <= count; i += 32) {
        int j = i + lane, v = j <= count ? offsets[j] : 0;
        #pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            int left = __shfl_up_sync(~0u, v, step);
            if (lane >= step) v += left;
        }
        if (j <= count) offsets[j] = base + v;
        base += __shfl_sync(~0u, v, 31);
    }
}

__global__ void gatherRows(int k, const int* keys, const int* offsets, int* output) {
    int p = blockIdx.x, start = offsets[p], n = offsets[p + 1] - start;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        output[start + i] = keys[p * k + i];
}
}

// meta consists of count+1 prefix offsets, count raw sizes and count 3x3
// float matrices. All three fit in a single small D2H transfer.
extern "C" int verify9(const float2* xy, int n, int k, const int2* pairs, int count,
                       const void* raw, int device_rows, int trials, float threshold,
                       int* meta, int* packed) {
    if (n < 2 || k < 256 || k % 256 || k > 8192 || n > INT_MAX / k ||
        count < 1 || count > 65535 || trials < 1 || trials > INT_MAX / count / 9)
        return -1;
    size_t total = size_t(count) * k;
    Buffer<float2> coords;
    Buffer<int2> links;
    Buffer<const int*> table;
    Buffer<int> matches, keys, head;
    Buffer<float4> pts;
    Buffer<float> hypotheses;
    Buffer<unsigned long long> best;
    TRY(coords.alloc(n * k));
    TRY(links.alloc(count));
    if (device_rows) {
        TRY(table.alloc(count));
        TRY(cudaMemcpy(table.p, raw, count * sizeof(int*), cudaMemcpyHostToDevice));
    } else {
        TRY(matches.alloc(total));
        TRY(cudaMemcpy(matches.p, raw, total * sizeof(int), cudaMemcpyHostToDevice));
    }
    TRY(keys.alloc(total));
    TRY(pts.alloc(total));
    TRY(head.alloc(11 * count + 1));
    TRY(hypotheses.alloc(count * trials * 9));
    TRY(best.alloc(count));
    int* offsets = head.p;
    int* sizes = offsets + count + 1;
    float* fund = reinterpret_cast<float*>(sizes + count);
    TRY(cudaMemcpy(coords.p, xy, size_t(n) * k * sizeof(float2), cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(links.p, pairs, count * sizeof(int2), cudaMemcpyHostToDevice));
    TRY(cudaMemset(best.p, 0, count * sizeof(unsigned long long)));
    // Only keys in [0, sizes[p]) are read. compact initializes that whole slice.
    compact<<<count,256>>>(coords.p, links.p, matches.p, table.p, k, pts.p, keys.p, sizes);
    ransac<<<dim3((trials+7)/8,count),256>>>(pts.p, sizes, k, trials, threshold*threshold,
                                            hypotheses.p, best.p);
    refine<<<count,128>>>(pts.p, keys.p, sizes, k, trials, threshold*threshold,
                          hypotheses.p, best.p, fund);
    packRows<<<(count+3)/4,kThreads>>>(count, k, sizes, keys.p, offsets);
    scanRows<<<1,32>>>(count, offsets);
    // Reuse the dead point buffer (16 bytes per input match, 4 needed).
    int* compacted = reinterpret_cast<int*>(pts.p);
    gatherRows<<<count,kThreads>>>(k, keys.p, offsets, compacted);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(meta, head.p, (11 * count + 1) * sizeof(int), cudaMemcpyDeviceToHost));
    if (meta[count] < 0 || size_t(meta[count]) > total) return -2;
    if (meta[count]) TRY(cudaMemcpy(packed, compacted, meta[count] * sizeof(int), cudaMemcpyDeviceToHost));
    return 0;
}

// Host-side copy in pair order, optionally capping each edge for relative
// pose estimation or adding the image base used by the track builder.
extern "C" int links9(int n, int m, int limit, int stride, const int* offsets,
                      const int* pairs, const int* input, int capacity, int* out) {
    if (limit < 0 || stride < 0 || offsets[0] || offsets[n] != m) return -1;
    int used = 0;
    for (int p = 0; p < n; ++p) {
        int i = offsets[p], j = offsets[p+1];
        if (j < i || j > m) return -1;
        int taken = std::min(j - i, limit);
        if (taken > capacity - used) return -1;
        if (stride) {
            int a = pairs[2*p] * stride, b = pairs[2*p+1] * stride;
            for (int t = 0; t < taken; ++t) {
                out[2*(used+t)] = a + input[2*(i+t)];
                out[2*(used+t)+1] = b + input[2*(i+t)+1];
            }
        } else if (taken) {
            std::memcpy(out + 2*used, input + 2*i, size_t(taken)*2*sizeof(int));
        }
        used += taken;
    }
    return used;
}
