// Small CPU loops fused to avoid duplicating the full correspondence graph.
// Build with -O3 -std=c++17 -ffp-contract=off -shared -fPIC.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

using Id = std::int32_t;

// Convert edge-local feature IDs to global IDs while gathering and
// calibrating observations. Only the private concatenated copy is modified.
extern "C" int pose_links(int n, int stride, int ncoord, int nlinks,
        const Id* offsets, const Id* ij, const double* xy, const double* K,
        Id* links, float* uv) {
    if (stride <= 0 || ncoord % stride || offsets[0] || offsets[n] != nlinks
        || !(K[0] > 0)) return -1;
    for (int i = 0; i < n; ++i) {
        const int a = ij[2*i], b = ij[2*i+1];
        if (a < 0 || b < 0 || a >= ncoord/stride || b >= ncoord/stride ||
            offsets[i] >= offsets[i+1] || offsets[i+1] > nlinks) return -2;
        for (int j = offsets[i]; j < offsets[i+1]; ++j) {
            Id& x = links[2*j];
            Id& y = links[2*j+1];
            if (x < 0 || x >= stride || y < 0 || y >= stride) return -3;
            x += a * stride;
            y += b * stride;
            uv[4*j]   = float((xy[2*x]   - K[1])/K[0]);
            uv[4*j+1] = float((xy[2*x+1] - K[2])/K[0]);
            uv[4*j+2] = float((xy[2*y]   - K[1])/K[0]);
            uv[4*j+3] = float((xy[2*y+1] - K[2])/K[0]);
        }
    }
    return 0;
}

extern "C" int pose_filter_links(int n, int m, const Id* offsets,
        const std::uint8_t* good, const Id* valid, const Id* links, Id* out) {
    if (offsets[0] || offsets[n] != m) return -1;
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        if (offsets[i] >= offsets[i+1] || offsets[i+1] > m) return -2;
        if (!good[i]) continue;
        for (int j = offsets[i]; j < offsets[i+1]; ++j) {
            if (valid[j]) {
                out[2*kept] = links[2*j];
                out[2*kept+1] = links[2*j+1];
                ++kept;
            }
        }
    }
    return kept;
}

// Keep the same order and the same per-point >=3 observation criterion as
// direct.filter_obs. Each point owns offsets[p]..offsets[p+1].
extern "C" int pose_filter_obs(int nc, int np, int no, const double* cams,
        const double* K, const double* X, const Id* ids, const double* uv,
        const Id* offsets, double threshold, double* outX, Id* outIds,
        double* outUv, Id* outOffsets) {
    if (offsets[0] || offsets[np] != no) return -1;
    int points = 0, count = 0;
    outOffsets[0] = 0;
    for (int p = 0; p < np; ++p) {
        if (offsets[p] >= offsets[p+1] || offsets[p+1] > no) return -2;
        const int first = count;
        const double* q = X+3*p;
        for (int j = offsets[p]; j < offsets[p+1]; ++j) {
            const Id c = ids[2*j];
            if (c < 0 || c >= nc || ids[2*j+1] != p) return -3;
            const double* a = cams+12*c;
            auto row = [&](int i) {
                const double* r = a+3*i;
                return (r[0]*q[0] + r[1]*q[1] + r[2]*q[2]) + a[9+i];
            };
            const double z = std::max(row(2), 1.e-8);
            const double x = row(0)/z, y = row(1)/z;
            const double f = K[0]*(1. + K[3]*(x*x + y*y));
            const double dx = x*f + K[1] - uv[2*j];
            const double dy = y*f + K[2] - uv[2*j+1];
            if (dx*dx + dy*dy < threshold*threshold) {
                outIds[2*count] = c;
                outIds[2*count+1] = points;
                std::memcpy(outUv+2*count, uv+2*j, 2*sizeof(double));
                ++count;
            }
        }
        if (count-first >= 3) {
            std::memcpy(outX+3*points, q, 3*sizeof(double));
            outOffsets[++points] = count;
        } else {
            count = first;
        }
    }
    return points;
}

extern "C" void normalize_pixels(int n, int stride, const double* const* xy, const Id* counts,
                                 int w, int h, float* dst){
    const double scale=.5*std::max(w,h);
    for(int i=0;i<n;i++){
        float* out=dst+2*i*stride;
        for(int j=0;j<counts[i];j++){
            out[2*j]=float((xy[i][2*j]-.5*w)/scale);
            out[2*j+1]=float((xy[i][2*j+1]-.5*h)/scale);
        }
    }
}

// Remove rejected pairs in one pass, using a single contiguous allocation.
extern "C" int unroll_inliers(int count,int k,const Id* packed,const Id* len,
                               Id* offset, unsigned* out){
    int n=0;
    offset[0]=0;
    for(int i=0;i<count;i++){
        if(len[i]<0 || len[i]>k)return -1;
        for(int j=0;j<len[i];j++){
            int v=packed[i*k+j];
            if(v<0)continue;
            out[2*n]=v&65535;
            out[2*n+1]=unsigned(v)>>16;
            n++;
        }
        offset[i+1]=n;
    }
    return n;
}
