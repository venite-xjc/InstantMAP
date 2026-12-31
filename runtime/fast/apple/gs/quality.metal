// instantmap/instantgs/native/training_quality.cu. Measure the training
// image before its buffer is reused. One group owns a 32x16 channel tile.
constant float taps[11] = {
    .001028380084f, .007598758135f, .036000772128f, .109360689510f, .213005537711f,
    .266011724862f,
    .213005537711f, .109360689510f, .036000772128f, .007598758135f, .001028380084f
};
kernel void quality(device const float4 *image [[buffer(0)]], device const uchar *truth [[buffer(1)]],
                    device float2 *partial [[buffer(2)]], constant uint4 &size [[buffer(3)]],
                    uint3 tile [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    constexpr uint W = 32, H = 16, rows = H + 10, cols = W + 10;
    threadgroup float2 pixels[rows][cols];
    threadgroup float filtered[5][rows][W];
    threadgroup float2 totals[8];
    uint w = size.x, h = size.y, slot = size.z, plane = w * h;
    uint x0 = tile.x * W, y0 = tile.y * H;
    for (uint j = i; j < rows * cols; j += 256) {
        uint x = x0 + j % cols - 5, y = y0 + j / cols - 5;
        float2 value = 0;
        if (x < w && y < h) {
            uint p = y * w + x;
            value = float2(saturate(image[slot * plane + p][tile.z]),
                           float(truth[(3 * slot + tile.z) * plane + p]) / 255.f);
        }
        pixels[j / cols][j % cols] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint x = i % W;
    for (uint y = i / W; y < rows; y += 8) {
        float2 a = 0;
        float3 b = 0;
#pragma unroll
        for (uint j = 0; j < 11; j++) {
            float2 v = pixels[y][x + j];
            a += taps[j] * v;
            b += taps[j] * (v.xyx * v.xyy);
        }
        filtered[0][y][x] = a.x;
        filtered[1][y][x] = a.y;
        filtered[2][y][x] = b.x;
        filtered[3][y][x] = b.y;
        filtered[4][y][x] = b.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 s = 0;
    for (uint y = i / W; y < H; y += 8) {
        if (x0 + x >= w || y0 + y >= h) continue;
        float m[5] = {};
#pragma unroll
        for (uint j = 0; j < 11; j++)
#pragma unroll
            for (uint t = 0; t < 5; t++)
                m[t] += taps[j] * filtered[t][y + j][x];
        float a = m[0], b = m[1], cov = m[4] - a * b;
        float vx = m[2] - a * a, vy = m[3] - b * b;
        float2 p = pixels[y + 5][x + 5];
        s.x += (p.x - p.y) * (p.x - p.y);
        s.y += ((2*a*b + .0001f) * (2*cov + .0009f)) / ((a*a + b*b + .0001f) * (vx + vy + .0009f));
    }
    s = simd_sum(s);
    if (x == 0) totals[i / W] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < W) {
        s = simd_sum(i < 8 ? totals[i] : float2(0));
        if (i == 0) partial[(tile.z * ((h + H - 1) / H) + tile.y) * ((w + W - 1) / W) + tile.x] = s;
    }
}

// Native phone quality hints, pre-update prediction at the last visit.
kernel void mobileCells(device const float4 *image [[buffer(0)]],device const uchar *truth [[buffer(1)]],
                        device float *cells [[buffer(2)]],constant uint &slot [[buffer(3)]],
                        uint cell [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]) {
    constexpr uint w=1280,h=720,plane=w*h;
    threadgroup float2 sums[8];
    float2 total=0;
    for (uint j=i;j<3*30*80;j+=256) {
        uint c=j/2400, y=60*(cell/16)+2*((j/80)%30), x=(cell%16)*80+j%80;
        uint p=w*y+x,t=(3*slot+c)*plane+p;
        float2 value=float2(image[slot*plane+p][c],image[slot*plane+p+w][c]);
        float2 d=saturate(value)-float2(truth[t],truth[t+w])/255.f;
        total+=d*d;
    }
    total=simd_sum(total);
    if (i%32==0) sums[i/32]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i<32) {
        total=simd_sum(i<8?sums[i]:float2(0));
        if (i==0) cells[cell]=total.x+total.y;
    }
}
