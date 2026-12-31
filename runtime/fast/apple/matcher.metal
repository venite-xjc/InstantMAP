// Metal port of runtime/fast/matcher.cu, gpu/extract.cu and gpu/top7.cuh.
// The input is the quantized 128-byte SIFT vector, not an L2 descriptor.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void rootsift(device const uchar4 *input [[buffer(0)]],
                     device half4 *output [[buffer(1)]],
                     uint t [[thread_position_in_grid]]) {
    const float4 v = float4(input[t]);
    float sum = simd_sum(v.x + v.y + v.z + v.w);
    output[t] = half4(precise::sqrt(v * (1.f / max(1.f, sum))));
}

struct Params {
    uint pitch;
    uint width;
    uint offset;
    float ratio2;
    uint prefix;
};

// Keep only the two candidates per 32-column block. Do not allocate B*K*K
// similarities. Matrix multiply accumulates in float, then rounds to half
// before the ratio test, as in the CUDA descriptor bank.
kernel void tile_scores(device const half *bank [[buffer(0)]],
                        device const ushort4 *pairs [[buffer(1)]],
                        device uint2 *partial [[buffer(2)]],
                        constant Params &p [[buffer(3)]],
                        uint3 block [[threadgroup_position_in_grid]],
                        uint warp [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint4 pair = uint4(pairs[block.z+p.offset]);
    // One independent SIMD group per 32x32 tile. Reusing each loaded
    // fragment four times halves the descriptor traffic of a 16x16 tile.
    uint row=32*(4*block.y+warp),col=32*block.x;
    if(row>=pair.z || col>=pair.w)return;
    if(p.prefix && p.width==6144 && row<3072 && col<3072)return;
    device const half *u=bank+(pair.x*p.pitch+row)*128;
    device const half *v=bank+(pair.y*p.pitch+col)*128;
    simdgroup_float8x8 h[4][4];
    #pragma unroll
    for(uint i=0;i<4;i++){
        #pragma unroll
        for(uint j=0;j<4;j++) h[i][j]=simdgroup_float8x8(0.f);
    }
    #pragma unroll 4
    for(uint k=0;k<128;k+=8){
        simdgroup_half8x8 a[4],b[4];
        #pragma unroll
        for(uint i=0;i<4;i++){
            simdgroup_load(a[i],u+i*8*128+k,128);
            simdgroup_load(b[i],v+i*8*128+k,128,ulong2(0),true);
        }
        #pragma unroll
        for(uint i=0;i<4;i++){
            #pragma unroll
            for(uint j=0;j<4;j++)
                simdgroup_multiply_accumulate(h[i][j],a[i],b[j],h[i][j]);
        }
    }
    // One SIMD lane reduces a complete source row. Pad the row stride so
    // simultaneous columns of the 32 rows land in different memory banks.
    threadgroup float tmp[4*32*33];
    threadgroup float *scores=tmp+warp*32*33;
    #pragma unroll
    for(uint i=0;i<4;i++){
        #pragma unroll
        for(uint j=0;j<4;j++) simdgroup_store(h[i][j],scores+i*8*33+j*8,33);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // The CUDA shuffle tree resolves ties in bit-reversed lane order.
    uint hi=0,lo=0;
    #pragma unroll
    for(uint c=0;c<32;++c){
        uint v=as_type<ushort>(half(scores[33*lane+c]));
        uint key=(v<<16) | (65535u-((reverse_bits(c)>>16) + block.x));
        lo=max(lo,min(hi,key));hi=max(hi,key);
    }
    partial[(block.z*p.width+row+lane)*(p.width/32)+block.x]=uint2(hi,lo);
}

kernel void accept_matches(device const uint2 *partial [[buffer(0)]],
                           device atomic_uint *best [[buffer(1)]],
                           constant Params &p [[buffer(2)]],
                           device const ushort4 *pairs [[buffer(3)]],
                           device uint2 *winners [[buffer(4)]],
                           uint tid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint r = tid/32, chunks = p.width/32;
    // Both endpoints use nonnegative RootSIFT. A zero row cannot pass
    // the score threshold. A zero column contributes at most a zero
    // runner-up, already represented by the initial hi/lo below.
    uint2 extent = uint2(pairs[p.offset+r/p.width].zw);
    if(r%p.width >= extent.x) return;
    bool extend=p.prefix && p.width==6144 && r%p.width<3072;
    uint hi=0,lo=0;
    // Exactly one lane owns the old two keys. Repeating them in every
    // lane would incorrectly count the old maximum as its own runner-up.
    if(extend && lane==0){
        uint2 prior=winners[(r/p.width)*3072+r%p.width];
        hi=prior.x;lo=prior.y;
    }
    for(uint k=(extend ? 96u : 0u)+lane;k<extent.y/32;k+=32){
        uint2 pair = partial[r*chunks+k];
        lo=max(lo,max(pair.y,min(hi,pair.x)));
        hi=max(hi,pair.x);
    }
    uint x=simd_max(hi);
    uint y=simd_max(hi==x ? lo : hi);
    if (lane) return;
    if(p.prefix && p.width==3072) winners[r]=uint2(x,y);
    float first=float(as_type<half>(ushort(x>>16)));
    float second=float(as_type<half>(ushort(y>>16)));
    if (first>.70f && (1.f-first)<p.ratio2*(1.f-second)) {
        uint col=((~x&2047u)<<5)|(reverse_bits(~x&0xf800u)>>16);
        if(col>=p.width)return;
        uint key=(x&0xffff0000u)|(r%p.width);
        // Resolve multiple accepted sources for one target by score, then source id.
        atomic_fetch_max_explicit(best+(r/p.width)*p.width+col,key,memory_order_relaxed);
    }
}

kernel void count_matches(device const uint *raw [[buffer(0)]],
                          device uint *counts [[buffer(1)]],
                          constant Params &p [[buffer(2)]],
                          uint tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint r=tid/32,hits=0;
    for(uint k=lane;k<p.width;k+=32) hits+=raw[r*p.width+k]!=0;
    uint total=simd_sum(hits);
    if(!lane) counts[r]=total;
}
