#pragma once
#include "zipdepth.cuh"
#include <ATen/core/Tensor.h>
#include <cmath>

namespace pgsr {
void zip_align(void*,int,int,int,const int*,int,const float*,int,const float*,float,float,float,void*,void*,cudaStream_t);
void zip_input(const uint8_t*,void*,int,int,int,int,int,cudaStream_t);
// The tensor is owned here until the training state is released. The
// caller clears it on both success and exception, including worker reuse.
struct ZipSource {
    at::Tensor maps;
    float weight=0;
    int draws=0;
    float patch=0;
    float local=0,plane=0,coarse=0;
    ZipBatch select(const CameraImageIndices& uids,int B,int device) {
        ZipBatch b{};
        if(!maps.defined())return b;
        TORCH_CHECK(maps.get_device()==device, "ZipDepth targets are on another device");
        b.width=int(maps.size(2)); b.height=int(maps.size(1)); b.weight=weight; b.patch=patch;
        b.local=local; b.plane=plane; b.coarse=coarse;
        for(int j=0;j<B;++j){
            auto i=uids.index[j];
            TORCH_CHECK(i>=0 && i<maps.size(0), "Missing ZipDepth camera");
            b.maps[j]=static_cast<const unsigned short*>(maps.data_ptr())+int64_t(i)*b.width*b.height;
        }
        ++draws;
        return b;
    }
};
inline thread_local ZipSource zip_source;
}
