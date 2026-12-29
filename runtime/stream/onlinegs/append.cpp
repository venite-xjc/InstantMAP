#include "training/storage/storage.h"
#include <torch/csrc/utils/pybind.h>
#include <ATen/core/grad_mode.h>
#include <ATen/ops/arange.h>
#include <algorithm>

// Independent adapter to the installed training storage. Never modify a live
// CUDA graph. Call only between two finalized and released native batches.
namespace instantgs {
std::pair<at::Tensor,at::Tensor> shRestViews(const at::Tensor& records);
at::Tensor shRestRecords(const at::Tensor& rest);
int64_t storageRows(STORAGE::StorageTensor slot, int64_t count);

void append(TrainingStorage& store, const GaussianParameters& seeds) {
    using namespace STORAGE;
    at::NoGradGuard guard;
    auto& a = store.tensors;
    const int64_t first=store.gaussian_count, add=seeds.xyz.size(0), last=first+add;
    TORCH_CHECK(add > 0 && seeds.xyz.device() == a[kXyz].device(), "invalid seeds");
    const int64_t probe_start=store.probe_slots_used;
    const int64_t probe_end=probe_start + (store.probes ? add : 0);
    if (std::max(last,probe_end) > store.capacity)
        store.capacity=growStorage(store,store.capacity,std::max(last,probe_end),first,probe_start);
    auto copy = [&](StorageTensor slot,const at::Tensor& t) {
        a[slot].slice(0,first,last).copy_(t);
    };
    copy(kXyz,seeds.xyz);
    copy(kDc,seeds.dc);
    copy(kScale,seeds.scaling);
    copy(kRotation,seeds.rotation);
    copy(kOpacity,seeds.opacity);

    // SH attributes and Adam moments are packed into 32-splat records.
    // Preserve live SH coefficients (including the partially used last block).
    const int64_t below=first/32*32, above=(first+31)/32*32, end=(last+31)/32*32;
    if (below!=above) {
        auto block=shRestRecords(a[kRest].slice(0,below,above));
        auto channels=shRestViews(block);
        channels.first.slice(1,first-below).zero_();
        channels.second.slice(1,first-below).zero_();
    }
    if(end>above) a[kRest].slice(0,above,end).zero_();
    // Reset only the affected optimizer blocks, at most 31 existing splats.
    for(int i=kXyzMoments; i<kStorageTensorCount; ++i) {
        auto slot=static_cast<StorageTensor>(i);
        if(a[slot].defined())
            a[slot].slice(0,storageRows(slot,below),storageRows(slot,end)).zero_();
    }
    for(auto slot:{kDensity,kFreqStats})
        if(a[slot].defined()) a[slot].slice(0,first,last).zero_();
    if (store.probes) {
        for(auto slot:{kProbeCount,kProbeLossgrad}) a[slot].slice(0,probe_start,probe_end).zero_();
        auto slots=a[kProbeSlot].slice(0,first,last);
        at::arange_out(slots,probe_start,probe_end,1);
        store.probe_slots_used=probe_end;
    }
    rebindDensityGaussians(store,last);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("append",&instantgs::append);
    m.def("packed_rest", [](const instantgs::GaussianParameters& p) {
        return instantgs::shRestRecords(p.sh_rest);
    });
    // Residual seeds already have a camera-derived metric footprint. Avoid
    // estimating it by a global KNN over the sparse arrivals.
    m.def("patch", [](instantgs::TrainingStorage& s, const at::Tensor& rows){
        at::NoGradGuard guard;
        TORCH_CHECK(rows.is_cuda() && rows.scalar_type()==at::kFloat &&
                    rows.dim()==2 && rows.size(1)==14 && rows.size(0)>=4, "invalid patch");
        auto slice=[&](int i,int j){return rows.slice(1,i,j);};
        instantgs::append(s,instantgs::GaussianParameters{slice(0,3),slice(3,4),slice(4,7),
                          slice(7,11),slice(11,14).unsqueeze(1),at::Tensor()});
    });
    // Final-only safety copy including the packed, quantized SH ordinates.
    // Never use a detached snapshot as mutable training storage.
    m.def("copy_params", [](const instantgs::GaussianParameters& p){
        at::NoGradGuard guard;
        return instantgs::GaussianParameters{p.xyz.clone(),p.opacity.clone(),p.scaling.clone(),
                                            p.rotation.clone(),p.dc.clone(),
            instantgs::shRestRecords(p.sh_rest).clone().view({-1,p.sh_rest.size(1)}).slice(0,0,p.sh_rest.size(0))};
    });
}
