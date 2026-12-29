// Adapted for InstantMAP from the InstantGS training API (Apache-2.0).
// Reuse only growable raster workspaces between full, independent refreshes.
// The native module still owns the model, all training logic and all mappings.
#include "training/training.h"
#include "tensors.h"
#include "rasterizer/rasterizer.h"
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cstring>

namespace instantgs {
struct Workspace {
    at::Tensor geom, projected, image, covariance, binning, sample;
    void prime(const at::Tensor& ref, const std::array<int64_t, 6>& bytes) {
        TORCH_CHECK(ref.is_cuda() && !geom.defined(), "prime only an unused CUDA workspace");
        RasterBuffers b(ref.options());
        geom = b.geom;
        projected = b.projected_grads;
        image = b.img;
        covariance = b.cov_buffer;
        binning = b.binning;
        sample = b.sample;
        reserve(bytes);
    }
    void save(TrainingState& state) {
        // Native release_buffers() resets each TensorImpl in-place. Keep
        // separate TensorImpls referring to the same native VMM storages.
        auto& b = state.buffers;
        geom = b.geom.detach();
        projected = b.projected_grads.detach();
        image = b.img.detach();
        covariance = b.cov_buffer.detach();
        binning = b.binning.detach();
        sample = b.sample.detach();
    }
    static void restore(at::Tensor& dst, at::Tensor& src) {
        if (src.defined() && src.device() == dst.device() && src.numel()) {
            TORCH_CHECK(src.scalar_type() == dst.scalar_type(), "workspace dtype mismatch");
            dst.set_(src);  // TrainingSceneArgs aliases this exact TensorImpl.
        }
        src = at::Tensor{};
    }
    std::array<int64_t, 6> sizes() const {
        std::array<int64_t, 6> result{};
        int i = 0;
        for (const auto& t : {geom, projected, image, covariance, binning, sample})
            result[i++] = t.defined() ? t.nbytes() : 0;
        return result;
    }
    void reserve(const std::array<int64_t, 6>& bytes) {
        // Optional preallocation after synthetic warmup, while no owner
        // is active. Native growth remains available on larger inputs.
        int i = 0;
        for (auto* t : {&geom, &projected, &image, &covariance, &binning, &sample}) {
            const auto n = bytes[i++];
            TORCH_CHECK(t->defined() && n >= 0, "Reserve only after warmup");
            ::ReserveStateBufferCUDA(*t, n / t->element_size(), "refresh warmup");
        }
    }
    int64_t bytes() const {
        int64_t total = 0;
        for (auto t : {geom, projected, image, covariance, binning, sample})
            if (t.defined()) total += t.nbytes();
        return total;
    }
    std::shared_ptr<TrainingState> prepare(std::shared_ptr<TrainingStorage> storage,
        std::shared_ptr<ActiveShDegree> degree, at::Tensor background, std::array<float, 3> color,
        double extent, const py::object& opt, const py::object& schedule, uint64_t seed, float c1, float c2,
        std::vector<std::pair<int64_t, std::vector<size_t>>> batches, std::vector<Camera> cameras,
        StackedCameraTransforms stacked);
};

namespace {
thread_local Workspace* checkout = nullptr;
struct Scope {
    explicit Scope(Workspace* ws) {
        TORCH_CHECK(!checkout, "Nested workspace checkout");
        checkout = ws;
    }
    ~Scope() { checkout = nullptr; }
};
}

// Local lookup in the private copy of RasterBuffers::reserve below. Do not
// override any symbols in _instantgs. Unknown fields use native allocation.
static void ReserveStateBufferCUDA(at::Tensor& buffer, int64_t n, const char* field) {
    if (checkout) {
        if (!std::strcmp(field, "geometry")) Workspace::restore(buffer, checkout->geom);
        else if (!std::strcmp(field, "projected gradients")) Workspace::restore(buffer, checkout->projected);
        else if (!std::strcmp(field, "image")) Workspace::restore(buffer, checkout->image);
        else if (!std::strcmp(field, "covariance and depth")) Workspace::restore(buffer, checkout->covariance);
    }
    ::ReserveStateBufferCUDA(buffer, n, field);
}
} // namespace instantgs

// Same read-only includes as onlinegs/refresh.cpp, built with hidden visibility.
#include "training/training.cpp"
#include "interface/training.cpp"

namespace instantgs {
std::shared_ptr<TrainingState> Workspace::prepare(std::shared_ptr<TrainingStorage> storage,
        std::shared_ptr<ActiveShDegree> degree, at::Tensor background, std::array<float, 3> color,
        double extent, const py::object& opt, const py::object& schedule, uint64_t seed, float c1, float c2,
        std::vector<std::pair<int64_t, std::vector<size_t>>> batches, std::vector<Camera> cameras,
        StackedCameraTransforms stacked) {
    Scope scope(this);
    auto state = instantgs::prepare(std::move(storage),std::move(degree),std::move(background),color,
        extent,opt,schedule,seed,c1,c2,std::move(batches),std::move(cameras),std::move(stacked));
    // These two buffers otherwise grow on first draw. Reproduce native
    // invalidation of the binning counters on a new training sequence.
    restore(state->buffers.binning, binning);
    restore(state->buffers.sample, sample);
    CudaRasterizer::invalidateBinningCounterReuse();
    return state;
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using instantgs::Workspace;
    py::class_<Workspace>(m, "Workspace")
        .def(py::init<>()).def("prime", &Workspace::prime).def("prepare", &Workspace::prepare)
        .def("save", &Workspace::save).def_property_readonly("bytes", &Workspace::bytes)
        .def("reserve", &Workspace::reserve).def_property_readonly("sizes", &Workspace::sizes);
}
