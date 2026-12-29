// Keep one native renderer per viewer. Refer to the installed RenderState
// definition without rebuilding or registering any InstantGS types.
#include "interface/render.cpp"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bind", [](instantgs::RenderState& renderer,
                     instantgs::GaussianParameters parameters,
                     int sh_degree, double extent) {
        TORCH_CHECK(extent > 0 && std::isfinite(extent), "invalid extent");
        renderer.setGaussians(std::move(parameters), sh_degree);
        renderer.depth_scale = static_cast<float>(extent);
    });
}
