// Adapted for InstantMAP from the InstantGS training API (Apache-2.0).
// Reuse native raster buffers while changing the next chunk's camera list.
// Include the installed implementation (read-only) for the two private
// planning types. Build with hidden visibility, do not install or modify it.
#include "training/training.cpp"
#include "interface/training.cpp"

namespace instantgs {
void refresh(TrainingState& s, const py::object& schedule, uint64_t seed,
    std::vector<std::pair<int64_t, std::vector<size_t>>> batches,
    std::vector<Camera> cameras, StackedCameraTransforms stacked) {
    const c10::cuda::CUDAGuard guard(s.scene_args.background.device());
    auto plan=readSchedule(schedule);
    auto& settings=plan.settings;
    auto& density=plan.density_plan;
    const auto draws=trainingDrawPlan(std::move(batches),std::move(cameras),std::move(stacked),settings);
    const auto device=c10::cuda::current_device();
    CudaRasterizer::prepareTrainingRoutes(device,draws.variants);
    TORCH_CHECK(statisticsWindowsFit(draws,density),"invalid training window");
    // The previous graph must have been finalized before camera or Gaussian
    // publication. Drop all camera references, including frequency maps.
    s.freq_draws.clear();
    s.camera_batches.clear();
    s.tile_orders.clear();
    s.buffers.views.clear();
    auto gaussians=trainingGaussians(s.storage);
    s.adam.invalidateGaussians();
    SetPairOverflowReplayEnabledCUDA(s.execution,true);
    auto layout=cameraTileLayout(draws.selected_cameras);
    s.tile_orders.assign(layout.tiles.size(),TileOrderState{});
    s.optimizer.registerSh(s.sh_adam,gaussians.live,s.adam);
    s.buffers.reserve(draws.camera_draws,gaussians.live,draws.freq_draw_count!=0);
    auto groups=groupStructureCameras(draws.camera_draws,draws.selected_cameras,settings);
    auto cache=computeStructureTensors(groups);
    s.prepareCameraBatches(layout,draws,cache,density,seed);
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("refresh",&instantgs::refresh);
}
