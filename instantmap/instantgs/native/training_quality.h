#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace instantgs::training_quality {
constexpr int widthTile = 32;
constexpr int heightTile = 16;
cudaError_t measure(const void* image, const uint8_t* target, float* partial, float* result,
                    int height, int width, bool patches, cudaStream_t stream);
}  // namespace instantgs::training_quality

#ifndef __CUDACC__
#include "training/training.h"
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <tuple>

namespace instantgs::training_quality {

// Camera IDs can be shuffled. The target's resident RGB address identifies
// the exact full-resolution camera independently of its position in a batch.
inline std::vector<std::tuple<size_t, size_t, uintptr_t>> plan(const TrainingState& state) {
    std::vector<std::tuple<size_t, size_t, uintptr_t>> rows;
    for (size_t step = 0; step < state.camera_batches.size(); ++step) {
        const auto& batch = state.camera_batches[step];
        if (!batch || batch->downscaled_target) continue;
        for (size_t i = 0; i < batch->targets.size(); ++i)
            rows.emplace_back(step, i, reinterpret_cast<uintptr_t>(batch->targets[i].data_ptr()));
    }
    return rows;
}

// Called immediately after train_step on the same stream. The next step may
// overwrite the shared color buffer. Neither input is mutated or retained.
inline void record(const TrainingState& state, size_t step, size_t index,
                   const at::Tensor& output, int64_t row) {
    TORCH_CHECK(step < state.camera_batches.size() && state.camera_batches[step],
                "Unknown training step");
    const auto& batch = *state.camera_batches[step];
    TORCH_CHECK(!batch.downscaled_target && index < batch.targets.size(),
                "Expected a full-resolution training view");
    const auto& image = batch.pixels.color_px2;
    const auto& target = batch.targets[index];
    TORCH_CHECK(target.is_cuda() && target.scalar_type() == at::kByte && target.is_contiguous()
                && target.dim() == 3 && target.size(0) == 3, "Expected a CUDA CHW uint8 target");
    const int64_t h = target.size(1), w = target.size(2);
    TORCH_CHECK(h > 0 && w > 0 && h <= heightTile * 65535 && target.numel() <= INT32_MAX
                && image.device() == target.device() && image.scalar_type() == at::kHalf
                && image.is_contiguous() && image.dim() == 5 && index < size_t(image.size(0))
                && image.size(1) == 3 && image.size(2) == (h+1)/2
                && image.size(3) == w && image.size(4) == 2, "Invalid packed RGB training buffer");
    TORCH_CHECK(output.device() == target.device() && output.scalar_type() == at::kFloat
                && output.is_contiguous() && output.dim() == 2
                && (output.size(1) == 2 || (output.size(1) == 194 && h == 720 && w == 1280))
                && row >= 0 && row < output.size(0) && !output.requires_grad()
                && !output.is_alias_of(image) && !output.is_alias_of(target),
                "Expected a writable [N,2] CUDA float32 tensor, or [N,194] at 1280x720, and valid row");
    const c10::cuda::CUDAGuard guard(target.device());
    const int64_t count = 3 * ((w+widthTile-1)/widthTile) * ((h+heightTile-1)/heightTile);
    auto partial = at::empty({count, 2}, output.options());
    const auto* rgb = image.data_ptr<at::Half>() + index * image.stride(0);
    C10_CUDA_CHECK(measure(rgb, target.data_ptr<uint8_t>(), partial.data_ptr<float>(),
                           output.data_ptr<float>() + output.size(1)*row, h, w, output.size(1) == 194,
                           c10::cuda::getCurrentCUDAStream()));
}

}  // namespace instantgs::training_quality
#endif
