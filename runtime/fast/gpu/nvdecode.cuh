#pragma once

#include <cuda_runtime_api.h>
#include <nvjpeg.h>
#include <cstddef>
#include <limits>
#include <new>
#include <vector>

// One decoder per in-flight batch on a single device. Keep host inputs and the
// device output alive and wait for the caller's stream before reuse/destruction.
struct JpegDecoder {
    JpegDecoder() = default;
    JpegDecoder(const JpegDecoder&) = delete;
    JpegDecoder& operator=(const JpegDecoder&) = delete;
    ~JpegDecoder() {
        if (header) nvjpegJpegStreamDestroy(header);
        if (state) nvjpegJpegStateDestroy(state);
        if (handle) nvjpegDestroy(handle);
    }

    // dst must have at least count*w*h*3 device bytes, tightly packed BGR.
    // Returns nvjpegStatus_t as an integer. A successful enqueue still needs
    // the usual CUDA completion check at the caller's batch boundary.
    int decode(int count, const unsigned char **data, const size_t *sizes,
               int w, int h, unsigned char *dst, cudaStream_t stream) {
        if (!data || !sizes || !dst || count <= 0 || w <= 0 || h <= 0 ||
            w > 65535 || h > 65535 || size_t(count) > outputs.max_size())
            return NVJPEG_STATUS_INVALID_PARAMETER;
        const size_t pitch = size_t(w) * 3;
        const size_t limit = (std::numeric_limits<size_t>::max)();
        if (pitch > limit / h || pitch * h > limit / count)
            return NVJPEG_STATUS_INVALID_PARAMETER;

        nvjpegStatus_t rc;
        if (!handle) {
            rc = nvjpegCreateEx(NVJPEG_BACKEND_HARDWARE, nullptr, nullptr,
                                NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION, &handle);
            if (rc != NVJPEG_STATUS_SUCCESS) return rc;
        }
        if (!header) {
            rc = nvjpegJpegStreamCreate(handle, &header);
            if (rc != NVJPEG_STATUS_SUCCESS) return rc;
        }
        try {
            outputs.resize(count);
        } catch (const std::bad_alloc&) {
            return NVJPEG_STATUS_ALLOCATOR_FAILURE;
        }

        // Validate the entire batch before allowing a write to the BGR bank.
        for (int i = 0; i < count; ++i) {
            if (!data[i] || !sizes[i]) return NVJPEG_STATUS_BAD_JPEG;
            rc = nvjpegJpegStreamParseHeader(handle, data[i], sizes[i], header);
            if (rc != NVJPEG_STATUS_SUCCESS) return rc;
            unsigned width = 0, height = 0;
            rc = nvjpegJpegStreamGetFrameDimensions(header, &width, &height);
            if (rc != NVJPEG_STATUS_SUCCESS) return rc;
            if (width != unsigned(w) || height != unsigned(h))
                return NVJPEG_STATUS_INVALID_PARAMETER;
            int unsupported = 1;  // nvJPEG uses zero for supported images.
            rc = nvjpegDecodeBatchedSupported(handle, header, &unsupported);
            if (rc != NVJPEG_STATUS_SUCCESS) return rc;
            if (unsupported) return NVJPEG_STATUS_JPEG_NOT_SUPPORTED;
            outputs[i].channel[0] = dst + size_t(i) * pitch * h;
            outputs[i].pitch[0] = pitch;
        }
        if (!state) {
            rc = nvjpegJpegStateCreate(handle, &state);
            if (rc != NVJPEG_STATUS_SUCCESS) return rc;
        }
        if (batch_size != count) {
            batch_size = 0;
            rc = nvjpegDecodeBatchedInitialize(handle, state, count, 1, NVJPEG_OUTPUT_BGRI);
            if (rc != NVJPEG_STATUS_SUCCESS) return rc;
            batch_size = count;
        }
        rc = nvjpegDecodeBatched(handle, state, data, sizes, outputs.data(), stream);
        if (rc != NVJPEG_STATUS_SUCCESS) batch_size = 0;
        return rc;
    }

private:
    nvjpegHandle_t handle = nullptr;
    nvjpegJpegState_t state = nullptr;
    nvjpegJpegStream_t header = nullptr;
    int batch_size = 0;
    std::vector<nvjpegImage_t> outputs;
};
