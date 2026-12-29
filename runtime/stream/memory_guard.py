"""Image storage accounting. This module intentionally has no CUDA imports."""
from operator import index
import re


def image_bytes(width, height, rows):
    w, h, n = map(index, (width, height, rows))
    if min(w,h) <= 0 or n < 0:
        raise ValueError('Invalid image dimensions or count')
    return w*h*3*n


def offline_minimum(rows, width=1280, height=720):
    # infra8.PreparedImages builds a full-size RGB8 stack before joint6 drops
    # the original BGR8 stack. Neither pyramids nor optimizer state are counted.
    return 2*image_bytes(width, height, rows)


def memory_shortfall(rows, free):
    required = offline_minimum(rows)
    if free is not None and free < required:
        return (f'可用显存 {free/2**30:.2f} GiB，{rows} 张照片的离线图像缓存至少需要 '
                f'{required/2**30:.2f} GiB。已保留原图，请释放显存后再重建。')
    return ''


def gpu_memory():
    import torch
    try:
        free, total = torch.cuda.mem_get_info()
        return dict(gpu_free_bytes=int(free), gpu_total_bytes=int(total))
    except RuntimeError:
        # Unavailable telemetry cannot justify refusing a reconstruction.
        return {}


# Older matcher libraries returned __LINE__ (e.g. device_match status 62).
# Match their allocator diagnostic, never the line number or a bare CPU OOM.
_CUDA_OOM = re.compile(
    r'cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|CUBLAS_STATUS_ALLOC_FAILED'
    r'|torch\.OutOfMemoryError: CUDA'
    r'|(?:CUDA(?: runtime)?(?: error(?: *(?:2|\(2\)))?)?|GPU verification)[: \t]+out of memory'
    r'|\b(?:cudaMalloc(?:Async|Pitch|Managed)?|(?:sim|ptr|links|best|scores|desc|input|pairs)\.alloc)'
    r'\([^\r\n]{0,512}\)(?: failed)?:[ \t]*out of memory',
    re.IGNORECASE,
)


def cuda_oom(error):
    """Recognize CUDA diagnostics, including a matcher exception masked by cleanup."""
    seen = set()
    while error is not None and id(error) not in seen:
        if _CUDA_OOM.search(str(error)):
            return True
        if not isinstance(error, BaseException):
            break
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


def worker_oom(log):
    """Scan one failed attempt, even when its traceback displaced the original error."""
    try:
        with log.open('rb') as f:
            overlap = b''
            while block := f.read(64 << 10):
                data = overlap + block
                if cuda_oom(data.decode('utf8','replace')):
                    return True
                overlap = data[-1024:]
    except OSError:
        pass
    return False


def block_runs(keys, slots, size):
    """Split growing CPU rows and compact GPU slots into aligned contiguous runs."""
    if size <= 0:
        raise ValueError('Invalid target block size')
    start = 0
    while start < len(keys):
        first = index(keys[start])
        slot = slots[first]
        block, offset = divmod(slot,size)
        stop = start+1
        while stop < min(start+size-offset,len(keys)):
            distance = stop-start
            if keys[stop] != first+distance or slots[keys[stop]] != slot+distance:
                break
            stop += 1
        yield keys[start:stop], first, block, offset
        start = stop
