"""Image storage accounting. This module intentionally has no CUDA imports."""
from operator import index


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


def cuda_oom(error):
    """Recognize CUDA diagnostics without mistaking CPU allocation errors for VRAM."""
    text=str(error).lower()
    return any(token in text for token in ('cuda out of memory','cuda error: out of memory',
                                            'cudaerrormemoryallocation','cuda_error_out_of_memory',
                                            'torch.outofmemoryerror: cuda'))


def worker_oom(log):
    try:
        with log.open('rb') as f:
            f.seek(0,2)
            f.seek(max(0, f.tell()-16384))
            return cuda_oom(f.read().decode('utf8','replace'))
    except OSError:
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
