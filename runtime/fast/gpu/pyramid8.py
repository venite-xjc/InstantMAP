"""Fused antialiased CUDA training pyramid for a shared NCHW RGB8 stack."""
import ctypes as ct
import math
from pathlib import Path

import torch

_lib = ct.CDLL(str(Path(__file__).with_name('_pyramid8.so')))
_downscale = _lib.pyramid8
_downscale.argtypes = [ct.c_void_p]*4 + [ct.c_int]*5 + [ct.c_void_p]
_downscale.restype = ct.c_int


def levels(stack, scales):
    """Equivalent to downscale_camera_images([(stack, i) ...], scales).

    Each level uses the original RGB stack. All operations run on the
    caller's current CUDA stream and never modify the full-resolution views.
    """
    if (not stack.is_cuda or stack.ndim != 4 or stack.shape[1] != 3
            or stack.dtype != torch.uint8 or not stack.is_contiguous()):
        raise ValueError('Expected contiguous NCHW RGB8 CUDA tensor')
    n, c, h, w = stack.shape
    if not 1 <= n*c <= 65535 or min(w,h)<1 or max(w,h)>32767:
        raise ValueError('Unsupported image stack dimensions')
    result = []
    with torch.cuda.device(stack.device):
        stream = torch.cuda.current_stream()
        stack.record_stream(stream)
        # Use the same CUDA float32 scalar division as byteImageToNormalized.
        values = torch.arange(256, device=stack.device, dtype=torch.float32)
        values.div_(torch.scalar_tensor(255., device=stack.device, dtype=torch.float32))
        for scale in scales:
            if not math.isfinite(scale) or scale < 1:
                raise ValueError('Expected downsampling factors >= 1')
            oh, ow = max(1,round(h/scale)), max(1,round(w/scale))
            if scale not in (2.,4.) or 2*h > 9*oh or 2*w > 9*ow:
                # Oversized filters on tiny inputs can exceed the tile
                # footprint. Preserve the native path for these cases.
                from instantgs import camera_upload
                rows = [(stack,i) for i in range(n)]
                result.extend(camera_upload.downscale_camera_images(rows,[scale]))
                continue
            out = stack.new_empty((n,c,oh,ow))
            table = stack.new_empty((10, ow + oh), dtype=torch.float32)
            rc = _downscale(stack.data_ptr(),out.data_ptr(),table.data_ptr(),values.data_ptr(),
                            n*c,w,h,ow,oh,stream.cuda_stream)
            if rc:
                raise RuntimeError(f'CUDA pyramid8 launch failed ({rc})')
            result.append([(out,view,i) for i,view in enumerate(out.unbind(0))])
    return result


@torch.no_grad()
def test():
    from statistics import median
    from time import perf_counter
    from instantgs import camera_upload

    def native(stack,scales):
        return camera_upload.downscale_camera_images([(stack,i) for i in range(len(stack))],scales)

    torch.manual_seed(704)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        errors = 0
        for w,h in ((128,96),(129,97),(224,219),(1237,822),(1559,1039),(1558,1038),
                    (1256,828),(1297,840),(1558,1039),(1557,1038),(1245,825),(1267,832)):
            stack = torch.randint(256,(5,3,h,w),dtype=torch.uint8,device='cuda')
            stack[0,:,::2].fill_(255)
            stack[0,:,1::2].zero_()  # exact half-value and edge rounding stress
            scales = [4.,2.]
            for scale,expected,got in zip(scales,native(stack,scales),levels(stack,scales)):
                out = got[0][0]
                ref = expected[0][0]
                assert out.shape == ref.shape and out.dtype == ref.dtype and out.is_contiguous()
                for i,(base,view,index) in enumerate(got):
                    assert base is out and index == i and view.data_ptr() == out[i].data_ptr()
                delta = (out.short()-ref).abs()
                worst = delta.max().item()
                count = delta.count_nonzero().item()
                print(f'{w}x{h} /{scale:g} max={worst} mismatches={count}/{out.numel()}')
                errors += count
    stream.synchronize()

    stack = torch.randint(256,(255,3,1039,1559),dtype=torch.uint8,device='cuda')
    for method in (native,levels):
        method(stack,[4.,2.])
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            start = perf_counter()
            method(stack,[4.,2.])
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000)
        print(f'{method.__name__} 255x1559x1039 /4,/2 median {median(times):.3f} ms')
    if errors:
        raise AssertionError(f'{errors} output bytes differed from the v6 kernel')


if __name__ == '__main__':
    test()
