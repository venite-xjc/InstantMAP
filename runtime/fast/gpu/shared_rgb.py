"""Produce the InstantGS RGB stack directly from the shared CUDA capture."""
import ctypes as ct
import math
from pathlib import Path

import torch


_lib = ct.CDLL(str(Path(__file__).with_name('_shared_rgb.so')))
_run = _lib.shared_rgb
_run.argtypes = [ct.c_void_p]*3 + [ct.c_int]*5 + [ct.c_double]*5 + [ct.c_void_p]
_run.restype = ct.c_int


def camera_focal(w, h, intrinsics):
    """Full-resolution focal length for centered cameras, as in gs_pipe.py."""
    f,cx,cy,k = map(float, intrinsics)
    if not all(map(math.isfinite, (f,cx,cy,k))) or f <= 0:
        raise ValueError('Invalid SIMPLE_RADIAL intrinsics')
    mx,my = min(cx,w-cx)-.5,min(cy,h-cy)-.5
    if min(mx,my) <= 0:
        raise ValueError('Principal point outside frame')
    x,y = (w-1)/2,(h-1)/2
    r2 = (x*x+y*y)/(f*f)
    focal = f*max(1.,x/mx,y/my)*(1.+max(0.,k)*r2)
    if k < 0 and 1.+3*k*(x*x+y*y)/(focal**2) <= 0:
        raise ValueError('Non-monotonic radial mapping')
    return focal


def output_size(w, h, resolution):
    """InstantGS image_shape, limited to the downsampling path."""
    if resolution in (1,2,4,8):
        return max(1,round(w/resolution)),max(1,round(h/resolution))
    if resolution != -1 and not 0 < resolution <= w:
        raise ValueError('Expected a downsampling resolution')
    scale = max(1,w/1600) if resolution == -1 else w/resolution
    return int(w/scale),max(1,int(h/scale))


def rectify(bgr, intrinsics, resolution=2, *, order=None):
    """Enqueue remap, area resize and RGB packing on the current Torch stream.

    Input is a contiguous CUDA uint8 [N,H,W,3] stack and CPU [f,cx,cy,k].
    Returns a contiguous uint8 [N,3,oh,ow] stack and full-size focal length.
    The caller orders the current stream after the final capture write.
    """
    if (not bgr.is_cuda or bgr.ndim != 4 or bgr.shape[-1] != 3
            or not bgr.is_contiguous() or bgr.dtype != torch.uint8):
        raise ValueError('Expected a contiguous NHWC BGR8 CUDA stack')
    n,h,w,_ = bgr.shape
    if not 1 <= n <= 65535 or min(h,w) < 2 or max(h,w)>32767 or h*w*3>2**31-1:
        raise ValueError('Unsupported image stack dimensions')
    intrinsics = tuple(map(float,intrinsics))
    focal = camera_focal(w,h,intrinsics)
    ow,oh = output_size(w,h,resolution)
    with torch.cuda.device(bgr.device):
        stream = torch.cuda.current_stream()
        mapping = torch.empty((h,w,2),device=bgr.device,dtype=torch.int32)
        out = torch.empty((n,3,oh,ow),device=bgr.device,dtype=torch.uint8)
        bgr.record_stream(stream)
        args = (bgr.data_ptr(),mapping.data_ptr(),out.data_ptr(),n,w,h,ow,oh,
                *intrinsics,focal,stream.cuda_stream)
        if order is None:
            rc = _run(*args)
        else:
            if sorted(order) != list(range(n)):
                raise ValueError('Expected a permutation of the input frames')
            idx = torch.tensor(order,dtype=torch.int32,pin_memory=True).to(bgr.device,non_blocking=True)
            ordered = _lib.shared_rgb_ordered
            ordered.argtypes = _run.argtypes + [ct.c_void_p]
            ordered.restype = ct.c_int
            rc = ordered(*args,idx.data_ptr())
    if rc:
        raise RuntimeError(f'Shared RGB CUDA launch failed ({rc})')
    return out,focal
