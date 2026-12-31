"""Overlap full-resolution image reads with SIFT without reordering image IDs."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
from queue import SimpleQueue
from time import perf_counter
import cv2
import numpy as np
from instantmap.sfm._cuda import frontend_error
import native_lib

ROOT=Path(__file__).resolve().parent
P,I,F=ct.c_void_p,ct.c_int,ct.c_float

def _load(i,path):
    image=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:raise OSError(f"Cannot decode {path}")
    return i,image

def extract(files,args,online=None,image_sink=None,*,library=None):
    """Extract SIFT and optionally keep the exact decoded input in GPU memory.

    image_sink(n,h,w) must supply and retain a ready, contiguous CUDA uint8
    [n,h,w,3] tensor on the current device. On successful return all BGR rows
    are ready in files order. The usual five-element return is unchanged.
    """
    start=perf_counter()
    lib=library if library is not None else native_lib.library('_graph7' if getattr(args,'vector_top2',False) else 'graph')
    lib.graph_start.argtypes=[I,I,I,F]
    lib.graph_submit.argtypes=[I,P]
    lib.graph_finish.argtypes=[P,P,P]
    n,k=len(files),args.features
    xy=np.empty((n,k,2),np.float32)
    colors=np.empty((n,k,3),np.uint8)
    counts=np.empty(n,np.int32)
    w=h=0
    # Bound the number of resident decoded frames and let slow NAS reads
    # finish out of order. The CUDA writer uses the original image index.
    done=SimpleQueue()
    window=min(n,2*args.threads)
    try:
        with ThreadPoolExecutor(args.threads) as pool:
            def schedule(i):
                pool.submit(_load,i,files[i]).add_done_callback(done.put)
            for i in range(window):schedule(i)
            rc=lib.begin_images(n,k)
            if rc:raise frontend_error(rc,'Descriptor allocation failed')
            for j in range(n):
                i,im=done.get().result()
                if j+window<n:schedule(j+window)
                if not w:
                    h,w=im.shape[:2]
                    if image_sink is None:
                        rc=lib.graph_start(w,h,k,args.threshold)
                    else:
                        import torch
                        # Keep this strong reference until graph_close has
                        # synchronized both private streams, including errors.
                        sink=image_sink(n,h,w)
                        if (not isinstance(sink,torch.Tensor) or not sink.is_cuda
                            or sink.dtype!=torch.uint8 or sink.shape!=(n,h,w,3)
                            or not sink.is_contiguous() or sink.device.index!=torch.cuda.current_device()):
                            raise ValueError('Expected contiguous CUDA BGR uint8 [N,H,W,3] on current device')
                        lib.graph_start_shared.argtypes=[I,I,I,F,P,I]
                        rc=lib.graph_start_shared(w,h,k,args.threshold,sink.data_ptr(),n)
                    if rc:raise frontend_error(rc,f'Graph initialization failed ({rc})')
                if im.shape!=(h,w,3):raise ValueError(f'Mixed dimensions at {files[i]}')
                rc=lib.graph_submit(i,im.ctypes.data)
                if rc:raise frontend_error(rc,f'Upload failed on image {i} ({rc})')
                if online is not None:online.push(lib,i)
                del im
        submitted=perf_counter()
        if online is not None:
            if lib.graph_drain():raise RuntimeError('SIFT stream failed')
            online.drained=perf_counter()
        rc=lib.graph_finish(xy.ctypes.data,colors.ctypes.data,counts.ctypes.data)
        if rc:raise RuntimeError(f'Could not read SIFT results ({rc})')
    finally:
        try:
            if online is not None:online.join()
        finally:
            if lib.graph_close():raise RuntimeError("CUDA stream cleanup failed")
    if np.any(counts<0) or np.any(counts>k) or not np.isfinite(xy).all():
        raise RuntimeError('Invalid CUDA feature result')
    coords=xy.astype(np.float64)
    print('frontend graph submit',round(submitted-start,5),'finish',round(perf_counter()-submitted,5))
    print('features',np.percentile(counts,[0,50,100]))
    return w,h,[a[:c] for a,c in zip(coords,counts)],lib,[a[:c] for a,c in zip(colors,counts)]
