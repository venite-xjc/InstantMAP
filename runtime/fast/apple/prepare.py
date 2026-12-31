"""Build InstantGS targets for the registered photos, keyed by filename.

This diagnostic entry point prepares uint8 RGB targets. It never trains,
changes camera poses, or imports the upstream CUDA trainer.
"""
import argparse
import ctypes as ct
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from .matcher import ROOT, P, I, check, library
from .frontend import decode
from .build.selection import camera_focal


def targets(batches,w,h,intrinsics,capacity=8):
    """Yield independent {1,2,4: NCHW uint8} batches, retaining input order."""
    if (any(type(k) is not int for k in (w,h,capacity)) or
            not (8<=w<=32767 and 8<=h<=32767 and 1<=capacity<=32 and w*h*capacity<=1<<26)):
        raise ValueError('Invalid target dimensions or batch size')
    K=np.ascontiguousarray(intrinsics,dtype=np.float64)
    if K.shape!=(4,):
        raise ValueError('Expected SIMPLE_RADIAL intrinsics')
    f=camera_focal(w,h,K)
    lib=library()
    lib.im_image_bank.argtypes=[ct.c_char_p,I,I,I,P,ct.c_double,ct.POINTER(P)]
    lib.im_convert.argtypes=[P,P,I,P,P,P]
    lib.im_free_images.argtypes,lib.im_free_images.restype=[P],None
    bank=P()
    check(lib.im_image_bank(bytes(ROOT),w,h,capacity,K.ctypes.data,f,ct.byref(bank)))
    try:
        for rgb in batches:
            src=np.asarray(rgb)
            if (src.ndim!=4 or src.shape[1:]!=(h,w,3) or src.dtype!=np.uint8 or
                not 1<=len(src)<=capacity):
                raise ValueError('Expected a batch of RGB uint8 frames')
            src=np.ascontiguousarray(src)
            out={s:np.empty((len(src),3,round(h/s),round(w/s)),'u1') for s in (1,2,4)}
            check(lib.im_convert(bank,src.ctypes.data,len(src),*(out[s].ctypes.data for s in (1,2,4))))
            yield out
    finally:
        lib.im_free_images(bank)


def prepare(images,model_path,dest):
    import pycolmap as pc
    start=perf_counter()
    model=pc.Reconstruction(model_path)
    if len(model.cameras)!=1 or not model.num_reg_images():
        raise ValueError('Expected a registered single-camera model')
    cam=next(iter(model.cameras.values()))
    if cam.model.name!='SIMPLE_RADIAL':
        raise ValueError('Expected SIMPLE_RADIAL')
    w,h=int(cam.width),int(cam.height)
    names=sorted(model.images[i].name for i in model.reg_image_ids())
    if len(set(names))!=len(names) or any(Path(name).name!=name for name in names):
        raise ValueError('Expected unique image filenames')
    files=[images/name for name in names]
    if any(not p.is_file() for p in files):
        raise FileNotFoundError('Missing source images')
    n=len(names)
    cap=max(1,min(n,8,(8<<20)//(w*h)))
    if w*h>1<<26 or max(w,h)>32767 or min(w,h)<8:
        raise ValueError('Unsupported image size')
    dest.mkdir(parents=True,exist_ok=False)
    # Camera names retain the correspondence. Apply train/holdout permutations
    # at sampling time, without consuming any of the trainer's RNG state.
    stacks={s:np.lib.format.open_memmap(dest/f'rgb_{s}.npy','w+',np.uint8,
                (n,3,round(h/s),round(w/s))) for s in (1,2,4)}
    with ThreadPoolExecutor(4) as pool:
        batches=(np.stack(list(pool.map(decode,files[i:i+cap]))) for i in range(0,n,cap))
        i=0
        for group in targets(batches,w,h,cam.params,cap):
            count=len(group[1])
            for scale,stack in stacks.items():
                stack[i:i+count]=group[scale]
            i+=count
    if i!=n:
        raise RuntimeError('Lost frames')
    for stack in stacks.values():
        stack.flush()
    result=dict(source_camera=cam.params.tolist(),focal_px=camera_focal(w,h,cam.params),
                color='RGB',layout='NCHW',width=w,height=h,frames=n,
                levels={s:list(x.shape) for s,x in stacks.items()},
                through_write_s=round(perf_counter()-start,6))
    print(json.dumps(result))
    result['names']=names
    (dest/'targets.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images',type=Path)
    parser.add_argument('model',type=Path,help='COLMAP sparse/0 directory')
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    prepare(a.images,a.model,a.output)
