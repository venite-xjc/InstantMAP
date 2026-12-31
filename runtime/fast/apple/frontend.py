"""Standalone image-to-matches entry point for the offline global photo solver."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import json
import numpy as np
from PIL import Image
from .build.selection import config, select_pairs
from .matcher import Matcher, select
from .sift import Detector


def decode(path):
    with Image.open(path) as frame:
        return np.asarray(frame.convert('RGB'))


def extract(files,args,workers=4,*,capture=None,reuse=None):
    with Image.open(files[0]) as first:
        w,h=first.size
    limit=max(getattr(args,'feature_limits',(6144,3072)))
    if capture is not None and len(files)*h*w*3 <= 512<<20:
        capture.append(np.empty((len(files),h,w,3),'u1'))
    if len(files)*limit*128 > 1024**3:
        raise ValueError('Descriptor bank exceeds the 1 GiB host staging budget')
    xy=[];colors=[]
    bank=np.empty((len(files),limit,128),np.uint8)
    with Detector(w,h,limit,args.threshold) as detector, ThreadPoolExecutor(workers) as pool:
        # Decode ahead, retaining at most one small window of source frames.
        window=2*workers
        pending=[pool.submit(decode,f) for f in files[:window]]
        for i,path in enumerate(files):
            pixels=pending[i%window].result()
            if i+window<len(files):
                pending[i%window]=pool.submit(decode,files[i+window])
            if pixels.shape!=(h,w,3):
                raise ValueError(f'Mixed image dimensions at {path}')
            if capture:
                capture[0][i]=pixels
            hit=reuse.feature(pixels,limit,args.threshold) if reuse is not None else None
            pos,bank[i],rgb=hit if hit is not None else detector.extract(pixels)
            xy.append(pos);colors.append(rgb)
    return w,h,xy,bank,colors


def run(images,out,*,save_bank=False):
    files=sorted(f for f in Path(images).iterdir() if f.is_file() and f.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not 3<=len(files)<=4096:
        raise ValueError('Expected 3 to 4096 images')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    args=config()
    start=perf_counter()
    w,h,xy,bank,colors=extract(files,args)
    t1=perf_counter()
    k=bank.shape[1]
    with Matcher() as m:
        m.upload(bank)
        device=m.device
        t2=perf_counter()
        pairs,counts,graph=select(m,args,select_pairs)
        t3=perf_counter()
        raw=m.match(pairs,args.features,args.ratio)
        t4=perf_counter()
    if save_bank:
        np.save(out/'quantized.npy',bank)
    del bank
    xy_pad=np.zeros((len(files),k,2),np.float32)
    rgb_pad=np.zeros((len(files),k,3),np.uint8)
    for i,pts in enumerate(xy):
        xy_pad[i,:len(pts)]=pts
        rgb_pad[i,:len(pts)]=colors[i]
    sizes=np.asarray([len(pts) for pts in xy],dtype='i4')
    assert raw.shape==(len(pairs),args.features)
    np.savez(out/'matches.npz',names=np.array([f.name for f in files]),size=[w,h],
             xy=xy_pad,colors=rgb_pad,lengths=sizes,pairs=pairs,raw=raw,counts=counts)
    stats=dict(stage='photo global frontend before geometric verification',device=device,
               input=len(files),resolution=[w,h],max_features=k,features=int(sizes.sum()),
               min_median_max=[int(sizes.min()),float(np.median(sizes)),int(sizes.max())],
               coarse=args.coarse,coarse_pairs=len(counts),fine=args.features,fine_pairs=len(pairs),
               trials=args.trials,match_count=int(np.count_nonzero(raw)),graph=graph,
               times_s=dict(decode_and_sift=t1-start,init_and_rootsift=t2-t1,
                            shortlist=t3-t2,match=t4-t3,frontend=t4-start,
                            with_save=perf_counter()-start))
    print(json.dumps(stats,indent=2))
    (out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('images',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--save-bank',action='store_true',help='Save uint8 descriptors for parity tests')
    a=p.parse_args()
    run(a.images,a.output,save_bank=a.save_bank)
