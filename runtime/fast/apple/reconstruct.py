"""Run the offline global image solver in its own process on Apple Silicon."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import sys
import cv2
import numpy as np
import pycolmap as pc
from instantmap.sfm import write_colmap
from .matcher import ROOT, Matcher, select
from .frontend import extract
from .build.selection import global_config,select_pairs
from .geometry import calibrate, calibration_pilot, verify


def native():
    # The original global solver uses flat imports. Only the Apple backend
    # loads this build directory, and only once per worker.
    private=ROOT/'build/solve'
    if not (private/'solver.py').is_file():
        raise RuntimeError('Build the CPU geometry modules with make sfm first')
    if sys.path[0]!=str(private):
        sys.path.insert(0,str(private))
    import solver
    if Path(solver.__file__).resolve().parent!=private:
        raise RuntimeError('Conflicting SfM module. Use a clean InstantMAP worker.')
    return solver


def reconstruct(images,output=None,*,audit=False,temporal=False,training=False,reuse=None):
    if audit and output is None:
        raise ValueError('An audit requires an output directory')
    solver=native()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    args=global_config()
    if temporal:
        from .build.solve import sequence
        sequence.configure_sfm(args,span=9,cap=4608,cyclic=False,focal=0.,fast=True)
    # The original fast_position.cc implements the same eight IRLS iterations
    # and dense Schur complement on CPU. GPU-only gp9 requires CUDA FP64.
    args.gp9=False
    stats={'backend':'apple','solver':'sequence9' if temporal else 'global',
           'precision':'Metal FP16/32 + CPU FP64'}
    timing=stats['times_s']={}
    start=last=perf_counter()
    def mark(key):
        nonlocal last
        t=perf_counter()
        timing[key]=round(t-last,6)
        print(key,timing[key],flush=True)
        last=t
    files=sorted(f for f in images.iterdir() if f.is_file() and f.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not 3<=len(files)<=4096:
        raise ValueError('Expected 3 to 4096 photos of the same size')
    if output is not None:
        output.mkdir(parents=True,exist_ok=False)
    n=len(files)
    capture=[] if training else None
    w,h,xy,bank,colors=extract(files,args,capture=capture,reuse=reuse)
    mark('decode_sift')
    sizes=np.array([len(row) for row in xy],dtype='i4')
    # A featureless view has zero-padded descriptors and no verified edges.
    # Keep its index for the original solver's connected-component retry.
    xy_pad=np.zeros((n,bank.shape[1],2),'f')
    for i,pts in enumerate(xy):
        xy_pad[i,:len(pts)]=pts
    with Matcher() as m:
        stats['device']=m.device
        m.upload(bank)
        if reuse is not None:
            m=reuse.bind(m,bank)
            stats['reused']=reuse.stats
        mark('rootsift')
        if temporal:
            # sequence9 with cyclic=False has only mandatory local pairs.
            pairs,fixed=sequence._candidates(n,args.adjacent,args.cyclic)
            if not fixed.all():
                raise ValueError('Unexpected loop candidate in open sequence')
            counts=()
        else:
            pilot=calibration_pilot(m,xy_pad,w,h,args,stats)
            pairs,counts,stats['compression']=select(m,args,select_pairs,pilot=pilot)
        mark('coarse_selection')
        stats['initial_width']=args.features
        raw=m.match(pairs,args.features,args.ratio)
        mark('fine_match')
        if temporal:
            edges=verify(xy_pad,pairs,raw,w,h,args.trials)
            if not len(edges):
                raise RuntimeError('No verified correspondences')
            focal=solver.fast_pose.focal_estimate(edges,w,h)
        else:
            edges,focal,stats['calibration'],raw=calibrate(m,xy_pad,pairs,raw,w,h,args)
        mark('verify_calibrate')
    if not audit:
        del bank
    xy=[x[:args.features] for x in xy]
    colors=[x[:args.features] for x in colors]
    camera=pc.Camera.create_from_model_name(1,'SIMPLE_RADIAL',focal,w,h)
    camera.has_prior_focal_length=True
    with ThreadPoolExecutor(1) as pool:
        full=solver.tri9.FullTracks(pool,n,edges,args)
        if temporal:
            rec=solver.direct.reconstruct(files,camera,xy,edges,args,timing,mark,full)
        else:
            rec=solver.solve(files,xy,edges,camera,args,full,mark,stats)
    ids,points,errors=full.solve(rec,args)
    mark('triangulate')
    model=solver.memory_model.build(rec,xy,colors,ids,points,errors)
    mark('handoff')
    sfm_time=last-start
    model.validate()
    mark('check_reprojection')
    if output is not None:
        write_colmap(model,output/'sparse/0')
        mark('export')
    stats.update(input=n,registered=len(model.names),width=w,height=h,camera=model.intrinsics.tolist(),
                 features=int(sizes.sum()),coarse_pairs=len(counts),fine_pairs=len(pairs),
                 coarse_width=args.coarse,fine_width=args.features,verified_pairs=len(edges),
                 match_count=int(np.count_nonzero(raw)),inliers=len(edges.matches),
                 initial_f=focal,points=len(points),observations=int(model.counts.sum()),
                 minimum_observations=model.min_obs,mean_track=model.length,
                 reproj_px=float(errors.mean()),sfm_s=round(sfm_time,6),through_export_s=round(last-start,6))
    print('Registered',stats['registered'],'Points',len(points),'Mean reprojection',stats['reproj_px'])
    if output is None:
        stats.update(times=dict(timing,total=sfm_time),reproj=stats['reproj_px'])
        if training:
            if tuple(p.name for p in files)!=tuple(model.names):
                raise ValueError('SfM changed image order')
            packed=full._pack(model.ids,model.xyz)
            if not np.array_equal(np.diff(packed[1]),model.track_lengths):
                raise ValueError('Track lengths changed at the handoff')
            return model,stats,packed,capture
        return model,stats
    if audit:
        np.savez(output/'matches.npz',names=np.array([f.name for f in files]),size=[w,h],xy=xy_pad,
                 lengths=sizes,pairs=pairs,raw=raw,counts=counts)
        np.save(output/'quantized.npy',bank)
        np.savez(output/'geometry.npz',pairs=edges.pairs,matches=edges.matches,
                 offsets=edges.offsets,matrices=edges.matrices)
    def normalize(value):
        if isinstance(value,np.generic):
            return value.item()
        raise TypeError(type(value))
    (output/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False,default=normalize)+'\n')
    return model,stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--audit',action='store_true',help='also save intermediate feature buffers')
    args=parser.parse_args()
    reconstruct(args.images,args.output,audit=args.audit)


if __name__=='__main__':
    main()
