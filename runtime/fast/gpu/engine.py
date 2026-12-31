"""Image-only SfM. reconstruct() returns an owned model and timing metadata."""
from copy import copy
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from pathlib import Path
from time import perf_counter as clock
import json
import pipeline as p
from pipeline import np,pc,ROOT
import native_lib
import frontend, direct, fast_pose, memory_model
from tri_async import FullTracks
from geometry import verify
from online import Matcher,DeviceRows,keep_match


def config(*extra):
    return p.arguments(['--memory','--frontend','graph','--direct','--adaptive',
        '--auto-init','--coarse','224','--far','4','--ba-steps','25','--spectral','.97',
        '--tag','in_memory','scene',*extra])


_device_lock=Lock()

def reconstruct(image_dir,args=None,*,image_sink=None):
    """Single GPU, one scene at a time. No pose inputs, model files or implicit export."""
    if getattr(args,'unified10',False):
        import sfm10
        return sfm10.reconstruct(image_dir,image_sink=image_sink)
    with _device_lock:
        return _reconstruct(image_dir,args,image_sink)

def _reconstruct(image_dir,args,image_sink=None):
    args=copy(args) if args is not None else config()
    args.fused=not args.unfused
    if args.adaptive:
        limits=getattr(args,'feature_limits',(6144,3072))
        if any(k%256 or not args.coarse<=k<=8192 for k in limits):
            raise ValueError('Invalid adaptive matching budget')
        args.features=max(limits)
    times={}
    start=last=clock()
    def mark(key):
        nonlocal last
        now=clock()
        times[key]=round(now-last,6)
        last=now
    files=sorted(f for f in Path(image_dir).iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png'))
    n=len(files)
    if not 3<=n<=4096:raise ValueError("Expected 3 to 4096 images")
    stats={}
    video=getattr(args,'sequence9',False)
    fast=getattr(args,'infra9',False)
    verify_rows,track_builder,match_class,select=verify,FullTracks,Matcher,p.select_pairs
    if fast:
        import geometry9,tri9
        verify_rows,track_builder=geometry9.verify,tri9.FullTracks
    if video:
        import sequence9
        select=sequence9.ordered
        if args.sparse_video:match_class=sequence9.Matcher
    def shortlist(lib,a):
        return sequence9.shortlist(lib,n,a,p.match) if video else p.shortlist(lib,n,a)
    if args.serial:
        w,h,xy,lib,colors=frontend.extract(files,args,image_sink=image_sink)
        pairs=shortlist(lib,args)
        raw=DeviceRows(keep_match(lib,pairs,args.features,args.ratio)+
                       np.arange(len(pairs),dtype=np.uintp)*args.features*4,args.features)
    else:
        online=match_class(n,args,p.match,select)
        w,h,xy,lib,colors=frontend.extract(files,args,online,image_sink=image_sink)
        pairs,raw,stats=online.result()
    xy=[x[:args.features] for x in xy]
    mark('frontend')
    try:
        edges=verify_rows(xy,pairs,raw,w,h,args)
        if args.crosscheck and not args.serial:actual=online.readback(lib,raw)
    finally:
        if lib.release_matches():raise RuntimeError('Match buffer cleanup failed')
    if not edges:raise RuntimeError("No verified correspondences")
    mark('verify')
    with ThreadPoolExecutor(1) as pool:
        full=track_builder(pool,n,edges,args)
        focal=getattr(args,'video_focal',0.) or (fast_pose if args.fused else p.v2).focal_estimate(edges,w,h)
        cam=pc.Camera.create_from_model_name(1,'SIMPLE_RADIAL',focal,w,h)
        cam.has_prior_focal_length=True
        rec=direct.reconstruct(files,cam,xy,edges,args,times,mark,full)
    mark('mapper')
    # The following CPU work reads the final intrinsics without changing them.
    ready=getattr(image_sink,'on_cameras_ready',None)
    if ready is not None:
        ready(rec.camera(1).params.copy(),tuple(f.name for f in files))
    ids,xyz,errors=full.solve(rec,args)
    mark('triangulate')
    model=memory_model.build(rec,xy,colors,ids,xyz,errors)
    if fast and hasattr(image_sink,'bind_tracks'):
        image_sink.bind_tracks(full)
    mark('handoff')
    times['total']=round(last-start,6)
    if args.crosscheck and not args.serial:
        # Same GPU descriptor bank; this is a test, never enabled for timings.
        check=copy(args)
        exact=shortlist(lib,check)
        np.testing.assert_array_equal(pairs,exact)
        if check.features!=args.features:raise AssertionError('Different feature count')
        reference=p.match(lib,exact,check.features,check.ratio)
        np.testing.assert_array_equal(actual,reference)
        ref_edges=verify(xy,exact,reference,w,h,check)
        if len(edges)!=len(ref_edges):raise AssertionError('Edge count mismatch')
        for a,b in zip(edges,ref_edges):
            if a[:2]!=b[:2] or not np.array_equal(a[3],b[3]):raise AssertionError('Edge mismatch')
            np.testing.assert_array_equal(a[2],b[2])
        oldids,oldxyz,olderr=p.export_model.triangulate(rec,ref_edges,xy,args)
        np.testing.assert_array_equal(ids,oldids)
        np.testing.assert_allclose(xyz,oldxyz,atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(errors,olderr,atol=1e-10,rtol=1e-10)
        print('Triangulation agrees',len(xyz))
        print('Exact serial pair and match agreement',len(pairs),np.count_nonzero(actual))
    log=dict(input=n,registered=len(model.names),points=len(xyz),initial_f=focal,
             camera=model.intrinsics.tolist(),min_obs=model.min_obs,pairs=len(pairs),
             edges=len(edges),reproj=float(errors.mean()),track_len=model.length,
             times=times,overlap=stats,args=vars(args))
    if fast:
        log['inliers']=len(edges.matches)
        log['match_return_bytes']=4*len(edges.matches)+44*len(pairs)+4
        log['dense_return_bytes']=4*len(pairs)*args.features+40*len(pairs)
    return model,log


def train_gs(model,base,output):
    """Transfer camera and colored point arrays through a pipe between the two venvs."""
    import io,subprocess
    buf=io.BytesIO()
    fields=('names','width','height','intrinsics','w2c','xyz','rgb')
    np.savez(buf,**{key:getattr(model,key) for key in fields})
    cmd='source gsenv.sh && cd InstantGS && exec python -u ../fast/gpu/gs_pipe.py "$@"'
    subprocess.run(['bash','-c',cmd,'instantmap','-s',str(base),'-i','images','-m',str(output),
                    '-r','2','--compact_box_mult','0.25','--lambda_dssim','0.65','--eval',
                    '--skip_lpips','--metrics_only'],cwd=ROOT.parent.parent,input=buf.getvalue(),check=True)


def execute(scene,args):
    base=ROOT.parent.parent/'runs'/scene
    out=base/args.tag
    out.mkdir(exist_ok=False)
    model,log=reconstruct(base/'images',args)
    log['scene']=scene
    print('model_ready',scene,log['times']['total'],log['overlap'],flush=True)
    if args.validate or args.reference:
        log['validated_reproj']=model.validate()
    if args.reference:
        import evaluate
        pred=model.poses()
        ref=evaluate.reference_poses(base)
        if not ref or set(pred)!=set(ref):raise ValueError(f'Reference mismatch {scene}')
        log['reference']={k:float(v) for k,v in evaluate.compare(pred,ref).items()}
    if args.save_model:
        t=clock()
        model.save(out/'model.npz')
        log['save_seconds']=clock()-t
    print(json.dumps(log),flush=True)
    (out/'timing.json').write_text(json.dumps(log,indent=2))
    if args.gs:train_gs(model,base,out/'gs_output')
    return model,log


def close():
    with _device_lock:
        for name in ('graph','_graph7'):
            target=native_lib.path(name)
            if target.is_file():p.ct.CDLL(str(target)).release_graph()
