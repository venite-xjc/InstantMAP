"""Accelerated single-camera SfM. Only unposed RGB input enters this process."""
from time import perf_counter as clock
boot=clock()
from pathlib import Path
import sys, argparse, ctypes as ct, json
from instantmap.sfm._cuda import frontend_error
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import native_lib
# Start the primary accelerator context and solver concurrently with the Python
# imports for single-scene jobs. Join before the first backend call on this thread.
if __name__=='__main__' and '--overlap-init' in sys.argv:
    early_lib=native_lib.library('ba')
    early_pool=ThreadPoolExecutor(1)
    early_solver=early_pool.submit(early_lib.warm_ba)
import sfm as v2
from sfm import cv2,np,pc,export_model
import bundle
ptr,I,F=ct.c_void_p,ct.c_int,ct.c_float

def extract(files,args):
    if getattr(args,'frontend','legacy')!='legacy' and not args.upsample:
        import frontend
        return frontend.extract(files,args)
    lib=native_lib.library("extract")
    fn=lib.extract
    fn.argtypes=[ptr,I,I,I,I,F,I,ptr]
    def decode(path):
        im=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None:raise OSError(path)
        return im
    k=args.features
    coords=np.empty((len(files),k,2),np.float32)
    xy,colors=[],[]
    with ThreadPoolExecutor(args.threads) as pool:
        images=pool.map(decode,files)
        rc=lib.begin_images(len(files),k)
        if rc:raise frontend_error(rc,"GPU descriptor allocation failed")
        for i,im in enumerate(images):
            h,w=im.shape[:2]
            if not i: dims=w,h
            if dims!=(w,h):raise ValueError("Mixed image dimensions")
            n=fn(im.ctypes.data,w,h,k,args.upsample,args.threshold,i,coords[i].ctypes.data)
            if n<0:raise frontend_error(n,f"SIFT error {n}")
            pts=coords[i,:n].astype(np.float64)
            if not np.isfinite(pts).all():raise ValueError(files[i])
            xy.append(pts)
            x,y=np.clip(pts.astype(np.int32),0,[w-1,h-1]).T
            colors.append(im[y,x,::-1].copy())
    print("features",np.percentile([len(p) for p in xy],[0,50,100]))
    return w,h,xy,lib,colors

def match(lib,pairs,n,ratio,coarse=False):
    pairs=np.ascontiguousarray(pairs,np.int32)
    result=np.empty((len(pairs),) if coarse else (len(pairs),n),np.int32)
    fn=lib.device_match
    fn.argtypes=[ptr,I,I,F,I,ptr]
    rc=fn(pairs.ctypes.data,len(pairs),n,ratio,coarse,result.ctypes.data)
    if rc:raise frontend_error(rc,f"Matching failed {rc}")
    return result

def shortlist(data,n,args):
    pairs=np.column_stack(np.triu_indices(n,1))
    counts=match(data,pairs,args.coarse,.84,True)
    return pairs[select_pairs(pairs,counts,n,args)]

def select_pairs(pairs,counts,n,args):
    score=np.full((n,n),-1,np.int32)
    i,j=pairs.T
    score[i,j]=score[j,i]=counts
    top=np.argsort(-score,axis=1)
    seen=np.zeros_like(score,dtype=bool)
    ranks=np.arange(n)
    median=np.median(score[ranks,top[:,min(4,n-2)]])
    print('overlap',median)
    if args.adaptive:
        low,high=getattr(args,'feature_limits',(6144,3072))
        if median/args.coarse<.16:
            args.features=low
            args.tracks=210
            args.edge_cap=360
            args.longest=90
            args.trials=768
            if args.auto_init:args.minimal=False
            args.neighbors=12
        else:
            args.features=high
            args.trials=256
            args.tracks=120
            args.edge_cap=192
            args.longest=65
            args.neighbors=10
            if args.auto_init:args.minimal=bool(median>=getattr(args,'five_point_overlap',0.)*args.coarse)
            # Dense overlap supplies redundant edges. Preserve the larger
            # weak-overlap graph and the extra checks for repetitive views.
            if getattr(args,'compact_graph',False) and not args.minimal and n>=220:
                args.neighbors=8
                args.adjacent=3
                args.far=2
                args.tracks=100
                args.trials=192
            if args.stable:
                args.tracks=180
                args.edge_cap=256
                args.neighbors=13
                args.far=max(args.far,6)
    seen[ranks[:,None],top[:,:args.neighbors]]=True
    if args.far:
        score[np.abs(ranks[:,None]-ranks)<n//6]=-1
        seen[ranks[:,None],np.argsort(-score,axis=1)[:,:args.far]]=True
    return seen[i,j] | seen[j,i] | (j-i<=args.adjacent)

def run(scene,args):
    args=argparse.Namespace(**vars(args))
    if args.adaptive:args.features=6144
    base=ROOT.parent.parent/'runs'/scene
    out=base/args.tag
    times={}
    start=last=clock()
    def mark(name):
        nonlocal last
        t=clock();times[name]=round(t-last,6);last=t
        print(name,times[name],flush=True)
    out.mkdir(exist_ok=False)
    model=out/'sparse'/'0'
    model.mkdir(parents=True)
    files=sorted(p for p in (base/'images').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not 3<=len(files)<=4096:raise ValueError("Expected 3 to 4096 images")
    w,h,xy,data,colors=extract(files,args)
    mark('extract')
    pairs=shortlist(data,len(files),args)
    xy=[x[:args.features] for x in xy]
    mark('shortlist')
    raw=match(data,pairs,args.features,args.ratio)
    mark('match')
    if args.cpu_verify:
        with ThreadPoolExecutor(args.threads) as pool:
            edges=list(filter(None,pool.map(lambda p,r:v2.verify(xy,p,r),pairs,raw)))
    else:
        from geometry import verify
        edges=verify(xy,pairs,raw,w,h,args)
    mark('verify')
    if not edges:raise RuntimeError("No verified matches")
    print("pairs/edges/matches",len(pairs),len(edges),sum(len(e[3]) for e in edges))
    focal=v2.focal_estimate(edges,w,h)
    print("focal",focal)
    cam=pc.Camera.create_from_model_name(1,"SIMPLE_RADIAL",focal,w,h)
    cam.has_prior_focal_length=True
    if args.direct:
        import direct
        rec=direct.reconstruct(files,cam,xy,edges,args,times,mark)
    else:
        db=v2.database(files,xy,edges,cam,args)
        mark('calibrate_db')
        rec=v2.reconstruct(db,xy,args,times) if args.cpu_ba else bundle.mapping(v2,db,xy,args,times)
        db.close()
    mark('mapper')
    ids,xyz,errors=export_model.triangulate(rec,edges,xy,args)
    if not (ids>=0).any(axis=1).all():
        raise RuntimeError("At least one camera has no surviving 3D observations")
    mark("triangulate")
    length,minobs=export_model.write(model,rec,xy,colors,ids,xyz,errors)
    mark("export")
    times['total']=round(last-start,6)
    log=dict(scene=scene,input=len(files),registered=rec.num_reg_images(),points=len(xyz),
             initial_f=focal,camera=rec.camera(1).params.tolist(),min_obs=minobs,
             pairs=len(pairs),edges=len(edges),reproj=float(errors.mean()),track_len=length,
             times=times,args=vars(args))
    print(json.dumps(log),flush=True)
    (out/'timing.json').write_text(json.dumps(log,indent=2))

def valid_name(v):
    return v not in ('','.','..') and Path(v).name==v and '\x00' not in v

def arguments(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('scenes',nargs='*')
    p.add_argument('--tag')
    p.add_argument('--memory',action='store_true')
    p.add_argument('--serial',action='store_true')
    p.add_argument('--reference',action='store_true')
    p.add_argument('--validate',action='store_true')
    p.add_argument('--crosscheck',action='store_true')
    p.add_argument('--save-model',action='store_true')
    p.add_argument('--gs',action='store_true')
    p.add_argument('--unfused',action='store_true')
    p.add_argument('--parallel-position',action='store_true',default=None)
    p.add_argument('--serial-position',dest='parallel_position',action='store_false')
    p.add_argument('--chunk',type=int,default=24)
    p.add_argument('--early',type=int,default=5)
    p.add_argument('--frontend',choices=['legacy','graph'],default='legacy')
    p.add_argument('--stream',action='store_true',help='Read one tag and scene per line from stdin.')
    p.add_argument('--stable',action='store_true',help='Use pair-local seeds and increase support for high overlap graphs.')
    p.add_argument('--weighted',action='store_true',help='Weight relative rotations by estimated inlier support.')
    for name,default in dict(threads=32,features=4096,coarse=256,neighbors=12,adjacent=4,polish=0,
                             edge_cap=200,tracks=100,ba_rounds=2,ba_steps=14,longest=60,far=3,
                             min_track=3,threshold=1.6,ratio=.82,max_error=3.,trials=384,spectral=1.01).items():
        p.add_argument('--'+name.replace('_','-'),default=default,type=type(default))
    for name in ('upsample','cpu-verify','cpu-ba','stock-gp','warm','direct','seed-pose','adaptive','minimal','auto-init','overlap-init'):
        p.add_argument('--'+name,action='store_true')
    args=p.parse_args(argv)
    if args.parallel_position is None:args.parallel_position=args.memory
    if args.chunk<2 or args.early<0:p.error("Invalid matching group")
    if args.memory and (not args.direct or args.frontend!='graph' or args.upsample):
        p.error('The memory pipeline requires --direct --frontend graph without upsampling')
    if not 32<=args.coarse<=min(args.features,6144 if args.adaptive else 8192) or args.features%256 or args.coarse%32 or args.min_track not in (2,3):
        p.error("Invalid feature or track limits")
    if args.threads<=0 or not 0<args.ratio<1 or min(args.trials,args.tracks,args.ba_steps,args.ba_rounds,args.max_error)<=0 or args.edge_cap<16:
        p.error("Invalid estimation settings")
    if args.direct and (args.cpu_ba or args.stock_gp):
        p.error("The direct pipeline requires CUDA BA and the custom position solver")
    if args.polish<0 or (args.polish and not args.direct):
        p.error("Use nonnegative polish steps with the direct pipeline")
    if args.stream:
        if args.tag or args.scenes:p.error("Send tag and scene via stdin in stream mode")
    elif not args.tag or not args.scenes or not all(map(valid_name,[args.tag,*args.scenes])):
        p.error("Use plain directory names")
    return args

def process_requests(args):
    print('stream_ready',flush=True)
    for line in sys.stdin:
        start=clock()
        fields=line.split()
        if not fields:continue
        if len(fields)!=2 or not all(map(valid_name,fields)):
            print('invalid_request expected TAG SCENE',flush=True)
            continue
        tag,scene=fields
        base=ROOT.parent.parent/'runs'/scene
        if not (base/'images').is_dir() or (base/tag).exists():
            print('invalid_request missing images or existing output',flush=True)
            continue
        job=argparse.Namespace(**vars(args))
        job.tag=tag
        job.scenes=[scene]
        dispatch(scene,job)
        print('complete',tag,scene,round(clock()-start,6),flush=True)

def dispatch(scene,args):
    if args.memory:
        from engine import execute
        return execute(scene,args)
    return run(scene,args)

if __name__=='__main__':
    sys.modules.setdefault('pipeline',sys.modules[__name__])
    args=arguments()
    print('startup',clock()-boot)
    if args.overlap_init:
        if early_solver.result():raise RuntimeError("cuSolver failed")
        early_pool.shutdown()
        print("ready",clock()-boot)
    if args.warm:
        z=np.zeros((2,256,128),np.uint8)
        v2.match(z,[(0,1)],256,.82)
        if bundle.lib.warm_ba():raise RuntimeError("cuSolver failed")
        print("ready",clock()-boot)
    try:
        if args.stream:
            process_requests(args)
        else:
            for scene in args.scenes:
                print('scene',scene,flush=True)
                dispatch(scene,args)
    finally:
        if args.frontend=='legacy' or args.upsample:
            native_lib.library('extract').release_extractor()
        else:
            native_lib.library('graph').release_graph()
    print('process_seconds',clock()-boot)
