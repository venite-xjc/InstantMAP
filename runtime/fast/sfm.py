"""Image-only global SfM for single-camera scenes. No prior reconstruction needed."""
from time import perf_counter as now
started = now()
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
import native_lib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pydeps"))
import numpy as np
import cv2
import pycolmap as pc
import export_model
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def features(path, count, size):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise OSError(path)
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if max(w,h) > size:
        s = size / max(w,h)
        gray = cv2.resize(gray, (round(w*s), round(h*s)), interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=int(count*1.4),contrastThreshold=.025)
    keys,desc = sift.detectAndCompute(gray,None)
    out = np.zeros((count, 128), np.uint8)
    if not keys:
        return (w,h), np.empty((0,2)), out, np.empty((0,3), np.uint8)
    order = np.argsort([-k.response*min(k.size,12)**.65 for k in keys])[:count]
    out[:len(order)] = desc[order]
    xy = (cv2.KeyPoint_convert(keys)[order] + 0.5) * np.array([w/gray.shape[1], h/gray.shape[0]])
    x, y = np.minimum(xy.astype(int), [w-1,h-1]).T
    return (w,h), xy, out, im[y,x,::-1].copy()


def match(data, pairs, n, ratio):
    pairs = np.ascontiguousarray(pairs, np.int32)
    out = np.empty((len(pairs),n), np.int32)
    if data.dtype != np.uint8 or not data.flags.c_contiguous or data.shape[2:] != (128,):
        raise ValueError("Expected contiguous uint8 SIFT descriptors")
    if pairs.shape != (len(pairs),2) or pairs.min()<0 or pairs.max()>=len(data):
        raise ValueError("Invalid pairs")
    fn = native_lib.library('matcher').match
    ptr, num = ct.c_void_p, ct.c_int
    fn.argtypes = [ptr, num, num, ptr, num, num, ct.c_float, ptr]
    err = fn(data.ctypes.data, len(data), data.shape[1], pairs.ctypes.data,
             len(pairs), n, ratio, out.ctypes.data)
    if err:
        from instantmap.sfm._cuda import frontend_error
        raise frontend_error(err, f"CUDA matcher error {err}")
    return out


def shortlist(data, k, coarse, adjacent):
    n = len(data)
    pairs = np.column_stack(np.triu_indices(n,1))
    counts = np.count_nonzero(match(data, pairs, coarse, .84),axis=1)
    score = np.full((n,n), -1, np.int32)
    i,j = pairs.T
    score[i,j] = score[j,i] = counts
    seen = np.zeros((n,n), bool)
    seen[np.arange(n)[:,None],np.argsort(-score,axis=1)[:,:k]] = True
    return pairs[seen[i,j] | seen[j,i] | (j-i<=adjacent)]


def verify(xy, pair, row):
    i,j = map(int,pair)
    b = np.flatnonzero(row)
    if len(b)<18:
        return None
    a = row[b]&0xffff
    F, mask = cv2.findFundamentalMat(xy[i][a], xy[j][b], cv2.USAC_MAGSAC, 2.0, .999, 750)
    if F is None or mask.sum()<16:
        return None
    inliers = np.column_stack((a,b))[mask.ravel()!=0].astype(np.uint32)
    return i,j,F,inliers


def focal_estimate(edges, w, h):
    # For a shared focal length the two non-zero singular values of K^T F K agree.
    fs = np.geomspace(.45,2.0,61)*max(w,h)
    sample = sorted(edges, key=lambda e:-len(e[3]))[:500]
    F = np.stack([e[2] for e in sample])
    K = np.repeat(np.array([[[1.,0,w/2],[0,1.,h/2],[0,0,1]]]),len(fs),axis=0)
    K[:,0,0] = K[:,1,1] = fs
    E = K[:,None].transpose(0,1,3,2) @ F @ K[:,None]
    sv = np.linalg.svd(E,compute_uv=False)
    return float(fs[np.median(1-sv[:,:,1]/sv[:,:,0],axis=1).argmin()])


def calibrated(edge,xy,camera,limit):
    i,j,F,matches = edge
    x,y = xy[i][matches[:,0]],xy[j][matches[:,1]]
    options = pc.RANSACOptions(max_error=2.5, min_num_trials=5, max_num_trials=80,
                               confidence=.995, random_seed=42)
    result = pc.estimate_relative_pose(camera,x,camera,y,options)
    if result is None or result["num_inliers"]<15:
        return None
    pose = result["cam2_from_cam1"]
    matches = matches[result["inlier_mask"].ravel()]
    # Preserve consistent features across edges for the pose solve. The
    # unthinned F-inliers are retained separately for final triangulation.
    if limit and len(matches)>limit:
        cost = np.max(matches,axis=1)
        matches = matches[np.argpartition(cost,limit-1)[:limit]]
    return i,j,pc.TwoViewGeometry(config=pc.TwoViewGeometryConfiguration.CALIBRATED,
             E=pc.essential_matrix_from_pose(pose),cam2_from_cam1=pose,F=F,inlier_matches=matches)


def database(files, xy, edges, camera, args):
    db = pc.Database.open(":memory:")
    db.write_camera(camera,True)
    rig = pc.Rig(rig_id=1)
    rig.add_ref_sensor(camera.sensor_id)
    db.write_rig(rig,True)
    for i,path in enumerate(files,1):
        image = pc.Image(name=path.name,camera_id=1,image_id=i)
        db.write_image(image,True)
        frame = pc.Frame(frame_id=i,rig_id=1)
        frame.add_data_id(image.data_id)
        db.write_frame(frame,True)
        db.write_keypoints(i,xy[i-1].astype(np.float32))
    with ThreadPoolExecutor(args.threads) as pool:
        for i,j,g in filter(None,pool.map(lambda e: calibrated(e,xy,camera,args.edge_cap),edges)):
            db.write_two_view_geometry(i+1,j+1,g)
    return db


def fast_position(rec, xy, args):
    n = len(xy)
    R = np.zeros((n,3,3))
    for i in rec.reg_image_ids():
        R[i-1] = rec.image(i).cam_from_world().rotation.matrix()
    points = list(rec.points3D.values())
    offsets = np.zeros(len(points)+1,np.int32)
    offsets[1:] = np.cumsum([p.track.length() for p in points])
    obs = np.array([(e.image_id-1,e.point2D_idx) for p in points for e in p.track.elements], np.int32)
    ids = obs[:,0].copy()
    coords = np.zeros((n,args.features,2))
    for i,pts in enumerate(xy):
        coords[i,:len(pts)] = pts
    f,cx,cy,_ = rec.camera(1).params
    dirs = np.ones((len(ids),3))
    dirs[:,:2] = (coords[ids,obs[:,1]]-[cx,cy])/f
    rays = np.ascontiguousarray(np.einsum('ij,ijk->ik',dirs,R[ids]))
    C = np.zeros((n,3))
    X = np.zeros((len(points),3))
    fn = ct.CDLL(str(HERE/"position.so")).position
    fn.argtypes = [ct.c_int,ct.c_int]+[ct.c_void_p]*5
    rc = fn(n,len(points),*(x.ctypes.data for x in (offsets,ids,rays,C,X)))
    if rc:
        raise RuntimeError(f"Position solve failed {rc}")
    for i in rec.reg_image_ids():
        ri = R[i-1]
        rec.frame(i).set_cam_from_world(1,pc.Rigid3d(pc.Rotation3d(ri),-ri@C[i-1]))
    for p,x in zip(points,X):
        p.xyz = x
    obs = pc.ObservationManager(rec)
    obs.filter_all_points3D(f*.055,.35)
    rec.normalize()
    print("position points",rec.num_points3D())


def reconstruct(db, xy, args, times):
    start = now()
    opts = pc.GlobalPipelineOptions()
    opts.multiple_models = False
    opts.decompose_relative_pose = False
    opts.num_threads = args.threads
    opts.random_seed = 42
    opts.image_path = ""
    m = opts.mapper
    m.num_threads = args.threads
    m.global_positioning.use_gpu = False
    m.track_required_tracks_per_view = args.tracks
    m.skip_retriangulation = True
    m.ba_num_iterations = args.ba_rounds
    m.ba_skip_fixed_rotation_stage = True
    m.skip_global_positioning = m.skip_bundle_adjustment = not args.stock_gp
    m.bundle_adjustment.ceres.use_gpu = False
    solver = m.bundle_adjustment.ceres.solver_options
    solver.max_num_iterations = args.ba_steps
    solver.function_tolerance = 1e-4
    solver.num_threads = args.threads
    models = pc.ReconstructionManager()
    pipeline = pc.GlobalPipeline(opts, db, models)
    pipeline.run()
    if not models.size():
        raise RuntimeError("No model")
    rec = models.get(0)
    if not args.stock_gp:
        t = now()
        times["graph"] = round(t-start,5)
        fast_position(rec,xy,args)
        times["position"] = round(now()-t,5)
        print("position",times["position"])
        t = now()
        manager = pc.ObservationManager(rec)
        ba = m.bundle_adjustment
        ba.ceres.loss_function_type = pc.LossFunctionType.HUBER
        for it in range(args.ba_rounds):
            ba.ceres.loss_function_scale = 2. if it==0 else 1.
            pc.bundle_adjustment(rec,ba)
            manager.filter_all_points3D(4 if it+1==args.ba_rounds else 8,1.)
            rec.normalize()
        times["ba"] = round(now()-t,5)
        print("BA",times["ba"])
    return rec


def run(images, output, args):
    times = {}
    start = last = now()
    def mark(name):
        nonlocal last
        t = now()
        times[name] = round(t-last,5)
        print(name,times[name],flush=True)
        last = t
    output.mkdir(parents=True,exist_ok=False)
    model = output/"sparse"/"0"
    model.mkdir(parents=True)
    files = sorted(f for f in images.iterdir() if f.suffix.lower() in (".jpg",".jpeg",".png"))
    if not (3<=len(files)<=4096):
        raise ValueError("Expected 3 to 4096 images")
    with ThreadPoolExecutor(args.threads) as pool:
        init = pool.submit(match,np.zeros((2,32,128),np.uint8),[(0,1)],32,.8)
        dims,xy,desc,colors = zip(*pool.map(lambda f: features(f,args.features,args.size), files))
        if len(set(dims))!=1:
            raise ValueError("Shared camera requires equal image sizes")
        w,h = dims[0]
        data = np.stack(desc)
        del desc
        mark("extract")
        init.result()
        pairs = shortlist(data, args.neighbors, args.coarse, args.adjacent)
        mark("shortlist")
        raw = match(data, pairs, args.features, args.ratio)
        mark("match")
        edges = list(filter(None,pool.map(lambda p,r:verify(xy,p,r), pairs, raw)))
        if not edges:
            raise RuntimeError("No geometrically verified pairs")
        print(len(files),len(pairs),len(edges),sum(len(e[3]) for e in edges))
        mark("verify")
    focal = focal_estimate(edges, w, h)
    camera = pc.Camera.create_from_model_name(1,"SIMPLE_RADIAL",focal,w,h)
    camera.has_prior_focal_length = True
    print("estimated",camera)
    db = database(files,xy,edges,camera,args)
    mark("calibrate_db")
    rec = reconstruct(db,xy,args,times)
    mark("mapper")
    ids,xyz,errors = export_model.triangulate(rec,edges,xy,args)
    mark("triangulate")
    length,minobs = export_model.write(model,rec,xy,colors,ids,xyz,errors)
    mark("export")
    times["total"] = round(last-start,5)
    stats = dict(scene=images.parent.name, input=len(files),pairs=len(pairs), edges=len(edges),
                 initial_f=focal, camera=rec.camera(1).params.tolist(),
                 registered=rec.num_reg_images(), points=len(xyz), solve_points=rec.num_points3D(),
                 reproj=float(errors.mean()), min_obs=minobs, track_len=length,
                 times=times, args=vars(args))
    print(json.dumps(stats),flush=True)
    (output/"timing.json").write_text(json.dumps(stats,indent=2)+"\n")
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scenes",nargs="+")
    p.add_argument("--tag",required=True)
    p.add_argument("--threads",type=int,default=32)
    p.add_argument("--features",type=int,default=6144)
    p.add_argument("--coarse",type=int,default=448)
    p.add_argument("--size",type=int,default=1100)
    p.add_argument("--neighbors",type=int,default=14)
    p.add_argument("--adjacent",type=int,default=4)
    p.add_argument("--edge-cap",type=int,default=320)
    p.add_argument("--ratio",type=float,default=.82)
    p.add_argument("--tracks",type=int,default=135)
    p.add_argument("--ba-rounds",type=int,default=2)
    p.add_argument("--ba-steps",type=int,default=18)
    p.add_argument("--stock-gp",action="store_true")
    p.add_argument("--min-track",type=int,choices=(2,3),default=3)
    p.add_argument("--max-error",type=float,default=3.)
    args = p.parse_args()
    if not (32<=args.coarse<=args.features<=8192) or args.coarse%32 or args.features%32:
        p.error("coarse and features must be multiples of 32 with 32 <= coarse <= features <= 8192")
    if not (0<args.ratio<1 and args.threads>=1 and args.max_error>0 and
            args.ba_rounds>0 and args.tracks>0 and args.size>=32 and args.edge_cap>=0):
        p.error("Invalid solver or feature settings")
    if Path(args.tag).name!=args.tag or args.tag in ("",".",".."):
        p.error("Use a new output directory name as the tag")
    print("startup",now()-started)
    for scene in args.scenes:
        root = HERE.parent / "runs" / scene
        print("scene",scene,flush=True)
        run(root/"images",root/args.tag,args)
