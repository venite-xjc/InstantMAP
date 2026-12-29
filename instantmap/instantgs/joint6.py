"""Single-process image-only reconstruction with a shared CUDA image stack."""
from time import perf_counter as clock
_boot=clock()
import os, sys, random, json, argparse, ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Lock
import torch
import instantgs
import engine
from pipeline import np, ROOT, valid_name
import bundle, shared_rgb, gs_pipe
from scene import GaussianModel, Scene
from scene.cameras import Camera
from instantgs import camera_upload
from arguments import add_scene_arguments, add_training_arguments, check_arguments
from arguments.schedule import training_schedule
from utils.image_utils import ImageMetrics,view_batches
from utils.result_utils import mean_image_metrics

BASE=ROOT.parents[1]
_lock=Lock()
_ba=ct.CDLL(str(ROOT/'_fixed_ba.so'))
_ba.optimize.argtypes=bundle.fn.argtypes
_ba.ba_timeline.argtypes=[ct.c_void_p,ct.c_void_p]

def setup():
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    if bundle.lib.warm_ba() or _ba.warm_ba():raise RuntimeError('cuSolver failed')
    torch.cuda.synchronize()

def options(base,steps,resolution,eval_views,quick):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    add_scene_arguments(parser,training=True)
    add_training_arguments(parser)
    parser.add_argument('--quiet',action='store_true')
    args=parser.parse_args(['-s',str(base),'-i','images','-r',str(resolution),
            '--iterations',str(steps),'--compact_box_mult','0.25','--lambda_dssim','0.65',
            '--metrics_only','--quiet','--skip_lpips']+(['--eval'] if eval_views else []))
    if quick:
        args.batch_sizes=[3,1]
        args.batch_size_until_iter=[680]
        args.res_downscale_until_iter=[380,570]
    check_arguments([args])
    return args

class SharedImages:
    def __init__(self):
        self.bgr=None
    def __call__(self,n,h,w):
        if self.bgr is not None:raise RuntimeError('Repeated allocation in capture')
        self.bgr=torch.empty((n,h,w,3),dtype=torch.uint8,device='cuda')
        torch.cuda.current_stream().synchronize()
        return self.bgr

def plan_refinement(model):
    # Group observation indices by point once. Fixed intrinsics keep all
    # scales of the already-rectified target images valid after the update.
    row,col=np.nonzero(model.ids>=0)
    pid=model.ids[row,col]
    sort=np.argsort(pid,kind='stable')
    offsets=np.zeros(len(model.xyz)+1,np.int32)
    np.cumsum(model.track_lengths,out=offsets[1:])
    uv=np.concatenate([xy[ids[:len(xy)]>=0] for xy,ids in zip(model.xy,model.ids)])
    obs=np.ascontiguousarray(np.column_stack((row[sort],pid[sort])),np.int32)
    pose=np.ascontiguousarray(np.column_stack((model.w2c[:,:,:3].reshape(-1,9),model.w2c[:,:,3])))
    return pose,model.intrinsics.copy(),model.xyz.copy(),obs,offsets,uv[sort]

def refine(model,steps,arrays):
    pose,K,X,ids,off,uv=arrays
    assert all(t.flags.c_contiguous for t in arrays) and uv.shape==ids.shape and off[-1]==len(ids)
    stats=np.zeros(4)
    t=clock()
    rc=_ba.optimize(len(pose),len(X),len(ids),*(a.ctypes.data for a in arrays),steps,1.,stats.ctypes.data)
    end=clock()
    if rc or not np.isfinite(stats).all() or stats[1]>stats[0] or not np.array_equal(K,model.intrinsics):
        raise RuntimeError(f'Joint refinement failed {rc}: {stats}')
    T=np.concatenate((pose[:,:9].reshape(-1,3,3),pose[:,9:,None]),axis=2)
    if not np.isfinite(T).all() or not np.isfinite(X).all():raise RuntimeError('Nonfinite BA output')
    return T,X,t,end,stats

def refined_model(model,solution,arrays):
    T,X,_,_,_=solution
    _,K,_,ids,off,uv=arrays
    # Independently refresh per-point metrics in blocks, with bounded temporaries.
    errors=np.empty(len(ids))
    for i in range(0,len(ids),65536):
        sl=slice(i,i+65536)
        cam=T[ids[sl,0]]
        q=np.einsum('nij,nj->ni',cam[:,:,:3],X[ids[sl,1]])+cam[:,:,3]
        if np.any(q[:,2]<=0):raise ValueError('BA introduced negative depths')
        v=q[:,:2]/q[:,2:]
        pred=K[0]*v*(1.+K[3]*np.sum(v*v,axis=1,keepdims=True))+K[1:3]
        errors[sl]=np.linalg.norm(pred-uv[sl],axis=1)
    values=np.add.reduceat(errors,off[:-1])/model.track_lengths
    return replace(model,w2c=T,xyz=X,errors=values)

def upload_poses(cameras,T):
    subset=T[cameras.indices]
    r=np.ascontiguousarray(subset[:,:,:3].transpose(0,2,1))
    t=np.ascontiguousarray(subset[:,:,3])
    return camera_upload.upload_camera_transforms(r,t)

def build_views(cameras,T,images,schedule=None,profile=None,*,ordered=False,pyramid=None):
    if not cameras.indices:return
    cameras.stacked_transforms,poses=upload_poses(cameras,T)
    metadata=list(cameras.metadata())
    if ordered:
        stack=images
        if len(stack)!=len(poses):raise ValueError('Image and camera counts differ')
    else:
        indices=torch.tensor(cameras.indices,device=images.device,dtype=torch.long)
        stack=images.index_select(0,indices)
    def create(rows):
        return [Camera(i,m.image_name,pose,float(np.tan(m.fov_x/2)),float(np.tan(m.fov_y/2)),
                       *image) for i,(m,image,pose) in enumerate(zip(metadata,rows,poses))]
    cameras.cameras=create([(stack,x,i) for i,x in enumerate(stack.unbind())])
    cameras.resolution_cameras=[cameras.cameras]
    if schedule is not None:
        scales=tuple(scale for scale,_ in schedule.resolution_schedule)
        if pyramid is not None:
            if len(pyramid)!=len(scales):raise ValueError('Pyramid length mismatch')
            levels=pyramid
        elif profile is None:
            levels=camera_upload.downscale_camera_images([(stack,i) for i in range(len(poses))],scales)
        else:
            levels=profile.levels(stack,scales)
        cameras.resolution_cameras.extend(create(level) for level in levels)

def refresh(cameras,T,*,packed=False):
    if not cameras.indices:return
    stacked,rows=upload_poses(cameras,T)
    # Native TrainingState holds these exact matrices, centers and rotation
    # views for every pyramid level. Never rebind the captured tensor handles.
    if packed:
        from infra8 import copy_transforms
        packed=copy_transforms(cameras,stacked,rows)
    if not packed:
        for dst,src in zip(cameras.stacked_transforms,stacked):dst.copy_(src)
        for camera,row in zip(cameras.cameras,rows):camera.view_rotation.copy_(row[2])
    cameras.rotations[:]=T[:,:,:3].transpose(0,2,1)
    cameras.translations[:]=T[:,:,3]
    return packed

def make_scene(model,images,focal,options,schedule,profile=None,*,prepared=None):
    info=gs_pipe.scene_info(model,options,focal)
    scene=Scene.__new__(Scene)
    scene.gaussians=g=GaussianModel()
    scene.cameras_extent=info.radius
    scene.train_cameras,scene.test_cameras=info.train_cameras,info.test_cameras
    random.shuffle(scene.train_cameras.indices)
    random.shuffle(scene.test_cameras.indices)
    g.create_from_pcd(info.point_cloud,info.radius,options.pcd_init_opacity)
    g.setup_training(options,schedule,info.point_cloud.points,options.initial_capacity)
    if prepared is None:
        build_views(scene.train_cameras,model.w2c,images,schedule,profile)
        build_views(scene.test_cameras,model.w2c,images)
    else:
        prepared.check_split(scene)
        build_views(scene.train_cameras,model.w2c,prepared.images,schedule,profile,
                    ordered=True,pyramid=prepared.pyramid)
        build_views(scene.test_cameras,model.w2c,prepared.held,ordered=True)
    scene.bg_color=(1,1,1) if options.white_background else (0,0,0)
    scene.background=torch.tensor(scene.bg_color,dtype=torch.float32,device='cuda')
    return scene

def verify_views(scene,model):
    for split in (scene.train_cameras,scene.test_cameras):
        if not split.indices:continue
        a=np.stack([c.world_view_transform.cpu().numpy().T[:3] for c in split.cameras])
        np.testing.assert_allclose(a,model.w2c[split.indices],rtol=2e-6,atol=2e-6)
        np.testing.assert_allclose(split.stacked_transforms[0].cpu().numpy().transpose(0,2,1)[:,:3],
                                   a,atol=1e-6)

@torch.no_grad()
def reconstruct(image_dir,*,iterations=1000,resolution=2,pose_steps=5,switch=128,world_scale=10.,
                sequential=False,stable=False,eval_views=False,check_pixels=False,quick=False,
                profile=None):
    """Return a renderable InstantGS Scene, updated sparse model and measurements."""
    if not (0<switch<iterations and pose_steps>=0):raise ValueError('Invalid BA/sharing schedule')
    with _lock,ThreadPoolExecutor(1) as worker,torch.cuda.stream(torch.cuda.default_stream()):
        image_dir=Path(image_dir)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=clock()
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)
        opt=options(image_dir.parent,iterations,resolution,eval_views,quick)
        infra=getattr(profile,'preprocess',False)
        if infra:
            from infra8 import PreparedImages
            if resolution!=1 or quick or iterations!=1000 or switch!=128:
                raise ValueError('Expected the v6 full-resolution schedule')
            schedule=training_schedule(opt)
            if getattr(profile,'infra9',False):
                from bridge9 import StagedImages
                cache=StagedImages(opt,schedule,profile.levels)
            else:cache=PreparedImages(opt,schedule,profile.levels)
        else:
            cache=SharedImages()
        sfm_args=engine.config(*(['--stable','--weighted'] if stable else []))
        if profile is not None:profile.configure_sfm(sfm_args)
        model,log=engine.reconstruct(image_dir,sfm_args,image_sink=cache)
        # SfM normalizes ray lengths to about 1. InstantGS clips at z=0.2.
        # Scale BOTH translations and points to move the near plane closer.
        if not np.isfinite(world_scale) or world_scale<=0:raise ValueError('Invalid scale')
        model.w2c[:,:,3]*=world_scale
        model.xyz[:]*=world_scale
        sfm_end=clock()
        if check_pixels:
            import cv2
            for i,name in enumerate(model.names):
                ref=cv2.imread(str(image_dir/name),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                np.testing.assert_array_equal(ref,cache.bgr[i].cpu().numpy())
            print('Shared pixels agree',len(model.names))
        packer=getattr(cache,'pack',None) or (profile.pack if profile else plan_refinement)
        pack=worker.submit(packer,model) if pose_steps else None
        del packer
        if infra:
            cache.check(model)
            images,focal=cache.rgb,cache.focal
            launch=cache.enqueued-cache.start
            headstart=sfm_end-cache.enqueued
        else:
            images,focal=shared_rgb.rectify(cache.bgr,model.intrinsics,resolution)
        if profile is not None and not infra:
            profile.configure_training(opt,model)
            check_arguments([opt])
            iterations=opt.iterations
            if switch>=iterations:raise ValueError('Pose update too late')
        if not infra:schedule=training_schedule(opt)
        bgr_bytes=cache.bgr.numel()
        del cache.bgr
        solution=None
        correction=None
        scene=make_scene(model,images,focal,opt,schedule,profile,prepared=cache if infra else None)
        del images,cache
        # Optional offline prior. The view split and UID order are final here.
        prior=getattr(profile,'prepare_prior',None)
        if prior is not None:prior(scene,model)
        packed_splits=0
        state=instantgs.prepare_training_state(scene,opt,schedule)
        quality=getattr(profile,'training_quality',None)
        scores=None
        if quality and hasattr(state,'quality_plan') and hasattr(state,'record_quality'):
            from .training_quality import TrainingScores
            # Views seen only before the pose correction need a fresh render.
            first=switch+1 if pose_steps else 1
            scores=TrainingScores(state,scene.train_cameras,first,opt.iterations,
                                  patches=quality=='patches')
        torch.cuda.synchronize()
        use_overlap=pose_steps and not sequential
        if pose_steps:
            origin,g0,g1=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            inputs=pack.result()
            origin.record()
            solve=worker.submit(refine,model,pose_steps,inputs)
            # The control has the same seed points and the same update
            # boundary, but completes the solve before any GS step.
            if sequential:solve.result()
            g0.record()
        begin=clock()
        overlap=stall=0.
        # Optional InstantMAP policy, executed between native optimizer calls.
        constraints=getattr(profile,'geometry_constraints',None)
        for step in range(1,opt.iterations):
            state.train_step(step)
            if scores is not None:scores.collect(state,step)
            if step in schedule.density_iterations:state.densify_and_prune(step)
            if constraints and step in constraints.steps:
                constraints(step,scene.gaussians,correction.result() if correction else model,focal)
            if step==switch and pose_steps:
                g1.record()
                g1.synchronize()
                early_done=clock()
                solution=solve.result()
                overlap=max(0.,min(early_done,solution[3])-max(begin,solution[2]))
                correct=getattr(profile,'correct',refined_model)
                correction=worker.submit(correct,model,solution,pack.result())
                for split in (scene.train_cameras,scene.test_cameras):
                    packed_splits+=int(bool(refresh(split,solution[0],packed=infra)))
                stall=clock()-early_done
        state.finalize_training()
        buffers=int(state.state_buffer_bytes)
        state.release_buffers()
        scene.gaussians.release_training_storage()
        del state
        if correction is not None:model=correction.result()
        torch.cuda.synchronize()
        if scores is not None:scene.view_quality=scores.report()
        end=clock()
        gaussians=len(scene.gaussians.get_xyz)
        if not gaussians:raise RuntimeError('No Gaussians')
        timing=dict(total=end-start,sfm=sfm_end-start,prep=begin-sfm_end,train=end-begin,
                    overlap=overlap,stall=stall,gaussians=gaussians,iterations=iterations,
                    test_views=len(scene.test_cameras.indices),train_views=len(scene.train_cameras.indices),
                    bgr_bytes=bgr_bytes,peak_gb=(torch.cuda.max_memory_allocated()+buffers)/1.e9,
                    resolution=resolution,pose_steps=pose_steps,switch=switch,world_scale=world_scale,
                    sequential=sequential,stable=stable,check_pixels=check_pixels,quick=quick)
        if infra:timing.update(rgb_submit=launch,rgb_headstart=headstart,packed_splits=packed_splits)
        if pose_steps:
            ba_ms=np.zeros(2,np.float32)
            if _ba.ba_timeline(origin.cuda_event,ba_ms.ctypes.data):raise RuntimeError('Missing BA timing')
            a,b=map(float,ba_ms)
            c,d=origin.elapsed_time(g0),origin.elapsed_time(g1)
            timing.update(cuda_ba=(b-a)*.001,cuda_early_gs=(d-c)*.001,
                          cuda_overlap=max(0.,min(b,d)-max(a,c))*.001)
        if solution is not None:
            timing.update(pose=solution[3]-solution[2],cost_before=solution[4][0],
                          cost_after=solution[4][1],accepted=int(solution[4][3]))
        log['sparse_reproj']=log['reproj']
        log['reproj']=float(model.errors.mean())
        log['v6']=timing
        if profile is not None:
            log['preset']=profile.name
            log['training']=vars(opt)
            timing.update(width=model.width,height=model.height)
            held=scene.test_cameras
            log['test_names']=sorted(c.image_name for c in held.cameras) if held.indices else []
            if any(tuple(c.original_image.shape)!=(3,model.height,model.width)
                   for split in (scene.train_cameras,held) if split.indices for c in split.cameras):
                raise ValueError('Full size camera required')
        if constraints:log["constraints"]=constraints.history
        return scene,model,log

@torch.no_grad()
def assess(scene,preview):
    # Same InstantGS evaluation as train.evaluate without flushing the allocator
    # between requests. Test images never enter the training batches.
    views=sorted(scene.get_test_cameras(),key=lambda c:c.image_name)
    render=instantgs.prepare_render_state(scene,.25)
    scores=ImageMetrics(None)
    for _,batch in view_batches(views,quiet=True):
        outputs=render.render_byte_images(batch)
        scores.add(zip(outputs,(v.original_image for v in batch)))
        if preview is not None:
            import cv2
            image=torch.cat([batch[0].original_image,outputs[0]],dim=2)
            bgr=instantgs.image_ops.png_pixels(image).numpy()[:,:,::-1]
            if not cv2.imwrite(str(preview),bgr,[cv2.IMWRITE_JPEG_QUALITY,95]):
                raise OSError(preview)
            preview=None
    return mean_image_metrics(scores.per_view_scores())

def run(scene_name,tag,args,*,profile=None,images_root=None):
    if not valid_name(scene_name) or not valid_name(tag):raise ValueError('Use plain directory names')
    base=BASE/'runs'/scene_name
    out=base/tag
    if out.exists():raise FileExistsError(out)
    source=base/'images' if images_root is None else Path(images_root)/scene_name/'images'
    scene,model,log=reconstruct(source,iterations=args.iterations,resolution=args.resolution,
            pose_steps=args.pose_steps,switch=args.switch,sequential=args.sequential,stable=args.stable,
            eval_views=not args.all_views,check_pixels=args.check_pixels,world_scale=args.world_scale,
            quick=args.quick,profile=profile)
    log['image_dir']=str(source)
    t=log['v6']
    log['scene']=scene_name
    print('ready',scene_name,*[round(t[k],4) for k in ('sfm','prep','train','pose','cuda_overlap','total') if k in t],flush=True)
    out.mkdir()
    start=clock()
    if not args.all_views:
        metrics=assess(scene,out/'preview.jpg' if args.preview else None)
        t.update(psnr=float(metrics['PSNR']),ssim=float(metrics['SSIM']))
    t['eval_seconds']=clock()-start
    if args.reference or args.check_pixels:
        log['validated_reproj']=model.validate()
        verify_views(scene,model)
        if not torch.isfinite(scene.gaussians.get_xyz).all().item():raise ValueError('Invalid Gaussians')
    if args.reference:
        import evaluate
        ref=evaluate.reference_poses(base)
        if not ref or set(model.names)!=set(ref):raise ValueError('Reference names mismatch')
        log['reference']={k:float(v) for k,v in evaluate.compare(model.poses(),ref).items()}
    if args.save:
        start=clock()
        scene.model_path=str(out)
        scene.save(t['iterations'])
        model.save(out/'sparse.npz')
        all_cameras=scene.train_cameras.camera_to_json(list(range(len(model.names))))
        (out/'cameras.json').write_text(json.dumps(all_cameras))
        t['save_seconds']=clock()-start
    (out/'timing.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    print('done',scene_name,json.dumps(t),flush=True)
    return log

def parse(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('scenes',nargs='*')
    p.add_argument('--iterations',type=int,default=1000)
    p.add_argument('--resolution',type=int,default=2)
    p.add_argument('--pose-steps',type=int,default=5)
    p.add_argument('--switch',type=int,default=128)
    p.add_argument('--world-scale',type=float,default=10.)
    for name in ('stable','sequential','reference','check-pixels','save','all-views','preview','quick'):
        p.add_argument('--'+name,action='store_true')
    return p.parse_args(argv)

def main():
    args=parse()
    setup()
    print('init_seconds',clock()-_boot)
    try:
        for name in args.scenes or 'stump treehill bicycle flowers garden bonsai counter kitchen room'.split():
            run(name,args.tag,args)
    finally:engine.close()
    print('process_seconds',clock()-_boot)

if __name__=='__main__':main()
