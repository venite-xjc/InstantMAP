"""Export and held-out image metrics. No training or optimization after capture."""
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace
import json
import numpy as np
import torch
import cv2
import instantgs
from utils.image_utils import ImageMetrics

def stats(values):
    v=np.asarray(values,np.float64)
    if not len(v):return dict(count=0,total=0.,mean=0.,p95=0.,max=0.)
    return dict(count=len(v),total=float(v.sum()),mean=float(v.mean()),
                p95=float(np.percentile(v,95)),max=float(v.max()))

def finish(gs):
    g,sink,out=gs.g,gs.sink,gs.out
    out.mkdir(exist_ok=True,parents=True)
    if g is None or not gs.iter:raise RuntimeError('No trained Gaussians to export')
    if gs.revision!=sink.revision:raise RuntimeError('Call update after the final camera publication')
    hold=[t for t in sink.frame_ids if t%8==0]
    if not hold:raise RuntimeError('No held-out views')
    assert set(hold).isdisjoint(gs.per_cam)
    select=[hold[i] for i in np.rint(np.linspace(0,len(hold)-1,min(16,len(hold)))).astype(int)]
    scene=SimpleNamespace(gaussians=g,background=gs.bg,cameras_extent=gs.extent)
    for p in [g.get_xyz,g.get_features_dc,g.get_scaling,g.get_opacity,g.get_rotation,g.get_features_rest]:
        if not bool(torch.isfinite(p).all()):raise RuntimeError('Nonfinite Gaussian parameters')
    start=clock()
    g.save_ply(str(out/'onlinegs.ply'))
    saved=clock()
    engine=instantgs.prepare_render_state(scene,.25)
    metric=ImageMetrics(None)
    rows=[]
    for t in hold:
        cam=sink.camera(t)
        img=engine.render_byte_images([cam])[0]
        metric.add([(img,cam.original_image)])
        if t not in select:continue
        pred=instantgs.image_ops.png_pixels(img).numpy()[:,:,::-1].copy()
        ref=instantgs.image_ops.png_pixels(cam.original_image).numpy()[:,:,::-1]
        name=f'frame_{t:04d}.jpg'
        pair=f'pair_{t:04d}.jpg'
        for key,image in ((name,pred),(pair,np.concatenate((ref,pred),axis=1))):
            if not cv2.imwrite(str(out/key),image,[cv2.IMWRITE_JPEG_QUALITY,96]):raise OSError(out/key)
        rows.append(dict(frame=int(t),render=name,pair=pair))
    scores=metric.per_view_scores()
    for row in rows:
        i=hold.index(row['frame'])
        row.update(psnr=float(scores['PSNR'][i]),ssim=float(scores['SSIM'][i]))
    result=dict(steps=gs.iter,extent=gs.extent,gaussians=len(g.get_xyz),psnr=float(scores['PSNR'].mean()),
         ssim=float(scores['SSIM'].mean()),views=len(hold),width=sink.width,height=sink.height,
         split='Registered IDs divisible by 8 held out of GS. Geometry uses all frames. All scored. Save up to 16 evenly spaced held-out IDs.',
         samples=rows,per_view=[dict(frame=int(t),psnr=float(scores['PSNR'][i]),ssim=float(scores['SSIM'][i])) for i,t in enumerate(hold)],train_views=len(gs.per_cam),train_candidates=len(gs.train),holdout_views=len(hold),
         input_train_samples=sum(gs.per_cam.values()),repeated_train_views=sum(n>1 for n in gs.per_cam.values()),
         first_seed=gs.first_count,additional_seed=gs.added,injections=gs.inserts,density_events=gs.events,
         local_warps=gs.local_warps,pose_warps=gs.warps,net_scale=gs.scale,gaussian_peak=gs.live_peak,state_buffer_peak_bytes=gs.state_mem,
         reuse_batches=gs.reuses,camera_updates=gs.api_calls,latest_revision=gs.revision,latest_trained_revision=gs.last_train_rev,
         train_ms=stats(gs.steps_ms),update_ms=stats(gs.update_ms),prepare_ms=stats(gs.prepare_ms),
         overshoot_ms=stats(gs.overshoot),step_ms=float(sum(gs.steps_ms)/max(1,sum(gs.per_cam.values())//2)),
         save_s=saved-start,eval_and_images_s=clock()-saved,ply='onlinegs.ply')
    (out/'onlinegs.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result
