"""Export rectified RGB and camera-space geometry from a saved reconstruction."""
import json
from pathlib import Path
from types import SimpleNamespace

from .pipeline import destination
from .storage import result_cache


def export_planes(source, output, indices=None):
    """Export NPZ files for zero-based camera indices, or every view if omitted."""
    root = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser()
    views=json.loads((root/'cameras.json').read_text())
    chosen=range(len(views)) if indices is None else list(indices)
    if not chosen or len(set(chosen))!=len(chosen) or min(chosen)<0 or max(chosen)>=len(views):
        raise ValueError(f'Select unique camera indices in 0..{len(views)-1}')
    from ..instantpgsr import activate, save_planes
    activate()
    import numpy as np
    import torch
    from instantgs import camera_upload
    from scene.cameras import Camera
    from scene.gaussian_model import GaussianModel
    meta=json.loads((result_cache(root)/'gs/onlinegs.json').read_text())
    model=GaussianModel()
    model.load_ply(str(root/f"point_cloud/iteration_{int(meta['steps'])}/point_cloud.ply"))
    scene=SimpleNamespace(gaussians=model,background=torch.zeros(3,device='cuda'),cameras_extent=meta['extent'])
    with destination(output) as folder:
        for i in chosen:
            v=views[i]
            w,h=v['width'],v['height']
            R=np.asarray(v['rotation'],dtype=np.float64)
            t=-R.T@np.asarray(v['position'])
            w2c=np.column_stack([R.T,t])
            _,poses=camera_upload.upload_camera_transforms(np.ascontiguousarray(R[None]),t[None].copy())
            image=torch.zeros(1,3,h,w,device='cuda',dtype=torch.uint8)
            camera=Camera(i,v['img_name'],poses[0],w/(2*v['fx']),h/(2*v['fy']),image,image[0],0)
            save_planes(scene,camera,w2c,folder/f'{i:06d}.npz')
            print(i,v['img_name'],flush=True)
    return len(chosen)
