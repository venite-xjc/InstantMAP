"""Little-endian sparse scene packets. No torch dependency for SfM output."""
import json
import struct
import numpy as np

from .storage import result_cache


def pack(xyz,rgb,ids,poses,tx,ty,scale=1.,limit=400_000):
    step=max(1,(len(xyz)+limit-1)//limit)
    pts=np.asarray(xyz)[::step]
    p=np.empty(len(pts),[('xyz','<f4',3),('rgba','u1',4)])
    p['xyz']=pts*scale
    p['rgba'][:,:3]=rgb[::step] if rgb is not None and len(rgb)==len(xyz) else [147,220,208]
    p['rgba'][:,3]=255
    cameras=np.empty(len(ids),[('id','<i4'),('pose','<f4',(3,4)),('fov','<f4',2)])
    cameras['id']=ids
    cameras['pose']=poses
    cameras['pose'][:,:,3]*=scale
    cameras['fov']=(tx,ty)
    return struct.pack('<4I',0x31504d49,len(p),len(cameras),0)+p.tobytes()+cameras.tobytes()


def archived(root):
    metrics=json.loads((root/'metrics.json').read_text())
    cache=result_cache(root)
    with np.load(cache/'trajectory.npz') as table,np.load(cache/'map.npz') as sparse:
        f=float(table['intrinsics'][0])
        return pack(sparse['xyz'],sparse['rgb'],table['frame_ids'],table['final'],
                    metrics['width']/(2*f),metrics['height']/(2*f))


def live_packet(viewer, *, compact=False):
    scene=viewer.gs
    s=scene.sink
    keys=s.frame_ids
    # Keep both ends of long trajectories. Sample before copying the poses
    # and keep each phone packet below 76 KiB, including camera frustums.
    if compact and len(keys)>192:
        keys=[keys[i] for i in np.linspace(0,len(keys)-1,192,dtype=int)]
    poses=s._last[[s._slots[k] for k in keys]]
    return pack(scene.prev_xyz,getattr(scene,'sparse_rgb',None),keys,poses,
                s.width/(2*s.focal),s.height/(2*s.focal),s.world_scale,limit=4096 if compact else 95000)
