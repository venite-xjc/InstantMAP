# COLMAP point layout follows InstantGS utils/colmap.py (Apache-2.0).
# InstantMAP exports its own triangulated tracks and camera IDs.
"""Triangulate the full graph once and serialize consistent COLMAP 3.x binaries."""
import ctypes as ct
from pathlib import Path
import struct
import numpy as np


def triangulate(rec, edges, xy, args):
    n,k = len(xy),args.features
    coords = np.zeros((n,k,2))
    for i,pts in enumerate(xy):
        coords[i,:len(pts)] = pts
    pairs = np.concatenate([m+np.array([i*k,j*k],np.uint32) for i,j,_,m in edges],axis=0)
    pairs = np.ascontiguousarray(pairs,np.int32)
    R,C = np.zeros((n,3,3)),np.full((n,3),np.nan)
    for i in rec.reg_image_ids():
        R[i-1] = rec.image(i).cam_from_world().rotation.matrix()
        C[i-1] = rec.image(i).projection_center()
    param = np.ascontiguousarray(rec.camera(1).params,np.float64)
    ids = np.full((n,k),-1,np.int32)
    xyz = np.empty((n*k//args.min_track,3))
    errors = np.empty(len(xyz))
    fn = ct.CDLL(str(Path(__file__).with_name("triangulate.so"))).triangulate
    fn.argtypes = [ct.c_int]*3+[ct.c_void_p]*8+[ct.c_int,ct.c_double,ct.c_int]
    count = fn(n,k,len(pairs),*(t.ctypes.data for t in (pairs,coords,param,R,C,ids,xyz,errors)),
               args.min_track,args.max_error,min(args.threads,12))
    if count<=0:
        raise RuntimeError("No valid triangulated points")
    return ids,xyz[:count],errors[:count]


def write(model,rec,xy,colors,ids,xyz,errors):
    camera = rec.camera(1)
    (model/"cameras.bin").write_bytes(struct.pack("<QiiQQ4d",1,1,2,camera.width,camera.height,*camera.params))
    # Compact keypoint arrays and record the same indices in the 3D tracks.
    img,kp = np.nonzero(ids>=0)
    pid = ids[img,kp]
    order = np.argsort(pid,kind="stable")
    offsets = np.r_[0,np.bincount(img,minlength=len(xy)).cumsum()]
    rgb = np.empty((len(img),3),np.uint8)
    registered = set(rec.reg_image_ids())
    with (model/"images.bin").open("wb",buffering=2**20) as f:
        f.write(struct.pack("<Q",len(registered)))
        for i in range(len(xy)):
            if i+1 not in registered:
                continue
            image = rec.image(i+1)
            pose = image.cam_from_world()
            q = pose.rotation.quat
            f.write(struct.pack("<i7di",i+1,q[3],*q[:3],*pose.translation,1))
            f.write(image.name.encode()+b"\0")
            s = slice(offsets[i],offsets[i+1])
            rgb[s] = colors[i][kp[s]]
            obs = np.empty(len(kp[s]),dtype=[("pt","<f8",2),("id","<i8")])
            obs["pt"] = xy[i][kp[s]]
            obs["id"] = pid[s]+1
            f.write(struct.pack("<Q",len(obs)))
            f.write(obs)
    # Interleave 51-byte point headers with variable length 8-byte observations.
    length = np.bincount(pid,minlength=len(xyz))
    start = np.cumsum(length)-length
    header = np.empty(len(xyz),dtype=[("id","<u8"),("xyz","<f8",3),("rgb","u1",3),("error","<f8"),("n","<u8")])
    header["id"] = np.arange(1,len(xyz)+1)
    header["xyz"] = xyz
    header["rgb"] = np.rint(np.add.reduceat(rgb[order],start,axis=0)/length[:,None])
    header["error"] = errors
    header["n"] = length
    track = np.column_stack((img+1,np.arange(len(img))-offsets[img]))[order].astype("<u4")
    buf = np.empty(header.nbytes+track.nbytes,dtype=np.uint8)
    hpos = np.arange(len(header))*51+start*8
    tpos = np.arange(len(track))*8+(pid[order]+1)*51
    buf[hpos[:,None]+np.arange(51)] = header.view(np.uint8).reshape(-1,51)
    buf[tpos[:,None]+np.arange(8)] = track.view(np.uint8).reshape(-1,8)
    with (model/"points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q",len(xyz)))
        f.write(buf)
    return float(length.mean()),int(np.diff(offsets).min())
