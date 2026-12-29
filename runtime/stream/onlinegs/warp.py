"""Interpolate a committed BA update in camera space, before the next train call."""
from pathlib import Path
import ctypes as ct
import numpy as np
import torch

_native=ct.CDLL(str(Path(__file__).with_name('_warp.so')))
_native.transport.argtypes=[ct.c_int]*2+[ct.c_float]*5+[ct.c_void_p]*4
_native.transport.restype=ct.c_int

def rotations(R):
    # Local corrections are small. Keep quaternion signs in a common hemisphere.
    q=np.empty((len(R),4))
    q[:,0]=np.sqrt(np.maximum(1.e-12,1+np.trace(R,axis1=1,axis2=2)))*.5
    q[:,1:]=np.stack([R[:,2,1]-R[:,1,2],R[:,0,2]-R[:,2,0],R[:,1,0]-R[:,0,1]],axis=1)/(4*q[:,:1])
    return q/np.linalg.norm(q,axis=1)[:,None]

def centers(poses,R):
    return -np.einsum('nji,nj->ni',R,poses[:,9:])

def depth_scale(s,old,new,prev,scale):
    # Sample shared tracks. Ignore newly triangulated points, negative depth,
    # and tracks whose relative depth changes too much for a local scale fit.
    ids=s.ids[np.asarray(s.reg[:len(old)]),::16]
    good=(ids>=0)&(ids<len(prev))
    jj=np.where(good,ids,0)
    z0=np.einsum('nj,nkj->nk',old[:,6:9],prev[jj])+old[:,11,None]
    z1=np.einsum('nj,nkj->nk',new[:,6:9],s.xyz[jj])+new[:,11,None]
    r=z1/np.maximum(z0,1.e-8)
    good &= (z0>1.e-5)&(r>scale*.72)&(r<scale*1.38)
    v=np.where(good,r,np.inf)
    m=good.sum(axis=1)
    v.sort(axis=1)
    return np.where(m>=8,v[np.arange(len(old)),m//2],scale)

@torch.no_grad()
def warp(gs,s,old,new,old_K,prev,global_motion):
    n=len(old)
    R,basis,translation=global_motion
    units=gs.sink.world_scale
    k=s.K
    A,B=old[:,:9].reshape(n,3,3),new[:,:9].reshape(n,3,3)
    table=np.zeros((n+1,32),np.float32)
    table[:n,:9]=old[:,:9]
    table[:n,9:12]=centers(old,A)*units
    table[:n,12:21]=new[:,:9]
    table[:n,21:24]=centers(new,B)*units
    table[:n,24:28]=rotations(B.transpose(0,2,1)@A)
    table[:n,28]=depth_scale(s,old,new,prev,basis)
    table[n,:9]=R.ravel()
    table[n,21:24]=translation*units
    table[n,24:28]=rotations(R[None])[0]
    table[n,28]=basis
    p=gs.g.gaussian_parameters
    x=p.xyz.float().contiguous()
    assert x.shape[1]==3 and p.rotation.shape==(len(x),4) and p.scaling.shape==(len(x),3)
    views=torch.as_tensor(table,device=x.device)
    out=torch.empty((len(x),8),device=x.device,dtype=torch.float32)
    rc=_native.transport(len(x),n,old_K[0]*2/gs.sink.width,old_K[0]*2/gs.sink.height,
        old_K[0]/k[0],old_K[3],k[3],views.data_ptr(),x.data_ptr(),out.data_ptr(),
        torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(f'Gaussian warp kernel failed with {rc}')
    p.xyz.copy_(out[:,:3])
    p.scaling.add_(out[:,3:4])
    a,b=out[:,4:5],out[:,5:]
    c,d=p.rotation[:,:1].float(),p.rotation[:,1:].float()
    q=torch.cat([a*c-(b*d).sum(1,keepdim=True),a*d+c*b+torch.linalg.cross(b,d)],1)
    p.rotation.copy_(q)
    return basis
