"""Robust short-baseline regularization from pairwise image evidence."""
import numpy as np
def motion(R,i,j,delta,weight,votes):
    # Camera axes projected into the two-dimensional displacement basis.
    u=R[:,0,:2].copy()
    u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-6)
    axes=np.stack([u,np.column_stack((-u[:,1],u[:,0]))],1)
    short=(j-i<=4)&(votes>.6)&((u[i]*u[j]).sum(1)>.95)
    if short.sum()<8:return
    step=np.einsum('nij,nj->ni',axes[i[short]],delta[short])/(j-i)[short,None]
    speed=np.median(step,0)
    length=np.linalg.norm(speed)
    if length<.001:return
    mad=np.linalg.norm(step-speed,axis=1)
    n=len(R)
    same=(u[:-1]*u[1:]).sum(1)>.95
    confidence=np.count_nonzero(mad<.25*length)/max(1,n*4)
    if confidence<.4:return
    # A consistent camera heading alone is not evidence that successive
    # files were captured without a pause. Require matched links across
    # each proposed step, including links spanning several photos.
    near=(j-i<=4)&(votes>0)&((u[i]*u[j]).sum(1)>.95)
    spans=np.bincount(i[near],minlength=n)-np.bincount(j[near],minlength=n)
    first=np.flatnonzero(same & (np.cumsum(spans)[:-1]>0))
    if not len(first):return
    vel=(speed@axes).reshape(-1,2)
    prior=.5*(vel[first]+vel[first+1])
    print('MOTION',speed,confidence,len(first),flush=True)
    return first,prior,np.median(weight[short])*10*confidence

