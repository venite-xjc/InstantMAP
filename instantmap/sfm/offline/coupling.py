"""Plan the sizes of successive camera problems with one graph derivative."""
import ctypes as ct
import numpy as np
from functools import lru_cache
I,P=ct.c_int,ct.c_void_p
@lru_cache(None)
def lib():
    import pipeline
    import native_lib
    a=native_lib.library('_coupling')
    a.clique.argtypes=[I]*3+[P]*5
    a.pick.argtypes=[I]*4+[P]*4
    a.copy_prefix.argtypes=[I]+[P]*4
    a.copy_prefix.restype=None
    return a
def ptr(*arrays):return tuple(a.ctypes.data if a is not None else None for a in arrays)

def metric(L):
    # Ground one coordinate. Adding a constant to the inverse's gauge
    # does not affect squared distances. Use exact componentwise inverses
    # if the provisional operator is disconnected.
    n=len(L)
    try:
        G=np.zeros_like(L)
        G[1:,1:]=np.linalg.inv(L[1:,1:])
        if np.max(abs(G))*np.max(abs(L))>1.e12:raise np.linalg.LinAlgError()
    except np.linalg.LinAlgError:
        G=np.linalg.pinv(L,hermitian=True)
    d=G.diagonal()
    return np.maximum(d[:,None]+d[None,:]-G-G.T,0.)

def resistance(n,pairs,w):
    i,j=pairs.T
    L=np.zeros((n,n),float)
    L[i,j]=-w
    L[j,i]=-w
    np.fill_diagonal(L,-L.sum(1))
    return metric(L)[i,j]

def propose(base, stats):
    """Preserve the native adaptive feature budget, spend extra pairs on graph bridges."""
    def choose(pairs,counts,n,a):
        # Sets the overlap-dependent feature, neighbor and track limits.
        old=base(pairs,counts,n,a)
        i,j=pairs.T
        W=counts.astype(float)**2
        M=np.full((n,n),-1.)
        M[i,j]=M[j,i]=W
        take=np.zeros_like(M,dtype=bool)
        top=np.argsort(-M,kind='stable')[:,:min(a.neighbors,n-1)]
        take[np.arange(n)[:,None],top]=True
        keep=take[i,j]|take[j,i]|(j-i<=a.adjacent)
        backbone=int(keep.sum())
        left=max(0,int(old.sum())-backbone)
        if left:
            # Ground weak components at the typical edge conductance.
            S=np.zeros_like(M)
            S[i[keep],j[keep]]=S[j[keep],i[keep]]=W[keep]
            ground=max(1.,float(np.median(W[keep])))
            D=metric(np.diag(S.sum(1)+ground)-S)
            idx=np.flatnonzero(~keep)
            rank=W[idx]*D[i[idx],j[idx]]
            keep[idx[np.argsort(-rank,kind='stable')[:left]]]=True
            stats['ground']=ground
        stats.update(original_pairs=int(old.sum()),common_pairs=int((keep&old).sum()),
                     backbone=backbone,extra_pairs=left)
        return keep
    return choose

def distribute(sizes,budget,mass,floor=24):
    # Concave allocation max sum_e mass_e log r_e with box constraints.
    sizes=np.asarray(sizes,dtype=np.int64)
    low=np.minimum(sizes,floor)
    if not low.sum()<=budget<=sizes.sum():raise ValueError("Ray budget outside available bounds")
    if budget==sizes.sum():return sizes.astype(np.int32)
    w=np.maximum(mass,1.e-15)
    lo,hi=0.,float(np.max(sizes/w))
    for _ in range(55):
        mid=(lo+hi)*.5
        h=np.clip(w*mid,low,sizes)
        if h.sum()>budget:hi=mid
        else:lo=mid
    x=np.clip(w*lo,low,sizes)
    r=np.floor(x).astype(np.int32)
    rem=int(budget-r.sum())
    ids=np.flatnonzero(r<sizes)
    order=ids[np.argsort((r-x)[ids],kind='stable')]
    r[order[:rem]]+=1
    assert int(r.sum())==budget and (r<=sizes).all() and (r>=low).all()
    return r

def thin(n,E,a,stats):
    """Redistribute the capped observation count without deleting the full graph."""
    import geometry9
    w=E.lengths.astype(float)
    cap=np.minimum(E.lengths,a.edge_cap)
    leverage=w*resistance(n,E.pairs,w)
    size=distribute(E.lengths,int(cap.sum()),leverage)
    stats['pair_trace']=float(leverage.sum())
    off=np.empty(len(E)+1,np.int32)
    off[0]=0;np.cumsum(size,out=off[1:])
    M=np.empty((off[-1],2),E.matches.dtype)
    if not (E.matches.flags.c_contiguous and E.matches.itemsize==4 and E.offsets.dtype==np.int32
            and E.offsets.flags.c_contiguous and E.offsets.shape==off.shape and E.matches.shape==(int(E.offsets[-1]),2)):
        raise ValueError("Invalid packed match layout")
    lib().copy_prefix(len(E),*ptr(E.offsets,off,E.matches,M))
    stats.update(raw_rays=len(E.matches),ray_budget=int(cap.sum()),pose_rays=len(M),
                 redistributed=int(np.maximum(size-cap,0).sum()))
    return geometry9.Edges(E.pairs,off,M,E.matrices,E.width)

def hyperedges(n,k,off,feat):
    if not (feat.dtype==off.dtype==np.int32 and feat.flags.c_contiguous and off.flags.c_contiguous):
        raise ValueError('Invalid packed track layout')
    m=len(off)-1
    L=np.zeros((n,n))
    r=np.zeros(m)
    if lib().clique(n,m,k,*ptr(off,feat,L,None,None)):raise ValueError('bad track incidences')
    D=metric(L)
    if lib().clique(n,m,k,*ptr(off,feat,None,D,r)):raise ValueError('bad track leverage')
    return r,L

def tracks(links,n,a,base,stats):
    """Prefer tracks constraining weak camera directions, with a quota per view."""
    from copy import copy
    cfg=copy(a)
    cfg.tracks=a.features
    off,feat=base(links,n,cfg)
    m=len(off)-1
    lengths=np.diff(off)
    score,_=hyperedges(n,a.features,off,feat)
    stats.update(track_trace=float(score.sum()),n_landmarks=m)
    order=np.argsort(-score,kind='stable').astype(np.int32)
    chosen=np.empty(m,np.int32)
    take=lib().pick(n,m,a.features,a.tracks,*ptr(off,feat,order,chosen))
    if take<=0:raise RuntimeError('No coupling tracks')
    idx=np.sort(chosen[:take])
    stats.update(pool_obs=len(feat),pool_tracks=m,solved_tracks=take,solved_obs=int(lengths[idx].sum()),
                 pool_blocks=int(lengths.astype('int64')@lengths),solved_blocks=int(lengths[idx].astype('int64')@lengths[idx]))
    starts=np.r_[np.int32(0),np.cumsum(lengths[idx],dtype=np.int32)]
    ids=np.arange(starts[-1])+np.repeat(off[idx]-starts[:-1],lengths[idx])
    return starts,feat[ids]

