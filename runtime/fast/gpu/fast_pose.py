"""Same camera grid and five-point samples as sfm.py/direct.py, less data motion."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


_lib = ct.CDLL(str(Path(__file__).with_name('_fast_pose.so')))
_P, _I = ct.c_void_p, ct.c_int
_lib.pose_links.argtypes = [_I]*4 + [_P]*6
_lib.pose_filter_links.argtypes = [_I]*2 + [_P]*5
_lib.pose_filter_obs.argtypes = [_I]*3 + [_P]*6 + [ct.c_double] + [_P]*4


def focal_estimate(edges, w, h):
    """Evaluate the 61 focal candidates on the same top 500 rank-two Fs.

    If singular values are a>=b>=0 and zero, ||E||_F²=a²+b² and
    ||cof(E)||_F²=a²b². This gives b/a without a full SVD. Guard against
    non-rank-two inputs, bad conditioning or ambiguous grid minima.
    """
    fs = np.geomspace(.45, 2., 61)*max(w,h)
    if hasattr(edges,'matrices'):
        F=edges.matrices[np.argsort(-edges.lengths,kind='stable')[:500]]
    else:
        sample = sorted(edges, key=lambda e:-len(e[3]))[:500]
        F = np.stack([e[2] for e in sample])
    K = np.repeat(np.array([[[1.,0,w/2],[0,1.,h/2],[0,0,1]]]),len(fs),axis=0)
    K[:,0,0] = K[:,1,1] = fs
    E = K[:,None].transpose(0,1,3,2) @ F @ K[:,None]
    a,b,c = E[...,0,:], E[...,1,:], E[...,2,:]
    u,v,t = np.cross(b,c), np.cross(c,a), np.cross(a,b)
    dot = lambda a,b: np.einsum('...i,...i->...',a,b)
    norm2 = np.einsum('...ij,...ij->...', E,E)
    cof2 = dot(u,u) + dot(v,v) + dot(t,t)
    with np.errstate(divide='ignore',invalid='ignore'):
        q = cof2/(norm2*norm2)
        gap = 1.-4.*q
        ratio = 2.*np.sqrt(q)/(1.+np.sqrt(np.maximum(0.,gap)))
        # 3 det(E)^2 / ||cof(E)||^2 bounds the smallest squared singular
        # value from above. Fall back where rank/conditioning is uncertain.
        invalid = (~np.isfinite(ratio) | (q < 1.e-14) | (gap < 1.e-10) |
                   (3.*dot(a,u)**2 > 1.e-18*norm2*cof2))
        if invalid.any():
            sv = np.linalg.svd(E[invalid], compute_uv=False)
            ratio[invalid] = sv[:,1]/sv[:,0]
        costs = np.median(1.-ratio,axis=1)
        if not np.isfinite(costs).all() or np.count_nonzero(costs<=costs.min()+1.e-6)>1:
            sv = np.linalg.svd(E,compute_uv=False)
            costs = np.median(1.-sv[:,:,1]/sv[:,:,0],axis=1)
    return float(fs[costs.argmin()])


def links_and_uv(edges, coords, K, args):
    stride,cap = args.features,args.edge_cap
    if hasattr(edges,'capped_links'):
        lengths=np.minimum(edges.lengths,cap)
        ij,links=edges.pairs,edges.capped_links(cap)
    else:
        lengths = np.fromiter((min(len(e[3]),cap) for e in edges),np.int32,len(edges))
        ij = np.asarray([(i,j) for i,j,_,_ in edges],np.int32)
        links = np.concatenate([e[3][:cap] for e in edges],dtype=np.int32)
    offsets = np.empty(len(edges)+1,np.int32)
    offsets[0] = 0
    np.cumsum(lengths,out=offsets[1:])
    links = np.ascontiguousarray(links)
    uv = np.empty((len(links),4),np.float32)
    coords = np.ascontiguousarray(coords,np.float64)
    K = np.ascontiguousarray(K,np.float64)
    if coords.shape!=(len(coords),2) or links.shape!=(int(offsets[-1]),2) or K.shape!=(4,):
        raise ValueError("Invalid links, camera or coordinate layout")
    rc = _lib.pose_links(len(edges),stride,len(coords),len(links),
                         *(a.ctypes.data for a in (offsets,ij,coords,K,links,uv)))
    if rc:raise ValueError(f'Invalid edge {rc}')
    return lengths,offsets,links,uv


def candidates(E, s, edges, uv, offsets, args, *, retry=None):
    """Generate the same two five-point hypotheses per weak edge, in order."""
    import cv2
    n = len(edges)
    small = edges.lengths<100 if hasattr(edges,'lengths') else np.fromiter(
        (len(e[3])<100 for e in edges),np.bool_,n)
    fallback = (s[:,1]<args.spectral*s[:,0]) | small
    if retry is not None:
        # Keep the random sample indexed by the original edge count and ID.
        # The returned candidate array contains only explicitly reopened rows.
        if retry.shape!=(n,) or retry.dtype!=np.bool_ or not retry.any() or (retry&~fallback).any():
            raise ValueError('invalid reopened edge mask')
        fallback=retry
    weak = np.flatnonzero(fallback)
    print("minimal seed count",len(weak),n)
    if not len(weak):
        return np.ascontiguousarray(E,np.float32),np.arange(n+1,dtype=np.int32)
    rng = np.random.default_rng(42)
    if args.stable:
        if hasattr(edges,'pairs'):
            pairs=edges.pairs[weak]
            idx=(pairs[:,0]*4099+pairs[:,1])%65536
        else:
            idx = [(edges[i][0]*4099+edges[i][1])%65536 for i in weak]
        sample = rng.integers(0,1<<24,(65536,2,5),dtype=np.int32)[idx]
    else:
        sample = rng.integers(0,1<<24,(n,2,5))[weak]
    width = (np.diff(offsets)[weak]//5)[:,None,None]
    sample = offsets[weak,None,None] + np.arange(5)*width + sample%width
    pts = uv[sample]
    src = np.ascontiguousarray(pts[...,:2],np.float64)
    dst = np.ascontiguousarray(pts[...,2:],np.float64)
    unit = np.eye(3)
    estimate = cv2.findEssentialMat

    def solve(indices):
        batch = []
        for i in indices:
            a,_ = estimate(src[i,0],dst[i,0],unit,maxIters=1)
            b,_ = estimate(src[i,1],dst[i,1],unit,maxIters=1)
            batch.append((a,b))
        return batch

    # Limit thread creation for small workloads. Keep returned arrays whole,
    # concatenating runs of well-conditioned edges in one operation.
    threads = min(args.threads, max(1,(len(weak)+7)//8))
    with ThreadPoolExecutor(threads) as pool:
        results = [p for chunk in pool.map(solve,np.array_split(np.arange(len(weak)),threads))
                   for p in chunk]
    if retry is not None:
        E=E[weak]
        n=len(weak)
        weak=np.arange(n)
    sizes = np.ones(n,np.int32)
    blocks = []
    start = 0
    for i,(a,b) in zip(weak.tolist(),results):
        if a is None and b is None:continue
        if i>start:blocks.append(E[start:i])
        count = 0
        for mat in (a,b):
            if mat is not None and count<16:
                part = mat.reshape(-1,3,3)[:16-count]
                blocks.append(part)
                count += len(part)
        if not count:
            blocks.append(E[i:i+1])
            count = 1
        sizes[i] = count
        start = i+1
    if start<n:blocks.append(E[start:])
    starts = np.empty(n+1,np.int32)
    starts[0] = 0
    np.cumsum(sizes,out=starts[1:])
    return np.ascontiguousarray(np.concatenate(blocks,dtype=np.float32)),starts


def graph_links(edges,T,R,selected,links,offsets,valid):
    selected = np.asarray(selected,dtype=np.intp)
    if hasattr(edges,'pairs'):i,j=edges.pairs[selected].T
    else:i,j = np.asarray([edges[a][:2] for a in selected],dtype=np.intp).reshape(-1,2).T
    good = np.zeros(len(edges),np.uint8)
    rot = R[j]@R[i].transpose(0,2,1)
    good[selected] = (rot*T[selected,:9].reshape(-1,3,3)).sum(axis=(1,2))>1+2*np.cos(np.deg2rad(10))
    offsets,valid,links = (np.ascontiguousarray(a,np.int32) for a in (offsets,valid,links))
    if offsets.shape!=(len(edges)+1,) or valid.shape!=(len(links),) or links.shape!=(len(links),2):
        raise ValueError('Invalid pose graph layout')
    out = np.empty_like(links)
    count = _lib.pose_filter_links(len(edges),len(links),
                                   *(a.ctypes.data for a in (offsets,good,valid,links,out)))
    if count<0:raise ValueError(f'Invalid graph offsets {count}')
    return out[:count]


def filter_obs(cams,K,X,ids,uv,offsets,threshold):
    cams,K,X,uv = (np.ascontiguousarray(a,np.float64) for a in (cams,K,X,uv))
    ids,offsets = (np.ascontiguousarray(a,np.int32) for a in (ids,offsets))
    if (cams.shape!=(len(cams),12) or K.shape!=(4,) or X.shape!=(len(X),3)
        or ids.shape!=(len(ids),2) or uv.shape!=ids.shape or offsets.shape!=(len(X)+1,)):
        raise ValueError("Invalid observation layout")
    out = [np.empty_like(a) for a in (X,ids,uv,offsets)]
    points = _lib.pose_filter_obs(len(cams),len(X),len(ids),
                                 *(a.ctypes.data for a in (cams,K,X,ids,uv,offsets)),
                                 threshold,*(a.ctypes.data for a in out))
    if points<0:raise ValueError(f'Invalid observation indexing {points}')
    count = int(out[3][points])
    if count<30:raise RuntimeError("Insufficient tracks after filtering")
    return out[0][:points],out[1][:count],out[2][:count],out[3][:points+1]


def _check():
    """Compare to the v4 expressions with no dataset or GPU dependency."""
    from types import SimpleNamespace
    rng = np.random.default_rng(587)
    args = SimpleNamespace(features=256,edge_cap=128,threads=4,spectral=.97)
    w,h = 1537,1021
    F = rng.normal(size=(72,3,2))@rng.normal(size=(72,2,3))
    F /= np.outer([w,h,1],[w,h,1])
    edges = [(i%8,i%8+8,m,rng.integers(0,args.features,(int(rng.integers(16,250)),2),
                                      dtype=np.uint32)) for i,m in enumerate(F)]
    fs = np.geomspace(.45,2.,61)*w
    cams = np.repeat(np.array([[[1.,0,w/2],[0,1.,h/2],[0,0,1]]]),len(fs),axis=0)
    cams[:,0,0] = cams[:,1,1] = fs
    Es = cams[:,None].transpose(0,1,3,2)@F@cams[:,None]
    sv = np.linalg.svd(Es,compute_uv=False)
    assert focal_estimate(edges,w,h)==fs[np.median(1-sv[:,:,1]/sv[:,:,0],axis=1).argmin()]
    coords = rng.random((16*args.features,2))*[w,h]
    K = np.array([903.,w/2,h/2,-.01])
    lengths,off,links,uv = links_and_uv(edges,coords,K,args)
    original = np.concatenate([a[:args.edge_cap]+np.array([i,j],np.uint32)*args.features
                               for i,j,_,a in edges]).astype(np.int32)
    np.testing.assert_array_equal(links,original)
    np.testing.assert_array_equal(uv,((coords[links]-K[1:3])/K[0]).reshape(-1,4).astype(np.float32))
    valid = rng.integers(0,2,len(links),dtype=np.int32)
    R = np.repeat(np.eye(3)[None],16,axis=0)
    T = np.zeros((len(edges),12))
    T[::2,:9] = np.eye(3).ravel()
    selected = np.arange(0,len(edges),3)
    expected = (valid!=0)&np.repeat(np.arange(len(edges))%6==0,lengths)
    np.testing.assert_array_equal(graph_links(edges,T,R,selected,links,off,valid),links[expected])
    X = rng.normal(size=(200,3))
    X[:,2] += 6.
    offsets = np.arange(0,8*(len(X)+1),8,dtype=np.int32)
    ids = np.column_stack((np.tile(np.arange(8),len(X)),np.repeat(np.arange(len(X)),8))).astype(np.int32)
    poses = np.column_stack((R.reshape(-1,9),rng.normal(size=(16,3))*.1))
    v = X[ids[:,1]] + poses[ids[:,0],9:]
    q = v[:,:2]/v[:,2:]
    obs = q*(K[0]*(1.+K[3]*(q*q).sum(1,keepdims=True)))+K[1:3]
    obs += rng.normal(size=obs.shape)*2.
    keep = np.sum((q*(K[0]*(1.+K[3]*(q*q).sum(1,keepdims=True)))+K[1:3]-obs)**2,axis=1)<9.
    counts = np.add.reduceat(keep,offsets[:-1])
    good = counts>=3
    keep &= good[ids[:,1]]
    new = ids[keep]
    new[:,1] = (np.cumsum(good)-1)[new[:,1]]
    result = filter_obs(poses,K,X,ids,obs,offsets,3.)
    for x,y in zip(result,(X[good],new,obs[keep],np.r_[0,np.cumsum(counts[good])])):
        np.testing.assert_array_equal(x,y)
    print('Focal search, bearing gather, graph filter and observation checks passed')
    import cv2
    E = Es[35]
    s = sv[35].copy()
    s[::2,1] = s[::2,0]
    for args.stable in (True,False):
        data,starts = candidates(E,s,edges,uv,off,args)
        gen = np.random.default_rng(42)
        if args.stable:
            idx = np.array([(i*4099+j)%65536 for i,j,_,_ in edges])
            sample = gen.integers(0,1<<24,(65536,2,5),dtype=np.int32)[idx]
        else:
            sample = gen.integers(0,1<<24,(len(edges),2,5))
        width = (np.diff(off)//5)[:,None,None]
        points = uv[off[:-1,None,None]+np.arange(5)*width+sample%width].astype(np.float64)
        for i,edge in enumerate(edges):
            out = []
            if s[i,1]<args.spectral*s[i,0] or len(edge[3])<100:
                for p in points[i]:
                    mat,_ = cv2.findEssentialMat(p[:,:2],p[:,2:],np.eye(3),maxIters=1)
                    if mat is not None:out.extend(mat.reshape(-1,3,3))
            ref = np.stack(out[:16]) if out else E[i:i+1]
            np.testing.assert_array_equal(data[starts[i]:starts[i+1]],ref.astype(np.float32))
    print('OpenCV five-point candidate checks passed')


def normalized(xy,coords,w,h):
    rows=[np.ascontiguousarray(x,np.float64) for x in xy]
    sizes=np.array([len(x) for x in rows],np.int32)
    pointers=np.array([x.ctypes.data for x in rows],np.uintp)
    if any(x.shape!=(len(x),2) for x in rows) or sizes.max()>coords.shape[1]:
        raise ValueError('Invalid keypoint layout')
    _lib.normalize_pixels.argtypes=[_I,_I,_P,_P,_I,_I,_P]
    _lib.normalize_pixels.restype=None
    _lib.normalize_pixels(len(rows),coords.shape[1],pointers.ctypes.data,
                          sizes.ctypes.data,w,h,coords.ctypes.data)


def edges(result,lengths,valid,pairs,matrices):
    offsets=np.empty(len(lengths)+1,np.int32)
    if lengths.min()<0 or lengths.max()>result.shape[1]:raise ValueError('Invalid match counts')
    matches=np.empty((int(lengths.sum()),2),np.uint32)
    _lib.unroll_inliers.argtypes=[_I,_I,_P,_P,_P,_P]
    if _lib.unroll_inliers(*result.shape,*(a.ctypes.data for a in (result,lengths,offsets,matches)))<0:
        raise RuntimeError('Invalid geometric inliers')
    idx=valid.tolist()
    ranges=offsets.tolist()
    return [(int(pairs[i,0]),int(pairs[i,1]),m,matches[ranges[i]:ranges[i+1]])
            for i,m in zip(idx,matrices) if ranges[i+1]-ranges[i]>=16]


if __name__=='__main__':
    _check()
