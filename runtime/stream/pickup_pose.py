"""Fixed offline landmarks, incremental SIFT/PnP and triangulation on the tracking GPU context."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path
from time import perf_counter as now
import sys
import cv2
import numpy as np

from lineage import sources
from instantmap.sfm.online import Session, Config, matrices
from instantmap.sfm.online.session import Clock, ptr, poses
from instantmap.sfm.online.native import map_library
from tracking_review import rigid

lib = map_library()


class AnchorMap:
    def __init__(self, parent, reference):
        _, images = sources(parent)
        with np.load(parent/'trajectory.npz') as t:
            keys, T, K = t['frame_ids'], t['final'], t['intrinsics']
        with np.load(parent/'map.npz') as m:
            xyz = m['xyz']
            self.tracks = m['ids'] if 'ids' in m else None
        # Keep a local neighborhood as well as a uniform sample of the entire
        # trajectory. The offline viewer retains every camera regardless of this cache.
        pivot = keys.tolist().index(reference)
        order = list(range(max(0,pivot-5),min(len(keys),pivot+6)))
        order.extend(np.linspace(0,len(keys)-1,min(224,len(keys)),dtype=int).tolist())
        self.anchors = np.array(list(dict.fromkeys(order)),dtype=int)
        n = len(self.anchors)
        self.n = n
        self.limit = min(1024,4096-len(images))
        self.bound = len(xyz)
        self.base = len(images)
        self.ready = set()
        self.recent = []
        self.steps = 0
        self.last_center = None
        self.radius = np.percentile(np.linalg.norm(xyz-np.median(xyz,axis=0),axis=1),80)
        self.session = s = Session(1280,720,Config(capacity=max(16,n+self.limit),background=0,
                                                     min_pnp=22,angle=1.35),None)
        s.C[:n] = poses(T[self.anchors])
        s.K = np.ascontiguousarray(K,np.float64)
        s.reserve_points(len(xyz))
        s.xyz[:len(xyz)] = xyz
        s.nx = len(xyz)
        self.original = s.xyz[:s.nx]
        def read(i):
            image = cv2.imread(str(images[keys[i]]),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None or image.shape!=(720,1280,3):raise ValueError('Invalid anchor')
            return image
        with ThreadPoolExecutor(5) as pool:
            for i, image in enumerate(pool.map(read,self.anchors)):
                self.extract(i,image)
        for i in range(min(10,n)):
            self.bind(i)

    def extract(self, i, image):
        s = self.session
        xy,rgb = s.front.extract(i,image)
        s.counts[i]=len(xy)
        s.xy[i,:len(xy)],s.rgb[i,:len(xy)] = xy,rgb
        s.ids[i].fill(-1)

    def bind(self, i):
        """Recover associations from the immutable parent on demand.

        Legacy offline archives did not store observation indices. For these,
        match SIFT locations to projected landmarks, then let robust PnP reject
        occlusions and ambiguous associations. Never move a parent camera.
        """
        if i in self.ready or i>=self.n:return
        s=self.session
        self.ready.add(i)
        count=int(s.counts[i])
        if not count:return
        if self.tracks is not None:
            row=self.tracks[self.anchors[i]]
            candidates=np.unique(row[row>=0])
        else:
            candidates=np.arange(self.bound)
        c=s.C[i]
        x=self.original[candidates] @ c[:9].reshape(3,3).T+c[9:]
        ok=x[:,2]>.2
        v=x[ok,:2]/x[ok,2:]
        uv=v*(s.K[0]*(1.+s.K[3]*(v*v).sum(axis=1,keepdims=True)))+s.K[1:3]
        inside=(uv[:,0]>=0)&(uv[:,0]<1280)&(uv[:,1]>=0)&(uv[:,1]<720)
        if not inside.any():return
        pts=uv[inside]
        ids=candidates[ok][inside]
        from scipy.spatial import cKDTree
        distance,idx=cKDTree(s.xy[i,:count]).query(pts,distance_upper_bound=2.5)
        good=np.flatnonzero(np.isfinite(distance))
        # Prefer the closest feature association when multiple points hit one pixel.
        ordered=good[np.argsort(distance[good])]
        _,first=np.unique(idx[ordered],return_index=True)
        selected=ordered[first]
        s.ids[i,idx[selected]]=ids[selected]

    def push(self, image):
        start=now()
        s=self.session
        t=self.n+(self.steps % self.limit)
        if t in self.recent:self.recent.remove(t)
        self.extract(t,image)
        past=np.array(list(range(self.n))+self.recent,np.int32)
        slots=np.column_stack([past,np.full_like(past,t)])
        votes=s.front.counts(slots,k=320)
        rank=past[np.argsort(-votes)]
        # Avoid drifting across the pickup while an old view is still visible.
        # New views supply landmarks as the camera moves beyond old coverage.
        refs=list(dict.fromkeys([*self.recent[-4:],*rank[:10],*rank[rank<self.n][:6]]))
        for i in refs:self.bind(int(i))
        rr=np.asarray(refs,np.int32)
        timer=Clock()
        result=None
        fallback=None
        for k in (3072,6144):
            raw=s.front.packed(np.column_stack([rr,np.full_like(rr,t)]),k)
            result=s.pnp(t,rr,raw,k,timer)
            if result is not None and (k==6144 or np.count_nonzero(result[2]<self.bound)>=22):break
            if k==3072 and result is not None:fallback=(k,raw,result)
        if result is None and fallback is not None:k,raw,result=fallback
        if result is None:return dict(ms=(now()-start)*1000,inliers=0)
        c,j,p,stats=result
        # Resolve conflicts between a recent segment and the fixed map. A
        # long series of near-duplicate views can outvote the original points.
        if np.count_nonzero(p<self.bound)<22:
            old=rr<self.n
            fids,tracks,world,uv=s.associations.collect(rr[old],raw[old],s.ids,s.xyz,s.nx,s.xy[t],k)
            valid=tracks<self.bound
            if valid.sum()>=22:
                fixed=s.pose_solver(world[valid],uv[valid],s.K,1280,720,22)
                if fixed is not None:
                    a,sel,stats0=fixed
                    if len(sel)>=32 and stats0['pnp_med']<=1.8 and stats0['grid']>=4:
                        c,stats=a,stats0
                        j,p=fids[valid][sel],tracks[valid][sel]
        center=-(c[:9].reshape(3,3).T@c[9:])
        anchored=int(np.count_nonzero(p<self.bound))
        if (not rigid(c[None])[0] or len(p)<s.opt.min_pnp or stats['grid']<3
                or not np.isfinite(stats['pnp_med']) or stats['pnp_med']>2.8
                or (self.last_center is not None and anchored<18 and
                    np.linalg.norm(center-self.last_center)>.25*self.radius)):
            return dict(ms=(now()-start)*1000,inliers=0)
        s.C[t]=c
        s.ids[t,j]=p
        start_point=s.nx
        s.reserve_points(s.nx+k)
        end=lib.extend(len(rr),k,s.stride,s.nx,t,
                       *ptr(rr,raw,s.ids,s.xy,s.C,s.K,s.xyz),s.opt.angle)
        if not start_point<=end<=start_point+k:raise RuntimeError('Invalid triangulation')
        s.nx=end
        row=s.ids[t,:k]
        added=np.flatnonzero(row>=start_point)
        xyz=s.xyz[row[added]]
        # Keep the whole geometric map for PnP. Use only nearby, finite seeds in the preview.
        valid=np.isfinite(xyz).all(1)&(np.linalg.norm(xyz-center,axis=1)<6*self.radius)
        self.last_center=center
        self.recent.append(t)
        self.steps+=1
        return dict(pose=matrices(c[None])[0],xyz=xyz[valid].astype(np.float32),
                    rgb=s.rgb[t,added[valid]].copy(),inliers=int(len(p)),anchored=anchored,
                    grid=int(stats['grid']),median_px=float(stats['pnp_med']),ms=(now()-start)*1000)

    def close(self):
        self.session.close()


if __name__=='__main__':
    cv2.setNumThreads(2)
    with Connection(int(sys.argv[1])) as link:
        mapping=AnchorMap(Path(sys.argv[2]),int(sys.argv[3]))
        try:
            link.send('ready')
            while True:
                raw=link.recv_bytes(1200000)
                if not raw:break
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                link.send(mapping.push(image) if image is not None else None)
        except (EOFError,BrokenPipeError):pass
        finally:mapping.close()
