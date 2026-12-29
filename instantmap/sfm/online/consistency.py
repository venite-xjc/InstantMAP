"""Refit a frozen prefix in the background. Only the map owner publishes it."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import alignment, repair
from .native import map_library, sampson_rejections
from .session import matrices, poses, ptr


def _labels(n, pairs):
    # A singular grounded Laplacian must not silently pass the consistency test.
    component = np.arange(n)
    i, j = pairs.T
    while True:
        old = component.copy()
        np.minimum.at(component, i, old[j])
        np.minimum.at(component, j, old[i])
        component = component[component]
        if np.array_equal(component, old):
            return component


def spectral_loss(n, pairs, weights, rejected):
    """Maximum fraction of support lost along any inter-camera motion."""
    if _labels(n, pairs).any():
        raise ValueError("Disconnected audit graph")
    i, j = pairs.T

    def laplacian(mass):
        L = np.zeros((n,n))
        np.add.at(L, (i,j), -mass)
        np.add.at(L, (j,i), -mass)
        np.fill_diagonal(L, -L.sum(1))
        return L

    total = laplacian(weights.astype(float))
    missing = laplacian(rejected.astype(float))
    node = np.max(missing.diagonal()/total.diagonal())
    # Ground one vertex and reduce the generalized eigenproblem to a symmetric one.
    R = np.linalg.cholesky(total[1:,1:])
    Y = np.linalg.solve(R, missing[1:,1:])
    A = np.linalg.solve(R, Y.T)
    peak = np.linalg.eigvalsh((A+A.T)*.5)[-1]
    if not np.isfinite(peak) or peak > 1+1e-6 or peak < node-1e-6:
        raise ValueError("Unstable signed graph")
    return dict(peak=float(np.clip(peak,0.,1.)), node=float(node),
                avg=float(rejected.sum()/weights.sum()))


def _bridge(s, a, pairs, counts, keep, edges, event):
    """Spend wider matching only between weakly connected groups."""
    from geometry9 import Edges
    n = len(s.names)
    groups = _labels(n, edges.pairs[edges.lengths >= 80])
    # A few weak individual views can be peeled by supported_core. What
    # needs extra evidence here is two independently tracked segments.
    if np.count_nonzero(np.bincount(groups) >= max(4,n//20)) < 2 or len(s.reg)*3<2*n:
        return edges
    i, j = pairs.T
    cross = np.flatnonzero(groups[i] != groups[j])
    best = cross[np.argsort(-counts[cross], kind="stable")[:3*n]]
    a.features = s.stride
    xy = [s.xy[i, :s.counts[i]] for i in range(n)]
    raw = s.front.audit(pairs[best], a.features, a.ratio)
    wide = s.solver.verify(xy, pairs[best], raw, s.w, s.h, a)
    # Replace the weak links as a group. Never count a pair twice.
    i, j = edges.pairs.T
    same = groups[i] == groups[j]
    sizes = np.r_[edges.lengths[same], wide.lengths]
    combined = np.vstack((edges.pairs[same], wide.pairs))
    if _labels(n,combined).any():
        a.features = edges.width
        return edges
    keep[best] = True
    event.update(bridge_pairs=len(best), bridge_edges=len(wide))
    return Edges(combined,
                 np.r_[np.int32(0), sizes.cumsum(dtype=np.int32)],
                 np.vstack((edges.matches[np.repeat(same, edges.lengths)], wide.matches)),
                 np.vstack((edges.matrices[same], wide.matrices)), a.features)


class MatchCache:
    """Keep only the previous audit's raw rows. RANSAC still sees the full ordering."""
    def __init__(self):
        self.votes = np.empty((0,0),np.int32)
        self.rows = None

    def counts(self,s,pairs,k):
        n = len(s.names)
        m = len(self.votes)
        votes = np.empty((n,n),np.int32)
        votes[:m,:m] = self.votes
        new = pairs[pairs[:,1]>=m]
        votes[tuple(new.T)] = s.front.audit(new,k,.84,coarse=True)
        self.votes = votes
        return votes[tuple(pairs.T)]

    def match(self,s,pairs,k,ratio):
        keys = pairs[:,0]*s.opt_capacity + pairs[:,1]
        out = np.empty((len(pairs),k),np.int32)
        missing = np.ones(len(pairs),bool)
        if self.rows is not None and self.rows[0] == (k,ratio):
            _,prior,raw = self.rows
            _,i,j = np.intersect1d(keys,prior,assume_unique=True,return_indices=True)
            out[i] = raw[j]
            missing[i] = False
        out[missing] = s.front.audit(pairs[missing],k,ratio)
        out.flags.writeable = False
        self.rows = ((k,ratio),keys,out) if out.nbytes<=128<<20 else None
        return out


def _graph(s, event):
    from pipeline import select_pairs
    from ..offline import coupling
    n = len(s.names)
    a = s.solver.config()
    pairs = np.column_stack(np.triu_indices(n, 1)).astype(np.int32)
    counts = s.cache.counts(s,pairs,a.coarse)
    keep = coupling.propose(select_pairs, {})(pairs, counts, n, a)
    while True:
        xy = [s.xy[i,:min(s.counts[i],a.features)] for i in range(n)]
        raw = s.cache.match(s,pairs[keep],a.features,a.ratio)
        edges = s.solver.verify(xy, pairs[keep], raw, s.w, s.h, a)
        del raw
        if a.features < s.stride:
            edges = _bridge(s, a, pairs, counts, keep, edges, event)
            if a.features == s.stride:
                xy = [s.xy[i,:s.counts[i]] for i in range(n)]
        if len(edges)<n-1 or _labels(n,edges.pairs).any():
            raise ValueError("Disconnected audit graph")
        info = {}
        f = s.solver.focal10.focal_estimate(edges, s.w, s.h, info)
        if not info['weak'] or a.features == s.stride:
            break
        a.features = s.stride
    if info['weak']:
        a.minimal = False
    a.weighted = True
    event.update(pairs=len(edges),matches=len(edges.matches),width=a.features)
    free = np.flatnonzero(~keep & (counts>=3))
    held = free[np.argsort(-counts[free],kind='stable')[:n]]
    return a,xy,edges,f,pairs[held]


def _complete(s, edges, P, K, ids, X):
    """Add parallax-checked two-view tracks only to weak, already anchored views."""
    support = np.count_nonzero(ids>=0,axis=1)
    weak = np.flatnonzero((support>=6)&(support<18))
    if not len(weak) or len(weak)>32:
        return X
    C = poses(P)
    k = ids.shape[1]
    xy = np.ascontiguousarray(s.xy[:,:k])
    points = np.empty((len(X)+k*len(weak),3))
    points[:len(X)] = X
    count = len(X)
    i,j = edges.pairs.T
    for frame in weak:
        seen = np.flatnonzero((i==frame)|(j==frame))
        refs = i[seen]+j[seen]-frame
        good = np.flatnonzero(support[refs]>=6)
        order = good[np.argsort(-edges.lengths[seen[good]])[:12]]
        ref = np.asarray(refs[order],np.int32)
        if len(ref)<2 or not np.any(support[ref]>=18):
            continue
        pairs = np.column_stack((ref,np.full_like(ref,frame)))
        raw = s.front.audit(pairs,k,.85)
        end = map_library().extend(len(ref),k,k,count,int(frame),
                *ptr(ref,raw,ids,xy,C,K,points),s.angle)
        if not count<=end<=count+k:
            raise ValueError('Invalid weak-camera triangulation')
        count = end
    return points[:count]


def _solve(s, a, xy, edges, f):
    from pipeline import pc
    cam = pc.Camera.create_from_model_name(1,'SIMPLE_RADIAL',f,s.w,s.h)
    cam.has_prior_focal_length = True
    files = [Path(q) for q in s.names]
    with ThreadPoolExecutor(1) as pool:
        full = s.solver.tri9.FullTracks(pool,len(files),edges,a)
        rec = s.solver.solve(files,xy,edges,cam,a,full,lambda _:None,{},streaming=True)
    ids, xyz, _ = full.solve(rec,a)
    P = np.stack([rec.image(i+1).cam_from_world().matrix() for i in range(len(files))])
    K = rec.camera(1).params.copy()
    return P,K,ids,_complete(s,edges,P,K,ids,xyz)


def _holdout(s, a, xy, pairs, K, P, event):
    """Only score pairs not used to solve this proposal, if available."""
    if not len(pairs):
        return
    raw = s.front.audit(pairs,a.features,a.ratio)
    E = s.solver.verify(xy,pairs,raw,s.w,s.h,a)
    event['held_pairs'] = len(E)
    if not len(E):
        return
    post = sampson_rejections(E,xy,K,P,a.max_error)/E.lengths
    event['held_loss'] = float(post.mean())
    if len(E)>=8 and post.mean()>.5:
        raise ValueError("Insufficient held pair support")
    known = np.isfinite(s.C[:len(P),0])
    shared = known[E.pairs].all(1)
    if shared.sum()>=8:
        prior = P.copy()
        prior[known] = matrices(s.C[:len(P)][known])
        pre = sampson_rejections(E,xy,s.K,prior,a.max_error)/E.lengths
        event.update(held_before=float(pre[shared].mean()),held_after=float(post[shared].mean()))
        if event['held_after'] > event['held_before']+.02:
            raise ValueError("Held pairs lost support")


def _align(s, P, X):
    """Map candidate world coordinates to the previous publication's gauge."""
    if len(s.reg)<3:
        return poses(P), X
    c = poses(P)
    A,B = repair.centers(c[s.reg]),repair.centers(s.C[s.reg])
    scale,R,t,witnessed = alignment._similarity(A,B)
    if not witnessed:
        # Camera centers alone cannot fix roll on a straight trajectory.
        # Use the average relative orientation, then fit only size and origin.
        prior = s.C[s.reg,:9].reshape(-1,3,3)
        U,_,V = np.linalg.svd((prior.transpose(0,2,1)@P[s.reg,:,:3]).sum(0))
        U[:,2] *= np.sign(np.linalg.det(U@V))
        R = U@V
        src = (A-A.mean(0))@R.T
        scale = (src*(B-B.mean(0))).sum()/max(1.e-15,(src*src).sum())
        t = B.mean(0) - scale*(R@A.mean(0))
    if not np.isfinite(scale) or not .001<=scale<=1000.:
        raise ValueError("Undefined prefix scale")
    return alignment._pose(c,scale,R,t), scale*(X@R.T)+t


def transfer(old_ids, nx, ids, X):
    """Preserve persistent landmark identities by mutual track support.

    Only two or more shared feature observations can transfer an ID. An
    ambiguous split or merge never recycles a published ID for another track.
    """
    shared = (old_ids>=0)&(ids>=0)
    key = ids[shared].astype(np.int64)*max(nx,1) + old_ids[shared]
    key, votes = np.unique(key,return_counts=True)
    new,old = np.divmod(key,max(nx,1))
    def winners(index, count):
        high = np.zeros(count,np.int32)
        np.maximum.at(high,index,votes)
        maximal = votes==high[index]
        ties = np.bincount(index[maximal],minlength=count)
        return maximal & (ties[index]==1)
    take = (votes>=2)&winners(new,len(X))&winners(old,nx)
    remap = np.full(len(X)+1,-1,np.int32)
    remap[new[take]] = old[take]
    fresh = np.flatnonzero(remap[:-1]<0)
    remap[fresh] = nx+np.arange(len(fresh))
    return remap[ids], remap[:-1], nx+len(fresh)


def supported_core(ids, m, registered, seed, event, degree=18):
    """Peel weak observations, keeping one component with all published cameras."""
    n = len(ids)
    row,col = np.nonzero(ids>=0)
    point = ids[row,col].astype(np.int64)
    # Duplicate features within one camera confer only one vote per track.
    _,slot = np.unique(row*m+point,return_index=True)
    i,j = row[slot],point[slot]
    keep = np.ones(n,bool)
    while True:
        good = np.bincount(j[keep[i]],minlength=m)>=2
        active = keep[i]&good[j]
        updated = keep & (np.bincount(i[active],minlength=n)>=degree)
        if np.array_equal(updated,keep):
            break
        keep = updated
    a,b = i[active],j[active]
    label = np.arange(n)
    while True:
        owner = np.full(m,n)
        np.minimum.at(owner,b,label[a])
        old = label.copy()
        np.minimum.at(label,a,owner[b])
        label = label[label]
        if np.array_equal(label,old):
            break
    sizes = np.bincount(label[keep],minlength=n)
    target = label[registered[0]] if len(registered) else np.argmax(sizes)
    keep &= label==target
    event.update(retained=int(keep.sum()),excluded_old=int((~keep[registered]).sum()))
    if event['excluded_old'] or keep.sum()<seed or keep.sum()<=len(registered):
        raise ValueError("No supported component extending the published map")
    select = keep[i]&good[j]
    take = np.bincount(j[select],minlength=m)>=2
    remap = take.cumsum()-1
    compact = np.full_like(ids,-1)
    ix = slot[select]
    compact[row[ix],col[ix]] = remap[point[ix]]
    event.update(deferred=np.flatnonzero(~keep).tolist(),
                 retained_min_obs=int((compact[keep]>=0).sum(1).min()))
    return keep,compact,take


def _continue(s, C, ids, X, indices, tail, event):
    """Carry observations made during the solve into the corrected coordinate frame."""
    n, k = ids.shape
    anchor = next(i for i in reversed(s.reg) if i<n)
    prev, cur = s.C[anchor], C[anchor]
    # Use depths of common features to retain scale even during pure rotation.
    a, b = s.ids[anchor,:k], ids[anchor]
    good = (a>=0) & (b>=0)
    u = s.xyz[a[good]] @ prev[6:9] + prev[11]
    v = X[b[good]] @ cur[6:9] + cur[11]
    valid = (u>1e-9) & (v>1e-9)
    scale = float(np.median(v[valid]/u[valid])) if valid.sum()>=8 else 1.
    if not .001<=scale<=1000.:
        raise ValueError("Invalid overlap scale")
    R = cur[:9].reshape(3,3).T @ prev[:9].reshape(3,3)
    offset = alignment._center(cur) - scale * (R @ alignment._center(prev))
    poses = alignment._pose(s.C[tail],scale,R,offset)
    # Tracks transferred to the new graph already have corrected positions.
    # Move only tracks observed by the suffix but absent from that graph.
    # A late loop can change the scale on the two sides of the boundary
    # differently. Fit the transform to shared *visible* landmarks, keeping
    # the last camera as the anchor in case the overlap is too small.
    shared = indices<s.nx
    used = np.zeros(s.nx+1,bool)
    used[s.ids[tail]] = True
    shared[shared] = used[indices[shared]]
    if shared.sum()>=30:
        source,target = s.xyz[indices[shared]], X[shared]
        for _ in range(3):
            residual = np.linalg.norm(scale*(source@R.T)+offset-target,axis=1)
            inlier = residual<=max(1e-10,2*np.median(residual))
            if inlier.sum()<20:break
            q,A,b,ok = alignment._similarity(source[inlier],target[inlier])
            if not ok or not .5*scale<q<2*scale:break
            score = np.linalg.norm(q*(source@A.T)+b-target,axis=1)
            if np.median(score)>=np.median(residual):break
            scale,R,offset = float(q),A,b
        poses = alignment._pose(s.C[tail],scale,R,offset)
    used[indices[shared]] = False
    old = np.flatnonzero(used[:-1])
    points = scale*(s.xyz[old] @ R.T)+offset
    if not np.isfinite(poses).all() or not np.isfinite(points).all():
        raise ValueError("Invalid suffix geometry")
    event.update(tail_frames=len(tail),tail_scale=scale)
    return poses,old,points


def _apply(s, proposal, event):
    P,K,ids,X = proposal
    n,k = ids.shape
    old = s.reg
    prefix = [i for i in old if i<n]
    if not np.isfinite(P[prefix]).all():
        raise ValueError("Cannot drop a published view")
    overlap = SimpleNamespace(reg=prefix,C=s.C)
    C,X = _align(overlap,P,X)
    if not np.isfinite(X).all() or not np.isfinite(C[np.isfinite(P[:,0,0])]).all():
        raise ValueError("Non-finite aligned geometry")
    tail = old[len(prefix):]
    registered = np.flatnonzero(np.isfinite(C[:,0])).tolist() + tail
    if s.persistent_ids or tail:
        mapped, indices, nx = transfer(s.ids[:n,:k],s.nx,ids,X)
    else:
        mapped,indices,nx = ids,slice(None,len(X)),len(X)
    if nx>len(s.names)*s.stride:
        raise ValueError("Prefix exceeds session point capacity")
    if tail:
        suffix,pts,xyz = _continue(s,C,ids,X,indices,tail,event)
    s.reserve_points(nx)
    event.update(accepted=True,repaired=len(registered)-len(old),points=nx)
    before = s.C[old]
    if len(old)<len(registered) and s.persistent_ids:
        known = set(old)
        s._published = s.publication + [i for i in registered if i not in known]
    if tail:
        s.C[tail] = suffix
        s.xyz[pts] = xyz
    s.xyz[indices] = X
    s.nx = nx
    s.ids[:n] = -1
    s.ids[:n,:k] = mapped
    s.K = K
    s.C[:n] = C
    s.reg = registered
    s.keys = s.reg.copy()
    s.joins.clear()
    s.last_health = s.last_global = s.recovered_at = len(registered)
    if tail:
        s.last_global -= s.opt.refine_every
    s.revisit_check = 0
    s.last_loop = -100
    s.pending_loop = False
    s.recovery_candidate = s.loop_candidate = None
    repair.record(s.corrections,old,before,s.C[old],dict(event,mode='repair',source='prefix'))


def _fit(s, final):
    """Never write to the live state, including its event list."""
    n = len(s.names)
    start = perf_counter()
    event = dict(mode='prefix',snapshot_frame=n-1,frame=n,
                 final=final,registered_before=len(s.reg),accepted=False,reason='')
    try:
        a,xy,E,f,held = _graph(s,event)
        full = len(s.reg)==n
        if full:
            rejected = sampson_rejections(E,xy,s.K,matrices(s.C[:n]),a.max_error)
            score = spectral_loss(n,E.pairs,E.lengths,rejected)
            event.update(lost=score['peak'],raw_lost=score['avg'],node=score['node'])
            if score['peak']<=.5:
                event['reason'] = 'consistent'
                return event,None
        P,K,ids,X = _solve(s,a,xy,E,f)
        event['min_obs'] = int((ids>=0).sum(1).min())
        if (ids.shape!=(n,a.features) or ids.min() < -1 or ids.max()>=len(X)
                or (full and event['min_obs']<18)
                or not np.isfinite(K).all() or K[0]<=0 or abs(K[3])>=.35
                or (s.persistent_ids and s.K is not None and abs(K[0]/s.K[0]-1)>.15)):
            raise ValueError("Insufficient prefix support or invalid calibration")
        keep = np.ones(n,bool)
        if event['min_obs']<18:
            keep,ids,take = supported_core(ids,len(X),s.reg,s.seed,event)
            X = X[take]
            if len(held):
                held = held[keep[held].all(1)]
        if not np.isfinite(P[keep]).all() or not np.isfinite(X).all():
            raise ValueError("Invalid prefix geometry")
        rejected = sampson_rejections(E,xy,K,P,a.max_error)
        if full:
            event['candidate'] = spectral_loss(n,E.pairs,E.lengths,rejected)['peak']
            if event['candidate']>=event['lost']:
                raise ValueError("Signed score did not improve")
        else:
            # Adding a missing view must not tear the already registered graph.
            index = np.full(n,-1,np.int32)
            index[s.reg] = np.arange(len(s.reg))
            pairs = index[E.pairs]
            known = (pairs>=0).all(1)
            common = pairs[known]
            if len(s.reg)>=3 and not _labels(len(s.reg),common).any():
                prior = sampson_rejections(E,xy,s.K,matrices(s.C),a.max_error)
                def loss(bad):
                    return spectral_loss(len(s.reg),common,E.lengths[known],bad[known])['peak']
                event.update(lost=loss(prior),candidate=loss(rejected))
                if event['candidate'] > max(.5, event['lost']+.05):
                    # A single low-support camera can dominate the worst mode.
                    # Only expand if the well-observed graph crosses back
                    # into consistency and separate held pairs pass the veto.
                    good = np.count_nonzero(ids[s.reg]>=0,axis=1)>=48
                    compact = np.cumsum(good)-1
                    selected = good[common].all(1)
                    links = compact[common[selected]]
                    m = int(good.sum())
                    if (event['lost']<=.5 or m<.9*len(s.reg) or m==len(s.reg)
                            or _labels(m,links).any()):
                        raise ValueError("Lost support on previously registered views")
                    def core_loss(bad):
                        return spectral_loss(m,links,E.lengths[known][selected],bad[known][selected])['peak']
                    event.update(core_before=core_loss(prior),core_after=core_loss(rejected))
                    if not event['core_after']<=.5<event['core_before']:
                        raise ValueError("Lost support on previously registered views")
        _holdout(s,a,xy,held,K,P,event)
        if 'core_after' in event and 'held_after' not in event:
            raise ValueError('Missing independent support on previous views')
        P[~keep] = np.nan
        return event,(P,K,ids,X)
    except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
        event['reason'] = str(exc)[:160]
        return event,None
    finally:
        event['ms'] = 1000*(perf_counter()-start)


def _snapshot(s,cache):
    n = len(s.names)
    if not np.array_equal(s.slotid[:n],np.arange(n)):
        raise ValueError("Missing resident descriptor slots")
    # Feature coordinates and bank slots never change after extraction.
    xy = s.xy[:n].view()
    xy.flags.writeable = False
    return SimpleNamespace(names=tuple(s.names),reg=s.reg.copy(),xy=xy,
        counts=s.counts[:n].copy(),C=s.C[:n].copy(),K=s.K.copy(),w=s.w,h=s.h,
        solver=s.solver,front=s.front,seed=s.opt.seed,stride=s.stride,
        cache=cache,opt_capacity=s.opt.capacity,angle=s.opt.angle,
        persistent_ids=s.persistent_ids)


class Correction:
    """One private solve, no pending queue. Owner polls at frame boundaries."""
    def __init__(self,pool):
        self.pool = pool
        self.cache = MatchCache()
        self.task = None
        self.last = 0

    def submit(self,s,final=False):
        n = len(s.names)
        if self.task or self.last>=n or n>1024 or s.K is None or n<=s.opt.seed:
            return
        step = s.opt.refine_every
        if not final and (not step or n//step<=self.last//step):
            return
        self.task = self.pool.submit(_fit,_snapshot(s,self.cache),final)
        self.last = n

    def poll(self,s,row,wait=False):
        if not self.task or (not wait and not self.task.done()):
            return False
        if (s.bg and s.bg.pending) or s.provisional or s.waiting_links:
            return False
        event,candidate = self.task.result()
        self.task = None
        start = perf_counter()
        event['apply_frame'] = row.get('frame',len(s.names)-1)
        if candidate is not None:
            try:
                _apply(s,candidate,event)
            except (ValueError,np.linalg.LinAlgError) as exc:
                event['reason'] = str(exc)[:160]
        event['apply_ms'] = 1000*(perf_counter()-start)
        s.prefix_events.append(event)
        row.update(prefix_checked=1,prefix_accepted=int(event['accepted']),prefix_reason=event['reason'])
        return event['accepted']

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
        self.cache = None
        self.task = None
