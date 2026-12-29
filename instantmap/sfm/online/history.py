"""All-history descriptor matches, followed by bounded geometric verification.

The history pass keeps match indices (including for weak views). PnP/triangulation 
consume small contiguous batches, never more than the native solver's 64 rows.
"""
import numpy as np

def center(c):
    return -(c[:9].reshape(3,3).T @ c[9:])

def rotation_delta(a,b):
    return float(np.degrees(np.arccos(np.clip((a[:9]@b[:9]-1)*.5,-1.,1.))))

def motion(s,t,pose):
    """Scale-free jump check against recent speeds AND estimated scene depth."""
    c,j,p,stats=pose
    ii=np.asarray(s.reg[-12:],np.int32)
    cams=s.C[ii]
    x=-np.einsum('nji,nj->ni',cams[:,:9].reshape(-1,3,3),cams[:,9:])
    speed=np.linalg.norm(np.diff(x,axis=0),axis=1)/np.maximum(1,np.diff(ii))
    dist=float(np.linalg.norm(center(c)-x[-1]))
    depth=float(np.median(s.xyz[p]@c[6:9]+c[11]))
    step=dist/(max(float(np.median(speed)),depth*.001,1.e-10)*min(3,t-int(ii[-1])))
    relative=dist/max(depth,1.e-10)
    turn=rotation_delta(c,cams[-1])
    # Large rotation without translation is valid even during a slow pan.
    unsafe=bool((step>9. and relative>.08) or (step>16. and relative>.025)
                or (turn>60. and t-ii[-1]<=2) or relative>1.5)
    return unsafe,dict(motion_ratio=step,depth_fraction=relative,turn_deg=turn)

def evidence(s,pose,ref,rows):
    """Number of distinct history images voting for this PnP's inlier tracks."""
    if pose is None or not len(ref):return 0,0
    c,j,p,h=pose
    raw=rows[:,j]
    pts=s.ids[ref[:,None],raw&65535]
    votes=np.count_nonzero((raw!=0)&(pts==p),axis=1)
    return int((votes>=8).sum()),int((np.count_nonzero((raw!=0)&(pts==p),axis=0)>=2).sum())

def strong(s,pose,ref,raw):
    if pose is None:return False
    _,j,p,st=pose
    if len(p)<38 or st['grid']<4 or st['pnp_med']>1.9:return False
    n,votes=evidence(s,pose,ref,raw)
    return n>=2 and votes>=12

class History:
    def __init__(self,s,t,timer,log):
        opt=s.opt
        self.s=s
        self.t=t
        past=self.past=np.asarray(s.keys,np.int32)
        if not len(past) or past[-1]>=t or not np.all(s.slotid[past]==past):
            raise RuntimeError('Lost or noncausal history slot')
        self.slots=np.column_stack((past,np.full_like(past,t)))
        k=opt.history_k
        timer.mark('retrieve')
        raw=self.raw=s.front.history(self.slots,k)
        if raw.shape!=(len(past),k):raise RuntimeError('Partial history coverage')
        # Rank with actual index correspondences. A second higher-width pass
        # below is unnecessary when the whole history uses the solver width.
        votes=self.votes=np.count_nonzero(raw,axis=1)
        order=self.order=np.argsort(-votes,kind='stable')
        age=t-past
        distant=age>=max(24,2*opt.window)
        # The most recent registered frames may also be old after a loss.
        # Keep near and distant evidence disjoint.
        recent=[i for i in range(len(past)-1,max(-1,len(past)-1-opt.nearby),-1)
                if not distant[i]]
        for i in order:
            if len(recent)>=opt.nearby+opt.extra or votes[i]<8:break
            if not distant[i] and i not in recent:recent.append(int(i))
        far=order[distant[order] & (votes[order]>=8)][:opt.remote]
        self.cut=len(recent)
        chosen=np.asarray(recent+list(far),np.int32)
        timer.mark('history')
        self.ref,self.packed=self.expand(chosen)
        log.update(history_keys=len(s.keys),history_pairs=len(raw),history_k=k,
            history_matches=int(votes.sum()),best_history=int(votes.max()),
            pairs=len(chosen),match_k=opt.k,far=len(far))
        timer.mark('match')

    def expand(self,index):
        raw=self.raw[index] if self.s.opt.history_k==self.s.opt.k else self.s.front.packed(self.slots[index],self.s.opt.k)
        return self.past[index],raw

    def recover(self,timer,log):
        # Distinct covisibility neighborhoods are verified independently;
        # a repeated facade cannot dominate a single pooled PnP vote.
        s,t=self.s,self.t
        mask=np.ones(len(self.past),bool)
        best=None
        for attempt in range(3):
            order=self.order[mask[self.order]]
            if not len(order) or self.votes[order[0]]<10:break
            pivot=self.past[order[0]]
            near=np.abs(self.past-pivot)<=12
            ix=order[near[order] & (self.votes[order]>=6)][:10]
            mask[near]=False
            if len(ix)<2:continue
            refs,raw=self.expand(ix)
            pose=s.pnp(t,refs,raw,s.opt.k,timer,'rescue_')
            if not strong(s,pose,refs,raw):continue
            score=len(pose[1])*(.5+.05*pose[3]['grid'])/(.7+pose[3]['pnp_med'])
            if best is None or score>best[0]:best=(score,pose,refs,raw)
        if best is not None:
            log['recovery_score']=best[0]
            return best[1:]
        return None

    def wide(self,timer,log):
        # The counts-only rescue in earlier implementations can strand the
        # map after a pan. Re-triangulate a recently *registered* camera
        # against multiple known baselines before estimating a failed pose.
        s,t=self.s,self.t
        chosen=self.order[self.votes[self.order]>=12][:22]
        if len(chosen)<2:return
        k=s.stride
        refs=self.past[chosen]
        if self.votes[chosen[0]]>=40:
            first=int(refs[0])
            supported=refs[refs!=first]
            if len(supported)>=2:
                count=s.remap(first,supported)
                log['retriangulated']=count
        wide=s.front.packed(self.slots[chosen],k)
        j,p,X,uv=s.associations.collect(refs,wide,s.ids,s.xyz,s.nx,s.xy[t],k)
        log['wide_pairs']=len(refs)
        log['wide_tracks']=len(j)
        if len(j)<16:return
        result=s.pose_solver(X,uv,s.K,s.w,s.h,16)
        timer.mark('wide')
        if result is None:return
        c,inliers,stats=result
        pose=c,j[inliers],p[inliers],stats
        n,v=evidence(s,pose,refs,wide)
        log.update(wide_inliers=len(inliers),wide_views=n,wide_votes=v)
        risk,_=motion(s,t,pose)
        if not strong(s,pose,refs,wide):
            if risk or n<2 or v<8 or stats['pnp_med']>1.45 or stats['grid']<3:return
        # Triangulation consumes the standard-width descriptor layout.
        return pose,refs,s.front.packed(self.slots[chosen],s.opt.k)

    def optical(self,timer,log):
        """Use measured flow from known landmark tracks during a weak pan."""
        import cv2
        s,t=self.s,self.t
        if getattr(s,'phone_raw',None) is None or s.reg[-1]+2<t:return
        a=s.reg[-1]
        if self.cut<2 or max(s.counts[a],s.counts[t])>1536:return
        j=np.flatnonzero(s.ids[a]>=0)
        spare=s.stride-int(s.counts[t])
        if len(j)<20 or spare<20:return
        j=j[:min(len(j),800,spare)]
        p=s.ids[a,j]
        uv=s.xy[a,j].astype(np.float32)
        enhance=cv2.createCLAHE(clipLimit=4.,tileGridSize=(12,8))
        src=enhance.apply(cv2.cvtColor(s.phone_raw[a],cv2.COLOR_BGR2GRAY))
        dst=enhance.apply(cv2.cvtColor(s.phone_raw[t],cv2.COLOR_BGR2GRAY))
        # A coarse affine prior from real SIFT correspondences helps LK on
        # fast pans. Every tracked landmark is still checked independently.
        k=min(s.opt.k,3072)
        matches=s.front.packed(np.array([[a,t]],np.int32),k,.85)[0]
        ids=np.flatnonzero(matches)
        prior=uv.copy()
        if len(ids)>=12:
            prev=s.xy[a,matches[ids]&65535]
            cur=s.xy[t,ids]
            M,inliers=cv2.estimateAffinePartial2D(prev,cur,ransacReprojThreshold=8.,maxIters=150)
            if M is not None and inliers.sum()>=12 and abs(np.linalg.det(M[:,:2])-1)<.45:
                prior=(uv@M[:,:2].T+M[:,2]).astype(np.float32)
        log['prior_x']=float(np.median(prior[:,0]-uv[:,0]))
        if len(ids)>=12:
            H,hm=cv2.findHomography(prev,cur,cv2.USAC_MAGSAC,4.,maxIters=150)
            if H is not None and hm is not None and hm.sum()>=12:
                tmp=cv2.perspectiveTransform(uv[:,None],H)[:,0]
                log.update(homography=int(hm.sum()),homo_x=float(np.median(tmp[:,0]-uv[:,0])))
                if not np.isfinite(tmp).all() or np.max(np.linalg.norm(tmp-prior,axis=1))>=250:return
                prior=tmp
        if log.get('homography',0)<24:return
        opts=dict(winSize=(31,31),maxLevel=4,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                  criteria=(3,18,.03),minEigThreshold=.00001)
        out,good,err=cv2.calcOpticalFlowPyrLK(src,dst,uv,prior,**opts)
        rev,ok,_=cv2.calcOpticalFlowPyrLK(dst,src,out,uv.copy(),**opts)
        mask=((good.ravel()!=0)&(ok.ravel()!=0)&(err.ravel()<34.)
              &(np.linalg.norm(rev-uv,axis=1)<2.)&np.all(out>2,axis=1)
              &np.all(out<[s.w-3,s.h-3],axis=1))
        uv2,p2=out[mask],p[mask]
        log['flow_tracks']=len(p2)
        if len(p2)<12:return
        # A repeated association may not vote twice in the pose solver.
        if len(np.unique(p2))!=len(p2):
            _,idx=np.unique(p2,return_index=True)
            uv2,p2=uv2[idx],p2[idx]
            if len(p2)<12:return
        result=s.pose_solver(s.xyz[p2],uv2,s.K,s.w,s.h,12)
        if result is None:return
        c,keep,h=result
        log.update(flow_inliers=len(keep),flow_med=h['pnp_med'],flow_grid=h['grid'])
        if len(keep)<len(p2)*.55 or h['pnp_med']>1.45 or h['grid']<4:return
        uv2,p2=uv2[keep],p2[keep]
        occupied=len(np.unique((uv2//12).astype(int),axis=0))
        if occupied<10:return
        keys=np.arange(int(s.counts[t]),int(s.counts[t])+len(keep),dtype=np.int32)
        pose=c,keys,p2,h
        risk,stats=motion(s,t,pose)
        if risk or stats['depth_fraction']>.20 or stats['turn_deg']>25:return
        s.xy[t,keys]=uv2
        ix,iy=np.rint(uv2).astype(int).T
        # Single-process capture retains only the last three BGR frames in a dict.
        s.rgb[t,keys]=s.phone_raw[t][iy,ix,::-1]
        log.update(flow_ok=1)
        return pose,self.ref[:self.cut],self.packed[:self.cut]

    def bridge(self,timer,log):
        """Use a temporal consensus when global candidates dilute local support."""
        s,t=self.s,self.t
        if t-s.reg[-1]>4:return
        refs=np.asarray(s.reg[-9:][::-1],np.int32)
        if self.votes[-3:].max()<14:return
        # Only already localized pairs may introduce new landmarks.
        a=int(refs[0])
        if a!=getattr(s,'last_dense_bridge',None):
            s.last_dense_bridge=a
            log['bridge_added']=s.remap(a,refs[1:],.25)
        k=s.stride
        slots=np.column_stack((refs,np.full_like(refs,t)))
        wide=s.front.packed(slots,k,.90)
        for width in (3,len(refs)):
            ref=refs[:width]
            raw=wide[:width]
            j,p,X,uv=s.associations.collect(ref,raw,s.ids,s.xyz,s.nx,s.xy[t],k)
            log['bridge_tracks']=len(j)
            if len(j)<12:continue
            result=s.pose_solver(X,uv,s.K,s.w,s.h,12)
            if result is None:continue
            c,ii,h=result
            pose=c,j[ii],p[ii],h
            danger,stats=motion(s,t,pose)
            n,v=evidence(s,pose,ref,raw)
            log.update(bridge_inliers=len(ii),bridge_views=n,bridge_votes=v)
            if danger or h['pnp_med']>1.6:continue
            if len(ii)<32 and (len(ii)<.3*len(j) or h['pnp_med']>1.15 or
                               stats['depth_fraction']>.13 or stats['turn_deg']>30):continue
            if n<2 or v<8:continue
            log.update(bridge_ok=1)
            return pose,refs,s.front.packed(slots,s.opt.k)

    def rapid_turn(self,pose,log):
        # A low-motion prefix can cause a very large speed ratio during
        # an actual turn. Validate the pose on disjoint baseline groups.
        s,t=self.s,self.t
        c,j,p,h=pose
        if len(j)<90 or (h['grid']<6 and len(j)<400) or h['grid']<4 or h['pnp_med']>1.55:return False
        danger,stats=motion(s,t,pose)
        if stats['depth_fraction']>.6 or stats['turn_deg']>60:return False
        idx=self.order[self.votes[self.order]>=15][:14]
        if len(idx)<6:return False
        ref=self.past[idx]
        raw=s.front.packed(self.slots[idx],s.opt.k)
        xyz=s.xyz[p]
        z=np.median(xyz@c[6:9]+c[11])
        states=[]
        for mask in (slice(0,None,2),slice(1,None,2)):
            refs,rows=ref[mask].copy(),raw[mask].copy()
            ids,pts,X,uv=s.associations.collect(refs,rows,s.ids,s.xyz,s.nx,s.xy[t],s.opt.k)
            if len(ids)<30:return False
            ans=s.pose_solver(X,uv,s.K,s.w,s.h,30)
            if ans is None:return False
            b,ii,stat=ans
            log['turn_support']=len(ii)
            if stat['pnp_med']>1.6 or stat['grid']<4:return False
            if np.linalg.norm(center(c)-center(b))>.024*z or rotation_delta(c,b)>1.8:return False
            states.append((b,ids[ii],pts[ii],stat))
        if len(np.unique(np.concatenate([r[2] for r in states])))<60:return False
        n,v=evidence(s,pose,ref,raw)
        return n>=4 and v>=32

    def choose(self,timer,log):
        s,t=self.s,self.t
        ref,raw,cut=self.ref,self.packed,self.cut
        near=s.pnp(t,ref[:cut],raw[:cut],s.opt.k,timer)
        far=s.pnp(t,ref[cut:],raw[cut:],s.opt.k,timer,'far_')
        unsafe=False
        if near is not None:
            unsafe,stats=motion(s,t,near)
            log.update(stats)
        # After tracking loss a low motion score is no longer proof of
        # continuity: a weak post-pan map can have an arbitrary local scale.
        gap=t-int(s.reg[-1])
        if gap>=3:log['resume_gap']=gap-1
        crossing=gap>=3
        recently_lost=(0<=len(s.reg)-getattr(s,'gap_recovered_at',-100)<2*s.opt.window)
        if near is not None and not unsafe and not crossing:
            if s.opt.fast_pnp and (len(near[1])<90 or near[3]['grid']<=4):
                candidate=self.bridge(timer,log)
                timer.mark('bridge')
                if candidate is not None:
                    best,refs,rows=candidate
                    danger,wide_stats=motion(s,t,best)
                    if (not danger and len(best[1])>=len(near[1])*1.15 and
                            best[3]['grid']>=near[3]['grid'] and
                            rotation_delta(near[0],best[0])<2.5):
                        log.update(wide_stats,reinforced=1)
                        return best,None,refs,rows,len(refs)
            # A few occupied cells and a sudden acceleration during a pan
            # often precede a loss. Re-triangulate *registered* views before
            # the last well-supported frame exits the local window.
            if (s.opt.fast_pnp and near[3]['grid']<=4 and len(near[1])<=200 and
                    stats['motion_ratio']>=3. and t-getattr(s,'reinforced_at',-100)>=s.opt.window):
                s.reinforced_at=t
                candidate=self.wide(timer,log)
                if candidate is not None:
                    best,refs,rows=candidate
                    danger,wide_stats=motion(s,t,best)
                    if (not danger and len(best[1])>=len(near[1]) and
                            best[3]['grid']>=near[3]['grid'] and
                            rotation_delta(near[0],best[0])<3.):
                        log.update(wide_stats,reinforced=1)
                        return best,None,refs,rows,len(refs)
            if recently_lost and strong(s,far,ref[cut:],raw[cut:]):
                from .session import err2
                b,j,p,h=far
                d=float(np.sqrt(np.median(err2(s.xyz[p],near[0],s.K,s.xy[t,j]))))
                # A competing explanation needs broad, independently
                # localized support in cameras predating the new segment.
                n,v=evidence(s,far,ref[cut:],raw[cut:])
                if (d>14 and h['grid']>=5 and h['pnp_med']<1.6 and
                    len(j)>=80 and n>=3 and v>=32):
                    log['resume_disagreement']=d
                else:return near,far,ref,raw,cut
            else:return near,far,ref,raw,cut
        log['recovery_attempt']=1
        if unsafe:log['motion_alarm']=1
        if strong(s,far,ref[cut:],raw[cut:]):
            candidate=(far,ref[cut:],raw[cut:])
        else:
            candidate=self.recover(timer,log)
        if candidate is None and s.opt.fast_pnp:
            candidate=self.bridge(timer,log)
            timer.mark('bridge')
        if candidate is None and s.opt.fast_pnp and getattr(s,'phone_raw',None) is not None:
            candidate=self.optical(timer,log)
            timer.mark('flow')
        if candidate is None and s.opt.fast_pnp:
            candidate=self.wide(timer,log)
        if candidate is None and crossing and not unsafe and strong(s,near,ref[:cut],raw[:cut]):
            candidate=near,ref[:cut],raw[:cut]
        if candidate is None:
            log['guard_reject']=1
            return None
        pose,refs,rows=candidate
        jump,stats=motion(s,t,pose)
        if jump:
            # Demand strong, independent old-map support or a second
            # consistent absolute location before accepting a discontinuity.
            separated=bool(np.median(t-refs)>max(20,t-s.reg[-1]+8))
            st=pose[3]
            verified=separated and len(pose[1])>=100 and st['grid']>=7 and st['pnp_med']<1.4
            prev=s.recovery_candidate
            if not verified and prev is not None and t-prev[0]<=2 and separated:
                z=np.median(s.xyz[pose[2]]@pose[0][6:9]+pose[0][11])
                verified=(np.linalg.norm(center(pose[0])-center(prev[1]))<.08*z and
                          rotation_delta(pose[0],prev[1])<15 and
                          np.intersect1d(refs,prev[2]).size>=2)
            if not verified and s.opt.fast_pnp and self.rapid_turn(pose,log):
                log['verified_turn']=1
                verified=True
            if not verified:
                s.recovery_candidate=(t,pose[0].copy(),refs.copy())
                log['guard_reject']=1
                return None
        log.update(stats,relocalized=1,recovery_ref=int(refs[0]))
        return pose,None,refs,rows,len(refs)

