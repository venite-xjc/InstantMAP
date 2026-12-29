"""Re-register unsupported views using multi-view points from the same photo set."""
import numpy as np
import cv2

def repair(full,assignment,X,cams,K):
    weak=np.flatnonzero(np.sum(assignment>=0,axis=1)<12)
    if not len(weak):return False
    offsets,keys=full.future.result()
    point=np.maximum.reduceat(assignment.ravel()[keys],offsets[:-1])
    which=np.repeat(point,np.diff(offsets))
    frames=keys//full.k
    f,cx,cy,k=K
    intr=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    coeff=np.array([k,0.,0.,0.])
    fixed=False
    for i in weak:
        good=(frames==i)&(which>=0)
        world=np.ascontiguousarray(X[which[good]])
        uv=np.ascontiguousarray(full.coords[keys[good]])
        print('RESECTION',i,len(uv),flush=True)
        if len(uv)<12:continue
        ok,r,t,inliers=cv2.solvePnPRansac(world,uv,intr,coeff,iterationsCount=10000,reprojectionError=4.0,
            confidence=.9999,flags=cv2.SOLVEPNP_AP3P)
        if not ok or len(inliers)<12:continue
        for threshold in (4.,2.5):
            ind=inliers.ravel()
            r,t=cv2.solvePnPRefineLM(world[ind],uv[ind],intr,coeff,r,t)
            R=cv2.Rodrigues(r)[0]
            pred=cv2.projectPoints(world,r,t,intr,coeff)[0][:,0]
            inliers=np.flatnonzero((np.linalg.norm(pred-uv,axis=1)<threshold)&((world@R[2]+t[2,0])>0))
            if len(inliers)<12:break
        if len(inliers)<12:continue
        print('RECOVERED',i,len(inliers),'inliers C',(-R.T@t).ravel(),flush=True)
        cams[i,:9]=R.ravel()
        cams[i,9:]=t.ravel()
        fixed=True
    return fixed
