"""CPU oracles for the original full-size remap and float32 AA pyramid."""
import unittest
import cv2
import numpy as np
from runtime.fast.apple.prepare import targets
from runtime.fast.apple.build.selection import camera_focal


def remap(rgb,K):
    h,w=rgb.shape[:2]
    f,cx,cy,k=K
    new=camera_focal(w,h,K)
    m=np.array([[f,0.,cx-.5],[0.,f,cy-.5],[0.,0.,1.]])
    target=np.array([[new,0.,(w-1)/2],[0.,new,(h-1)/2],[0.,0.,1.]])
    a,b=cv2.initUndistortRectifyMap(m,np.array([k,0.,0.,0.]),None,target,(w,h),cv2.CV_16SC2)
    return cv2.remap(rgb,a,b,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).transpose(2,0,1)


def shrink(a,scale):
    # Independent separable implementation. Round each fused accumulation once.
    v=a.astype('f')/np.float32(255)
    for axis in (-1,-2):
        x=np.swapaxes(v,-1,axis)
        n=x.shape[-1]
        out=round(n/scale)
        step=np.float32(n/out)
        pos=np.arange(out,dtype='f8')+.5
        start=np.maximum(0,(step*(pos-1)).astype('f')+np.float32(.5)).astype(int)
        end=np.minimum(n,(step*(pos+1)).astype('f')+np.float32(.5)).astype(int)
        rel=(start-step*pos).astype('f')
        cols=np.arange(int((end-start).max()))[:,None]
        ids=start+cols
        w=np.maximum(0,1-np.abs((cols.astype('f')+rel+.5)*(np.float32(1.)/step)))
        w[ids>=end]=0
        w/=np.add.accumulate(w,axis=0)[-1]
        val=np.zeros(x.shape[:-1]+(out,),np.float32)
        for idx,weight in zip(ids,w):
            val=(x[...,np.minimum(n-1,idx)].astype('f8')*weight+val).astype('f')
        v=np.swapaxes(val,-1,axis)
    return (np.clip(v,0,1)*255+.5).astype('u1')


class CheckTargets(unittest.TestCase):
    def test_fpa_and_border(self):
        rng=np.random.default_rng(521)
        for w,h,k in ((128,96,0.),(129,97,-.02),(217,191,.08),(130,102,.0)):
            K=[.875*w,w/2,h/2,k]
            rgb=rng.integers(256,size=(3,h,w,3),dtype=np.uint8)
            rgb[0,::2]=255
            rgb[0,1::2]=0
            rgb[1,:,0]=[255,17,3]
            result=list(targets((rgb[:2],rgb[2:]),w,h,K,2))
            full=np.stack([remap(frame,K) for frame in rgb])
            for s in (1,2,4):
                got=np.concatenate([v[s] for v in result])
                expected=full if s==1 else shrink(full,s)
                np.testing.assert_array_equal(got,expected)

    def test_guards(self):
        x=np.zeros((1,96,128,3),'u1')
        for k in ([0,64,48,0],[96,64,48,-10.],[96,np.inf,48,0],[1,2,3]):
            with self.assertRaises(ValueError):
                next(targets([x],128,96,k))
        with self.assertRaises(ValueError):
            next(targets([x.astype('f')],128,96,[96,64,48,0]))
