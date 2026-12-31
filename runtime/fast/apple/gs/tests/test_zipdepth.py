"""Independent checks of the optional V2 loss. Does not need Torch or downloaded weights."""
import unittest

import numpy as np

from runtime.fast.apple.gs.tests.test_gs import Engine, VIEW, raw, splats
from runtime.fast.apple.gs.zipdepth import align_view, fit_track


def sample(values, h, w):
    y,x=np.mgrid[:h,:w]
    sh,sw=values.shape
    u,v=(x+.5)*sw/w-.5,(y+.5)*sh/h-.5
    ix,iy=np.clip(np.floor(u).astype(int),0,sw-2),np.clip(np.floor(v).astype(int),0,sh-2)
    f,g=np.clip(u-ix,0,1),np.clip(v-iy,0,1)
    a,b,c,d=np.array([values[iy,ix],values[iy,ix+1],values[iy+1,ix],values[iy+1,ix+1]],float)
    lo,hi=np.min([a,b,c,d],0),np.max([a,b,c,d],0)
    return np.where((lo>0)&(hi<1.3*lo), ((1-f)*a+f*b)*(1-g)+((1-f)*c+f*d)*g,0)


def reference(depth,alpha,target,patch,multi):
    """FP64 dense patch statistics, solved directly at each scale."""
    h,w=depth.shape
    valid=(depth>1.e-5)&(target>0)&(alpha>=.5)
    x=np.where(valid,1./np.maximum(depth,1.e-5),0)
    weight=np.where(valid,alpha,0)
    ratio=depth*target
    r=2*(ratio-1)/(ratio+1)
    anchor=weight*r/np.sqrt(r*r+.0004)*4*target/(1+ratio)**2
    result=anchor.copy() if not multi else (1.-multi['local'])*anchor
    for side in ([16,32] if multi else [16]):
        for a in range(0,h,side):
            for b in range(0,w,side):
                sel=np.s_[a:a+side,b:b+side]
                val=valid[sel]
                if val.sum()<16 or 2*val.sum()<val.size:
                    continue
                prob=weight[sel]/weight[sel].sum()
                def avg(u):return (prob*u).sum()
                scale=avg(target[sel])**2
                X=x[sel]-avg(x[sel])
                Y=target[sel]-avg(target[sel])
                vx,vy,cov=avg(X*X),avg(Y*Y),avg(X*Y)
                eps=max(1.e-12,.000625*scale)
                signal=vy/(vy+eps)
                corr=.04*(Y-X*(cov+eps)/(vx+eps))/np.sqrt((vx+eps)*(vy+eps))
                if not multi:
                    local=weight[sel]*x[sel]**2*corr
                    result[sel]+=patch*signal*(local-anchor[sel])
                else:
                    U,V=np.indices(val.shape,dtype='d')/16
                    A=np.stack([(U-avg(U)).ravel(),(V-avg(V)).ravel()],axis=1)
                    gram=A.T@(prob.ravel()[:,None]*A)
                    g=multi['local']*(.3+.7*signal)*corr
                    if np.linalg.det(gram)>1.e-7:
                        fit=A@np.linalg.solve(gram,A.T@(prob*X).ravel())
                        err=X-fit.reshape(X.shape)
                        norm=np.sqrt(scale*(avg(err**2)+.0001*scale))
                        g-=multi['plane']*(1-signal)**2*err/norm
                    mix=multi['coarse'] if side==32 else 1.-multi['coarse']
                    result[sel]+=mix*weight[sel]*x[sel]**2*g
    return result


class DepthTraining(unittest.TestCase):
    def test_support_boundary(self):
        pred=np.tile(np.linspace(.75,2.25,5,dtype='f'),20)
        for count in (54,55,56):
            target=pred.copy()
            target[count:75]*=.7
            target[75:]*=1.6
            with self.subTest(support=count):
                a,b=fit_track(pred,target)
                if count<55:
                    self.assertEqual((a,b),(0,0))
                else:
                    np.testing.assert_allclose([a,b],[1.,0.],atol=.01)

    def test_alignment(self):
        h,w=24,32
        y,x=np.mgrid[:h,:w]
        img=(.4+x*.016+y*.005).astype('f2')
        img[:,:3]=0
        z=4/(img.astype('f')*1.7+.2)
        points=np.stack([(2*(x+.5)/w-1)*z,(2*(y+.5)/h-1)*z,z],axis=-1).reshape(-1,3).astype('f')
        ids=np.r_[np.arange(len(points)),-1,len(points)+2]
        points[::25]*=1.7
        res=img.copy()
        a,b=align_view(res,points,VIEW[0,:3],ids,1,1,4.)
        np.testing.assert_allclose([a,b],[1.7,.2],atol=.004)
        self.assertFalse(res[:,:3].any())
        self.assertTrue(np.all(res[:,3:]>0))
        for arr in [np.arange(15,dtype='f'),np.ones(24,'f')]:
            self.assertEqual(fit_track(arr,arr),(0,0))
        self.assertEqual(fit_track(np.arange(60,dtype='f'),np.arange(60,0,-1,dtype='f')),(0,0))
        align_view(res,points,VIEW[0,:3],ids[:5],1,1,4.)
        self.assertFalse(res.any())

    def test_derivatives_and_uids(self):
        w,h=39,29
        g=splats(2)
        g[:,4:7]=np.log([1.5,1.25,.11])
        g[:,3]=3.
        g[0,8:12]=[np.cos(.18),0,np.sin(.18),0]
        y,x=np.mgrid[:19,:26]
        targets=np.stack([1.6+.018*x+.006*y,1.95+.007*y-.009*x,2.5+.003*x]).astype('f2')
        targets[1,:3,1:3]=0
        targets[0,10:12,12]=4.
        views=np.repeat(VIEW,2,axis=0)
        rgb=np.zeros((2,3,h,w),'u1')
        multi=dict(local=.75,coarse=.4,plane=3.)
        for preset,patch,config in [('full',0.,None),('full',.5,None),('fast',.5,None),
                                    ('full',.75,multi),('fast',.75,multi)]:
            with self.subTest(preset=preset,patch=patch), Engine(g, True) as e:
                e.configure_planes(preset=preset,start=1,interval=1,normal=0,flatten=0,distortion=0)
                e.configure_zip(targets,.5,patch,config)
                ids=[1,0]
                e.zip_views(ids)
                image=e.run(views,w,h,28.,step=2,targets=rgb,degree=0,extent=4.,
                            quantized=False,compact=1,readback=True)
                self.assertEqual(e.zip_draws(),1)
                selected=[1] if preset=='fast' else [0,1]
                depth=raw(e,7,(len(selected),h,w)).astype('d')
                adj=raw(e,11,(len(selected),h,w)).astype('d')
                scale=.5*2**max(0,(h*w).bit_length()-1-8)/(h*w)*2/len(selected)
                for i,j in enumerate(selected):
                    expected=reference(depth[i],1.-image[j,:,:,3].astype('d'),sample(targets[ids[j]],h,w),patch,config)
                    self.assertGreater(np.count_nonzero(expected),250)
                    np.testing.assert_allclose(adj[i]/scale,expected,atol=4.e-4,rtol=1.e-3)
                with self.assertRaises(RuntimeError):
                    e.zip_views([3,0])
