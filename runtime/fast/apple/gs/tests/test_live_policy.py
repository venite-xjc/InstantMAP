"""Fixed-input transport, free-space votes, coverage and cyclic draw checks."""
from types import SimpleNamespace
from pathlib import Path
import unittest
import numpy as np
from runtime.fast.apple.gs.engine import Engine
from runtime.fast.apple.gs.live import OnlineGS,degree,density_step
from runtime.fast.apple.gs.live_mapper import confirmed
from runtime.fast.apple.gs.live_targets import TargetSink


def points(n):
    rows = np.zeros((n,60),'f')
    rows[:,2] = np.linspace(2,3,n)
    rows[:,8] = 1
    rows[:,4:7] = np.log(.25)
    return rows


class LivePolicy(unittest.TestCase):
    def test_pickup_slots(self):
        fixed, normal = TargetSink(64,48,4), TargetSink(64,48,4)
        fixed.reserve(fixed_lens=True)
        normal.reserve()
        try:
            v = np.tile(np.eye(4)[:3],(3,1,1))
            lens = np.array([70.,32.,24.,-.01])
            rng = np.random.default_rng(73)
            for i in [0,1,2,1,2]:
                bgr = rng.integers(0,256,(48,64,3),dtype='u1')
                for sink in (normal,fixed):
                    sink.ingest(i,bgr)
                    if sink is normal:
                        sink._versions.pop(i,None)
                    with self.assertRaises(ValueError):
                        sink.batch([i])
                    keys = np.flatnonzero(sink._written).tolist()
                    sink.publish(keys,v[:len(keys)],lens)
                np.testing.assert_array_equal(fixed.batch(keys)[1],normal.batch(keys)[1])
                self.assertEqual(fixed.image_storage_bytes(),len(keys)*bgr.nbytes)
                self.assertEqual(fixed._raw,{})
            revision = fixed.revision
            with self.assertRaises(ValueError):
                fixed.publish(keys,v,lens+[.1,0,0,0])
            self.assertEqual(fixed.revision,revision)
        finally:
            normal.close()
            fixed.close()

    def test_pickup_optimizer(self):
        g=points(15)
        v=np.tile(np.eye(4,dtype='f'),(2,1,1))
        target=np.full((2,3,48,64),121,'u1')
        with Engine(g,train=True,online=True) as engine:
            engine.start_pickup()
            with self.assertRaises(ValueError):
                engine.start_pickup()
            for step in (1,2,3):
                engine.run(v,64,48,60.,degree=3,step=step,extent=1.,targets=target)
            result=engine.read()
            self.assertEqual(result.shape,g.shape)
            self.assertTrue(np.isfinite(result).all())
            self.assertGreater(np.abs(result[:,12:]-g[:,12:]).max(),0)

    def test_mobile_cells(self):
        g = points(35)
        g[:,0] = np.linspace(-.8,.8,len(g))
        rgb = np.random.default_rng(7).integers(0,256,(2,3,720,1280),dtype=np.uint8)
        v = np.repeat(np.eye(4,dtype='f')[None],2,axis=0)
        with Engine(g,train=True) as engine:
            b = engine.run(v,1280,720,970.,degree=0,step=1,targets=rgb,readback=True)
            for i in range(2):
                pred=b[i,:,:,:3].transpose(2,0,1).clip(0.,1.)
                ref=np.square(pred-rgb[i].astype('f')/255.)
                cells=ref.reshape(3,12,60,16,80).sum((0,2,4),dtype=np.float64)
                score=engine.score(i,patches=True)
                np.testing.assert_allclose(score[2:].reshape(12,16),cells,rtol=2e-6,atol=1e-4)
                self.assertLess(abs(score[0]+10*np.log10(ref.mean(dtype=np.float64))),1.e-5)

    def test_missing_times(self):
        from runtime.fast.apple.build.solve.live_policy import stats
        x=stats([3.,None,1.])
        self.assertEqual(x['count'],2)
        self.assertEqual(x['mean'],2.)
        self.assertEqual(stats([None])['count'],0)

    def test_transport(self):
        # More than four frusta plus points outside all of them. Use the
        # original camera-distance ordering, lens iteration and fall back.
        n = 39
        g = points(n)
        g[:,0] = np.linspace(-2.1,2.1,n)
        g[:,1] = .1
        views = np.zeros((8,32),'f')
        views[:,:9] = views[:,12:21] = np.eye(3).ravel()
        views[:7,9] = np.linspace(-.37,.37,7)
        views[:,21] = np.linspace(-.25,.5,8)
        views[:,24] = 1
        views[:,28] = np.linspace(.91,1.15,8)
        before = np.array([130.,50.,40.,-.018])
        after = np.array([120.,50.,40.,.014])
        ref = g.copy()
        for i,p in enumerate(g[:,:3].astype('d')):
            hits = []
            for j,v in enumerate(views[:-1]):
                x,y,z = p-v[9:12]
                a = max((2.6*x/z)**2,(3.25*y/z)**2)
                if a>1.12:
                    continue
                m = (x*x+y*y+z*z+1e-8)*(1+.36*a)
                r = (x*x+y*y)/(z*z)
                t = b = (130/120)*(1-.018*r)
                for k in range(3):
                    t=b/max(.7,1+.014*r*t*t)
                hits.append((m,j,np.r_[v[21:24]+v[28]*np.array([x*t,y*t,z]),v[28]*t]))
            if hits:
                best = sorted(hits)[:4]
                out = np.average([r[2] for r in best],axis=0,weights=[1/r[0]**2 for r in best])
            else:
                v = views[-1]
                out = np.r_[v[21:24]+p*v[28],v[28]]
            ref[i,:3] = out[:3]
            ref[i,4:7] += np.log(out[3])
        with Engine(g,train=True,online=True) as engine:
            engine.transport(views,before,after,100,80)
            np.testing.assert_allclose(engine.read(),ref,rtol=2e-6,atol=2e-6)

    def test_votes(self):
        g = points(6)
        g[:,2] = [.15,2,3,5,5.7,2]
        g[-1,3] = -5.1
        v = np.tile(np.r_[np.eye(3).ravel(),np.zeros(3)],(6,1))
        grid = np.full((6,2,2),5.,'f')
        grid[0] = 3.
        with Engine(g,train=True,online=True) as engine:
            self.assertEqual(engine.clean(v,grid,64,64,60),1)
            np.testing.assert_allclose(engine.read()[:,3],[0,-2.8,0,0,0,-5.1],atol=1e-6)
            self.assertEqual(engine.clean(v[1:4],grid[1:4],64,64,60),2)
            np.testing.assert_allclose(engine.read()[:,3],[0,-4.15,-1.35,0,0,-5.1],atol=1e-6)

    def test_coverage(self):
        w,h = 101,73
        v = np.r_[np.eye(3).ravel(),np.zeros(3)]
        img = np.zeros((3,h,w),'u1')
        img[0,2,2]=57
        img[1,2,12]=58
        img[2,12,22]=200
        xyz = np.array([[14,9,2],[15,8,2],[16,7,2]],'f')
        with Engine(points(4),train=True,online=True) as engine:
            out = engine.coverage(xyz,v,img,np.zeros_like(img),80,10,0)
            self.assertEqual(np.flatnonzero(out[:,14]).tolist(),[1,13])
            np.testing.assert_allclose(out[1,:3],[-9.5,-8.5,20],atol=1e-6)
            np.testing.assert_allclose(out[13,11:14],(np.array([0,0,200])/255-.5)*3.5449077,atol=1e-6)
            self.assertEqual(out[1,14],58)

    def test_publication_order(self):
        sink=TargetSink(64,48,8)
        sink.reserve()
        try:
            frames=[3,5,1]
            for i in frames:
                sink.capture(i).fill(127)
            V=np.tile(np.eye(4)[:3],(3,1,1))
            V[:,0,3]=[-.1,.1,0.]
            lens=np.array([70.,32.,24.,0.])
            sink.publish(frames,V,lens)
            self.assertTrue(sink.check(frames,V,lens)['verified_current_rgb'])
            state=SimpleNamespace(C=np.zeros((8,12)))
            state.C[frames]=np.c_[V[:,:,:3].reshape(-1,9),V[:,:,3]]
            gs=SimpleNamespace(train=frames,sink=sink)
            rows=np.zeros((2,14),'f')
            rows[:,2]=20
            rows[1,12]=1.7
            self.assertEqual(len(confirmed(gs,state,1,rows)),1)
        finally:
            sink.close()

    def test_budget_wrap_and_polish(self):
        class Planner(OnlineGS):
            def draw(self,slot,pair):
                self.slots.append(slot)
        gs=Planner(None,Path('.'))
        gs.g=SimpleNamespace(n=2500,metrics=lambda:dict(metal_peak_bytes=50))
        gs.slots=[]
        gs.train=[1,2,3]
        gs.slot=640
        self.assertEqual(gs.step(6.),0)
        self.assertEqual(gs.step(7.),1)
        self.assertEqual(gs.slot,385)
        gs.g.n=250000
        gs.step(7.)
        self.assertEqual(gs.slots[1],961)
        self.assertEqual(gs.density_slot,385)
        mark=len(gs.slots)
        gs.g.n=2500
        gs.step(7.)
        self.assertEqual(gs.slots[mark],385)
        self.assertFalse(gs.paused)
        self.assertEqual([i for i in range(1,1000) if density_step(i)],
            [64,128,160,192,256,320,384,416,448,512,576,640,672,704,768,832,896,928])
        self.assertEqual([i for i in range(1,1000) if degree(i)!=degree(i-1)],[96,272,540])
