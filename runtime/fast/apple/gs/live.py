"""Metal execution of the stream mapper's update and time-slice policies."""
import math
import numpy as np
from scipy.spatial import cKDTree
from ..build.solve.live_policy import StreamPolicy
from .scene import initialize
from .structure import structure_map
from .engine import Engine


def degree(step):
    return int(step>=96)+int(step>=272)+int(step>=540)


def density_step(step):
    return (step%64==0 and 64<=step<960) or step in (160,416,672,928)


def arriving_points(xyz, rgb, pose, units, focal, pixels):
    if len(xyz)<4:
        raise ValueError("KNN needs at least four points")
    distance = cKDTree(xyz).query(xyz,4)[0][:,1:]
    rows = np.zeros((len(xyz),60),np.float32)
    rows[:,:3] = xyz
    rows[:,3] = math.log(.11/.89)
    depth = np.abs(xyz@pose[6:9]+units*pose[11])
    cap = np.log(np.maximum(depth*pixels/focal,3.2e-4)).astype(np.float32)
    scale = .5*np.log(np.maximum((distance**2).mean(1),1.e-7))
    rows[:,4:7] = np.minimum(cap,scale)[:,None]
    rows[:,8] = 1
    rows[:,12:15] = (rgb-.5)/(.5/math.sqrt(math.pi))
    return rows


class OnlineGS(StreamPolicy):
    def warmup(self):
        from .live_targets import TargetSink
        from types import SimpleNamespace
        from ..build.solve.live_policy import elastic,world_motion
        w,h = self.sink.width,self.sink.height
        aux = TargetSink(w,h,12)
        aux.reserve()
        tr = OnlineGS(aux,self.out)
        try:
            rng = np.random.default_rng(78)
            cal = np.array([w,.5*w,.5*h,0.])
            C = np.zeros((12,12))
            C[:,:9] = np.eye(3).reshape(-1)
            C[:,9] = np.linspace(-.04,.04,len(C))
            rgb = rng.integers(0,256,(12,1024,3),np.uint8)
            xyz = rng.uniform(-.18,.18,(12288,3))
            xyz[:,2]+=1
            ids = np.arange(12288,dtype=np.int32).reshape(len(C),-1)
            frames = list(range(12))
            for i in frames:
                aux.capture(i).fill(75+i*3)
            fake = SimpleNamespace(C=C,reg=frames,ids=ids.copy(),rgb=rgb,nx=10240,xyz=xyz)
            fake.ids[10:] = -1
            for slot in (1,255):
                pose = np.concatenate([C[:,:9].reshape(-1,3,3),C[:,9:,None]],axis=2)
                aux.publish(frames,pose,cal)
                tr.update(fake)
                tr.slot = slot
                tr.step(25.)
                fake.ids = ids
                fake.nx = 12288
                C[:,10]+=.001
            fake.K = cal
            elastic(tr,fake,C,C,cal,xyz,world_motion(C,C))
        finally:
            tr.close()
            aux.close()

    def pixels(self, key):
        # forward.cu quantizes the saturated half output with offset 0.5.
        image = self.render([key])[0].astype('f2').astype('f')
        return (np.clip(image,0.,1.)*255+.5).astype('u1').transpose(2,0,1)

    def score_view(self, key):
        return self.quality(self.pixels(key).transpose(1,2,0),self.sink.camera(key).original_image)

    @staticmethod
    def quality(rgb, target):
        from .render import score
        return score(rgb.astype('f')/255,target)

    def save_model(self, path):
        from .engine import save_ply
        rows = self.g.gaussian_parameters
        if not np.isfinite(rows).all():
            raise RuntimeError('Nonfinite Gaussian parameters')
        save_ply(path,rows)

    def finish(self):
        from ..build.solve.live_policy import finish
        return finish(self)

    def initialize(self, xyz, rgb):
        self.g = Engine(initialize(xyz,rgb*255.),train=True,online=True)
        # Original optimizer binds the XYZ LR at first creation. Later
        # baseline growth changes projection and density thresholds only.
        self.g.initial_extent = self.extent
        self.degree = 0

    def append(self, xyz, rgb, pose, units):
        self.g.append(arriving_points(xyz,rgb,pose,units,self.sink.focal,
                                      getattr(self,'seed_pixels',16.)))

    def deform(self, motion, units):
        R, scale, b = motion
        table = np.zeros((1,32),'f')
        table[0,:9] = R.ravel()
        table[0,21:24] = b*units
        w = math.sqrt(max(1.e-12,1.+np.trace(R)))*.5
        table[0,24:28] = w,(R[2,1]-R[1,2])/(4*w),(R[0,2]-R[2,0])/(4*w),(R[1,0]-R[0,1])/(4*w)
        table[0,28] = scale
        sink = self.sink
        self.g.transport(table,sink.K,sink.K,sink.width,sink.height)
        return scale

    def draw(self, step, pair):
        sink = self.sink
        views, targets = sink.batch(pair)
        if step<=768 and step%20==0:
            self.g.set_maps(np.stack([structure_map(x) for x in targets]))
        self.degree = degree(step)
        self.g.run(views,sink.width,sink.height,sink.focal,degree=self.degree,extent=self.extent,
                   step=step,targets=targets)
        if density_step(step):
            self.g.event(step,self.extent)
            self.events+=1

    def render(self, ids):
        sink = self.sink
        views, _ = sink.batch(ids)
        return self.g.run(views,sink.width,sink.height,sink.focal,
                          degree=self.degree,extent=self.extent)[...,:3]

    def close(self):
        if self.g is not None:
            self.g.close()
            self.g = None
