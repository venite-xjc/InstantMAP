"""Full-size training/evaluation for the image-only, same-process pipeline."""
from . import joint6 as j
from .joint6 import np,ct,clock,torch
import argparse
from pathlib import Path
from statistics import mean
import pyramid7
from summary6 import SCENES

_native=ct.CDLL(str(j.ROOT/'_pack7.so'))
_native.pack.argtypes=[ct.c_int]*4+[ct.c_void_p]*7

def pack(model):
    ids=model.ids
    lengths=model.track_lengths
    n,k=ids.shape
    m,total=len(model.xyz),int(lengths.sum())
    if not (ids.dtype==lengths.dtype==np.int32 and ids.flags.c_contiguous and
            lengths.flags.c_contiguous and len(model.xy)==n and lengths.shape==(m,)):
        raise ValueError('Invalid tracks')
    xy=[np.ascontiguousarray(x,np.float64) for x in model.xy]
    if any(x.shape[1:]!=(2,) for x in xy):raise ValueError('Invalid features')
    sizes=np.array(list(map(len,xy)),np.int32)
    addresses=np.array([x.ctypes.data for x in xy],np.uintp)
    offsets=np.empty(m+1,np.int32)
    obs=np.empty((total,2),np.int32)
    uv=np.empty((total,2))
    args=(ids,lengths,sizes,addresses,offsets,obs,uv)
    rc=_native.pack(n,k,m,total,*(a.ctypes.data for a in args))
    if rc:raise ValueError(f'Native observation pack failed {rc}')
    pose=np.ascontiguousarray(np.column_stack((model.w2c[:,:,:3].reshape(-1,9),model.w2c[:,:,3])))
    return pose,model.intrinsics.copy(),model.xyz.copy(),obs,offsets,uv

class Profile:
    levels=staticmethod(pyramid7.levels)
    pack=staticmethod(pack)

    def __init__(self,name):
        if name not in PRESETS:raise ValueError(f'Unknown profile {name}')
        self.name=name
        self.preprocess=name in ('v6infra','infra')
        self.switch=128 if name in V6_MODES else 120
        if self.preprocess:
            from pyramid8 import levels
            self.levels=levels
        elif name in V6_MODES:
            from infra8 import native_levels
            self.levels=native_levels
            self.pack=j.plan_refinement

    def configure_sfm(self,a):
        if self.name=='plain6':return
        a.vector_top2=True
        if self.name=='v6infra':return
        a.feature_limits=(5120,3072)
        a.weighted=True
        if self.name=='detail':
            a.chunk=32
            a.early=3
            a.ba_steps=18
            a.five_point_overlap=.35
        else:
            a.chunk=40
            a.early=2
            a.ba_steps=17
            a.five_point_overlap=.4
            a.compact_graph=True

    def configure_training(self,o,model):
        if self.name in V6_MODES:return
        # The budget is a function of the input size, not the scene ID.
        # Keep 680 (the final split) and a full-size EMA tail after pruning.
        large=model.width*model.height>=1350000
        if self.name=='detail':
            o.iterations=955
            o.res_downscale_until_iter=[410,680] if large else [400,615]
            o.batch_size_until_iter=[750]
            o.lambda_l2=45 if large else 22
            if large:
                o.batch_sizes=[6,2]
                o.sh_degree_iterations=[60,180,330]
                o.lambda_opacity_entropy=.005
                o.scaling_lr_init=.025
                o.scaling_lr_final=.006
                o.position_lr_final=.000002
            return
        if large:
            o.iterations=895
            o.res_downscale_until_iter=[430,715]
            o.batch_sizes=[6,2]
            o.batch_size_until_iter=[715]
            o.lambda_l2=52
            o.sh_degree_iterations=[60,180,330]
            o.feature_lr=.003
            o.feature_rest_lr=.0008
            o.lambda_opacity_entropy=.025
        else:
            o.iterations=905
            o.batch_size_until_iter=[690]
            o.res_downscale_until_iter=[410,655]
            o.lambda_l2=22

        if self.name=='speed':
            o.iterations=850
            o.prune_iterations=[500,720]
            if large:
                o.batch_sizes=[5,2]
                o.batch_size_until_iter=[690]
                o.res_downscale_until_iter=[450,700]
                o.lambda_l2=58
            else:
                o.batch_size_until_iter=[670]
                o.res_downscale_until_iter=[420,650]
                o.lambda_l2=24

V6_MODES=('v6infra','infra','restore','plain6')
PRESETS=[*V6_MODES,'balanced','detail','speed']

def reconstruct(image_dir,*,preset='v6infra',eval_views=False):
    """Same (scene, updated_model, log) as joint6, with all cameras at input size."""
    profile=Profile(preset)
    return j.reconstruct(image_dir,profile=profile,resolution=1,
                         switch=profile.switch,eval_views=eval_views)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('scenes',nargs='*')
    p.add_argument('--preset',nargs='+',choices=PRESETS,default=['v6infra'])
    p.add_argument('--images-root',type=Path,help='Optional root of SCENE/images directories')
    p.add_argument('--repeat',type=int,default=1)
    for name in ('reference','check-pixels','save','preview','all-views','warmup'):
        p.add_argument('--'+name,action='store_true')
    args=p.parse_args()
    if not j.valid_name(args.tag) or args.repeat<1:p.error('Invalid tag or trial count')
    j.setup()
    init=clock()-j._boot
    print('init_seconds',init,flush=True)
    scenes=args.scenes or SCENES
    def request(name,tag,preset,warmup=False):
        profile=Profile(preset)
        flags=['--resolution','1','--switch',str(profile.switch)]
        for arg in ('reference','check_pixels','save','preview','all_views'):
            if getattr(args,arg) and not warmup:flags.append('--'+arg.replace('_','-'))
        opt=j.parse([tag,name,*flags])
        return j.run(name,tag,opt,profile=profile,images_root=args.images_root)['v6']
    if args.warmup:
        first=request(scenes[0],args.tag+'_first',args.preset[0],True)
        print('first_model_seconds',init+first['total'],flush=True)
    for trial in range(args.repeat):
        order=[scenes,scenes[::-1],scenes[len(scenes)//2:]+scenes[:len(scenes)//2]][trial%3]
        for preset in args.preset:
            tag=args.tag+('_'+preset if len(args.preset)>1 else '')+(str(trial+1) if args.repeat>1 else '')
            rows=[request(name,tag,preset) for name in order]
            print('RESULT',tag,sum(r['total']<2 for r in rows),len(rows),
                  *[round(mean(r[k] for r in rows),6) for k in ('sfm','prep','train','total','psnr','ssim') if k in rows[0]],flush=True)

if __name__=='__main__':
    try:main()
    finally:j.engine.close()
