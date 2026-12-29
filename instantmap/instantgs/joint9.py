"""v8/v9 use the same unmodified InstantGS installation and v6 schedule."""
import argparse
from pathlib import Path
from . import joint7
import sequence9
from .joint7 import j

class Profile(joint7.Profile):
    def __init__(self,*,video=False,fast=True,span=9,cap=4608,cyclic=False,focal=0.,
                 ba=True,gp=True,audit=False):
        super().__init__('v6infra')
        self.infra9=fast
        self.video=video
        self.video_kw=dict(span=span,cap=cap,cyclic=cyclic,focal=focal,fast=fast)
        self.ba,self.gp,self.audit=ba,gp,audit
        if fast:
            import bridge9
            # Profile.name controls the upstream feature and training schedules.
            # Keep the v6infra preset, including its feature limits.
            self.correct=bridge9.correct
    def configure_sfm(self,a):
        super().configure_sfm(a)
        if self.video:sequence9.configure_sfm(a,**self.video_kw)
        if self.infra9:
            a.infra9=True
            a.gp9=self.gp
            a.ba9=self.ba
            a.crosscheck=self.audit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('scene')
    p.add_argument('--video',action='store_true',help='time-ordered frames')
    p.add_argument('--loop',action='store_true',help='also score the two ends')
    p.add_argument('--focal',type=float,default=0.,help='initial estimate in pixels; zero for auto')
    p.add_argument('--span',type=int,default=9)
    p.add_argument('--cap',type=int,default=4608)
    p.add_argument('--images-root',type=Path)
    for f in ['baseline','original-ba','cpu-position','all-views','reference','save','preview','warmup']:
        p.add_argument('--'+f,action='store_true')
    args=p.parse_args()
    if not args.video and (args.loop or args.focal):p.error('Use --video for temporal pairing')
    j.setup()
    profile=Profile(video=args.video,fast=not args.baseline,span=args.span,cap=args.cap,
                    cyclic=args.loop,focal=args.focal,ba=not args.original_ba,gp=not args.cpu_position)
    if args.warmup:
        from time import perf_counter
        t=perf_counter()
        model=j.reconstruct((args.images_root or j.BASE/'runs')/args.scene/'images',profile=profile,
                            resolution=1,eval_views=not args.all_views)
        del model
        print('first request (excluded)',perf_counter()-t,flush=True)
    flags=['--'+f.replace('_','-') for f in ('all_views','save','preview','reference') if getattr(args,f)]
    opts=j.parse([args.tag,args.scene,'--resolution','1','--switch','128',*flags])
    j.run(args.scene,args.tag,opts,profile=profile,images_root=args.images_root)

if __name__=='__main__':
    try:main()
    finally:j.engine.close()
