"""Use the same stand-alone SfM implementation with the v9 image handoff."""
from pathlib import Path
import argparse
from . import joint9
import sfm10
from .joint9 import j

class Profile(joint9.Profile):
    def configure_sfm(self,a):
        a.unified10=True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('scenes',nargs='+')
    p.add_argument('--images-root',type=Path)
    for name in ('warmup','save','all-views','preview'):
        p.add_argument('--'+name,action='store_true')
    args=p.parse_args()
    j.setup()
    profile=Profile()
    if args.warmup:
        path=(args.images_root or j.BASE/'runs')/args.scenes[0]/'images'
        warm=j.reconstruct(path,profile=profile,resolution=1,eval_views=not args.all_views)
        del warm
    flags=['--'+k.replace('_','-') for k in ('save','all_views','preview') if getattr(args,k)]
    for name in args.scenes:
        opts=j.parse([args.tag,name,'--resolution','1','--switch','128',*flags])
        j.run(name,args.tag,opts,profile=profile,images_root=args.images_root)
if __name__=='__main__':
    try:main()
    finally:sfm10.close();j.engine.close()
