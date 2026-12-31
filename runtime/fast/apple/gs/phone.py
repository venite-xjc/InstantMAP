"""Metal bindings used by the stock isolated phone rebuild worker."""
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import cv2
from ..reconstruct import reconstruct
from ..prepare import targets
from ..build.solve.guard import GeometryConstraints,enabled
from .adapter import JointScene,pyramid
from .train import fit
from .render import score


def solve_once(folder, options, frames):
    from pose_review import check_cameras,review
    if options['backend']!='instantgs':
        raise NotImplementedError('Only InstantGS is implemented in the Metal phone worker')
    from ..phone_cache import reading
    with reading(options.get('apple_reuse')) as reuse:
        model,log,packed,capture = reconstruct(Path(folder),training=True,reuse=reuse)
        if reuse is not None:
            print('Reused SIFT', reuse.stats, flush=True)
    del reuse
    check_cameras(model)
    constraints = GeometryConstraints() if enabled() else None
    start = perf_counter()
    with TemporaryDirectory(prefix='instantmap-phone-images-') as temp:
        images = pyramid(model,Path(folder),capture,Path(temp))
        scene = JointScene(model,packed,images,False)
        g,_,info,measured = fit(scene,start=start,quality='patches',constraints=constraints)
        scene.collect(measured,g)
        final = scene.refined
        exported = SimpleNamespace(gaussians=g,view_quality=scene.view_quality,cameras_extent=scene.extent)
        del scene,images
    log.update(sfm_review=review(final,frames),reproj=float(final.errors.mean()),
               constraints=constraints.history if constraints else [],backend='instantgs')
    log['v6'] = dict(iterations=info['steps'],train_views=info['training_views'],
                     test_views=info['holdout_views'],sfm=log['times']['total'],prep=info['prep_s'],
                     train=info['gs_s'],pose=info['camera_refinement']['solve_s'],
                     total=log['times']['total']+info['train_pipeline_s'])
    return exported,final,log


def measure(renderer, images, intrinsics, keys):
    from quality_scan import _decoded, _windows
    sink = renderer.gs.sink
    h,w = sink.height,sink.width
    keys = sink.frame_ids if keys is None else keys
    def read(i):
        bgr = cv2.imread(str(images[i]),cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape!=(h,w,3):
            raise ValueError(f'Missing or malformed camera image {i}')
        return bgr[:,:,::-1]
    rows,cells = [],[]
    batches = (x for _,x in _decoded(keys,read,h,w))
    index = iter(keys)
    for batch in targets(batches,w,h,intrinsics):
        for ref in batch[1]:
            rgb = renderer._draw(dict(frame=int(next(index)),width=w))[0]
            pixel = (rgb.astype('f2').astype('f').clip(0.,1.)*255+.5).astype('u1')
            rows.append(score(pixel.astype('f')/255.,ref))
            diff = pixel.transpose(2,0,1).astype('f') - ref
            cells.append(np.square(diff).reshape(3,12,h//12,16,w//16).mean((0,2,4)))
    if not np.isfinite(rows).all():
        raise ValueError('Invalid image metrics')
    p,s = np.asarray(rows).T
    return np.minimum(p,99.),s,_windows(np.stack(cells),255.**2)
