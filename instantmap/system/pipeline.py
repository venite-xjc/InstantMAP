"""Transactional job execution shared by the command line and single-GPU server."""
import contextlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

IMAGES = {'.jpg', '.jpeg', '.png'}
MOVIES = {'.mp4', '.mov', '.m4v', '.mkv', '.avi', '.webm'}


def check_distortion(mode, backend, weight):
    if weight is not None:
        if mode!='gs' or backend!='instantpgsr':
            raise ValueError('--pgsr-distortion requires --backend instantpgsr')
        if type(weight) not in (int, float) or not 0 <= weight <= 10:
            raise ValueError('--pgsr-distortion must be in [0,10]')


def zipdepth_options(mode, backend, enabled=False, weight=None, patch=None):
    """Keep optional supervision out of ordinary trainer calls and worker messages."""
    if type(enabled) is not bool:
        raise ValueError('ZipDepth requires a boolean switch')
    if not enabled:
        if weight is not None:
            raise ValueError('--zipdepth-weight requires --zipdepth')
        if patch is not None:
            raise ValueError('--zipdepth-patch requires --zipdepth')
        return {}
    if mode != 'gs' or backend != 'instantpgsr':
        raise ValueError('ZipDepth requires gs --backend instantpgsr')
    options = dict(zipdepth=True)
    if weight is not None:
        if type(weight) not in (int, float) or not 0 < weight <= 10:
            raise ValueError('ZipDepth weight must be greater than 0 and at most 10')
        options['zipdepth_weight'] = float(weight)
    if patch is not None:
        if type(patch) not in (int, float) or not 0 <= patch <= 1:
            raise ValueError('ZipDepth patch fraction must be in [0, 1]')
        # An explicit zero selects the pixel-only baseline. Omission uses
        # the native trainer's default, including on older installations.
        options['zipdepth_patch'] = float(patch)
    return options


@contextlib.contextmanager
def destination(output):
    # No partial model can appear under the requested directory, and existing
    # reconstructions are never overwritten. Both paths share a filesystem.
    output = Path(output).absolute()
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError(f'Choose a new or empty output directory: {output}')
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.instantmap-', dir=output.parent))
    try:
        yield tmp
        if output.is_symlink() or (output.is_dir() and any(output.iterdir())):
            raise FileExistsError(output)
        tmp.replace(output)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def sample(path, work, fps, width, progress):
    import cv2
    cap = cv2.VideoCapture(str(path))
    folder = work/'images'
    folder.mkdir()
    mapping = []
    try:
        rate = float(cap.get(cv2.CAP_PROP_FPS))
        if not cap.isOpened() or not math.isfinite(rate) or rate <= 0:
            raise ValueError('Video cannot be decoded or has no frame rate')
        total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        step = max(1.,rate/fps)
        frame = 0
        while cap.grab():
            if frame == round(len(mapping)*step):
                ok, image = cap.retrieve()
                if not ok:raise ValueError(f'Failed to decode frame {frame}')
                if len(mapping)>=4096:raise ValueError('More than 4096 samples. Reduce the sample FPS.')
                h,w = image.shape[:2]
                if width and w>width:
                    image=cv2.resize(image,(width,round(h*width/w)),interpolation=cv2.INTER_AREA)
                name=f'{len(mapping):08}.jpg'
                if not cv2.imwrite(str(folder/name),image,[cv2.IMWRITE_JPEG_QUALITY,96]):
                    raise IOError('Cannot write sampled video frame')
                mapping.append(dict(name=name,source_frame=frame,seconds=frame/rate))
                if len(mapping)%24==1:
                    progress('decode',min(.14,.14*frame/max(1,total)),f'{len(mapping)} frames')
            frame+=1
    finally:
        cap.release()
    (work/'frames.json').write_text(json.dumps(dict(source_fps=rate,frames=mapping)))
    return folder


def execute(source, output, *, mode, video=False, fps=5., width=0, backend='instantgs', geometry=False, pgsr_preset=None, pgsr_distortion=None,
            zipdepth=False, zipdepth_weight=None, zipdepth_patch=None, progress=lambda *args:None, review=None):
    options=zipdepth_options(mode,backend,zipdepth,zipdepth_weight,zipdepth_patch)
    if pgsr_preset is not None:
        options['pgsr_preset']=pgsr_preset
    if pgsr_distortion is not None:
        check_distortion(mode,backend,pgsr_distortion)
        options['pgsr_distortion']=pgsr_distortion
    source=Path(source).expanduser().resolve(strict=True)
    output=Path(output).expanduser().absolute()
    if mode not in ('sfm','gs') or not .05<=fps<=120 or (width and not 320<=width<=8192):
        raise ValueError('Invalid mode, sampling FPS or maximum width')
    started=time.monotonic()
    movie=source.is_file() and source.suffix.lower() in MOVIES
    if not movie and not source.is_dir():raise ValueError('Select an image directory or video')
    if output.resolve()==source:raise ValueError('Input and output must differ')
    with destination(output) as work:
        progress('decode',.01,source.name)
        images=sample(source,work,fps,width,progress) if movie else source
        files=[f for f in images.iterdir() if f.suffix.lower() in IMAGES and f.is_file()]
        if not 3<=len(files)<=4096:raise ValueError(f'Expected 3–4096 image files, found {len(files)}')
        from PIL import Image
        def dimensions(f):
            with Image.open(f) as im:
                return im.size
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as pool:
            sizes=list(pool.map(dimensions,files))
        shape=sizes[0]
        if len(set(sizes))!=1:raise ValueError('Mixed image dimensions')
        prep=time.monotonic()-started
        from .trainers import run
        def report(stage,value,detail=''):
            progress(stage,.15+.83*max(0.,min(1.,float(value))),detail)
        dest=work/'reconstruction' if movie else work
        # Movies own their sampled JPEGs. Their temporary extraction directory
        # must never be recorded as a permanent source, including on the CLI.
        if movie:
            options['review']=dict(review or {}, directory=None)
        elif review is not None:
            options['review']=review
        metrics=run(images,dest,mode=mode,video=video or movie,backend=backend,geometry=geometry,progress=report,**options)
        if movie:
            for p in dest.iterdir():
                p.replace(work/p.name)
            dest.rmdir()
        metrics.update(input_name=source.name,width=shape[0],height=shape[1],sample_s=prep,
                       wall_s=time.monotonic()-started,source_type='video' if movie else 'images')
        if review and 'input_name' in review:
            metrics.update(input_name=review['input_name'], source_type=review['source_type'])
        (work/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    progress('done',1.,output.name)
    return metrics
