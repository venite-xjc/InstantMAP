"""Minimal SfM-only distribution. No trainer, UI or service dependencies."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile


def main():
    parser = argparse.ArgumentParser(prog='python -m instantmap.sfm')
    parser.add_argument('-i', '--input', type=Path, required=True, help='Equal-size JPEG/PNG images')
    parser.add_argument('-o', '--output', type=Path, required=True, help='New output folder')
    parser.add_argument('--video', action='store_true', help='The images are an ordered sequence')
    parser.add_argument('--gpu', type=int, default=0)
    a = parser.parse_args()
    if a.gpu < 0:
        parser.error('Select a single GPU')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    if os.environ.get('SFM_BACKEND', 'cuda').strip().lower() == 'hip':
        os.environ['HIP_VISIBLE_DEVICES'] = str(a.gpu)
    from . import reconstruct, write_colmap
    dest = a.output.expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        parser.error('Choose a new output folder')
    dest.parent.mkdir(parents=True, exist_ok=True)
    model, metrics = reconstruct(a.input.expanduser(), video=a.video)
    temp = Path(tempfile.mkdtemp(dir=dest.parent, prefix='.sfm-'))
    try:
        write_colmap(model, temp / 'sparse' / '0')
        (temp / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
        temp.rename(dest)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == '__main__':
    main()
