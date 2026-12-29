"""Only server-owned paths are allowed to contribute images to a continuation."""
import json
from pathlib import Path

from archive_images import pictures
from recording import ROOT, _CAPTURE_ID

HERE = ROOT.parent
EXTRA = HERE / 'supplements'
RUNS = HERE / 'offline_runs'


def archive(root, cid):
    if not isinstance(cid, str) or not _CAPTURE_ID.fullmatch(cid):
        raise ValueError('Invalid capture identifier')
    path = root / cid
    if root.is_symlink() or path.is_symlink() or (path/'capture.json').is_symlink():
        raise ValueError('Unexpected capture link')
    meta = json.loads((path/'capture.json').read_text())
    if (meta.get('format') != 'instantnvs-phone-v1' or meta.get('state') != 'saved'
            or meta.get('capture_id') != cid or meta['saved_images'] != meta['received']):
        raise ValueError('Incomplete camera input')
    paths = pictures(path)
    if len(paths) != meta['received']:
        raise ValueError('Unexpected image count')
    return paths


def sources(model):
    model = Path(model).resolve(strict=True)
    cid, _, leaf = model.relative_to(RUNS).parts
    if leaf != 'model':
        raise ValueError('Invalid archive location')
    data = model/'lineage.json'
    chain = json.loads(data.read_text())['captures'] if data.exists() else [cid]
    if not chain or chain[0] != cid or len(set(chain)) != len(chain):
        raise ValueError('Invalid continuation history')
    images = archive(ROOT, cid)
    for supplement in chain[1:]:
        images.extend(archive(EXTRA, supplement))
    if len(images) != json.loads((model/'run.json').read_text())['received']:
        raise ValueError('Incomplete model inputs')
    return chain, images

