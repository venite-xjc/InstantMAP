"""Validated desktop settings for one post-capture solve, isolated from live GS."""
import json
import logging
import os

from instantmap.instantpgsr.trainer import DEFAULT_ZIPDEPTH_WEIGHT
from instantmap.system.pipeline import check_distortion, zipdepth_options

ENV = 'INSTANTMAP_PHONE_REFIT'


def normalize(value):
    if not isinstance(value, dict) or value.get('backend') not in ('instantgs', 'instantpgsr'):
        raise ValueError('Unknown phone trainer')
    backend = value['backend']
    if 'pgsr_distortion' in value:
        if value['pgsr_distortion'] is None:
            raise ValueError('Invalid distortion weight')
        check_distortion('gs', backend, value['pgsr_distortion'])
    if 'zipdepth_weight' in value and value['zipdepth_weight'] is None:
        raise ValueError('Invalid ZipDepth weight')
    if 'zipdepth_patch' in value and value['zipdepth_patch'] is None:
        raise ValueError('Invalid ZipDepth patch fraction')
    prior = zipdepth_options('gs', backend, value.get('zipdepth', False), value.get('zipdepth_weight'),
                             value.get('zipdepth_patch'))
    if backend == 'instantgs':
        if 'pgsr_preset' in value:
            raise ValueError('InstantGS has no plane preset')
        return dict(backend=backend)
    preset = value.get('pgsr_preset', 'fast')
    if preset not in ('fast', 'full'):
        raise ValueError('Invalid plane preset')
    if prior:
        prior.setdefault('zipdepth_weight', DEFAULT_ZIPDEPTH_WEIGHT)
    if 'pgsr_distortion' in value:
        prior['pgsr_distortion'] = float(value['pgsr_distortion'])
    return dict(backend=backend, pgsr_preset=preset, zipdepth=False) | prior


def validate(value, pgsr):
    from instantmap.system.capabilities import zipdepth_status
    options = normalize(value)
    if options['backend'] == 'instantpgsr':
        if not pgsr or options['pgsr_preset'] not in pgsr.presets:
            raise ValueError('InstantPGSR v2 unavailable')
        pgsr.check_weights(options)
        if options.get('zipdepth_patch') and not pgsr.patch:
            raise ValueError('Rebuild InstantPGSR with scripts/build_instantpgsr.py to use ZipDepth patches')
        if options['zipdepth'] and zipdepth_status(pgsr) != 'ready':
            raise ValueError('ZipDepth unavailable')
    return options


def restore(path, pgsr):
    try:
        return validate(json.loads(path.read_text()), pgsr)
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        logging.warning('Stored phone trainer unavailable. Using the default for this installation.')
    if pgsr and 'fast' in pgsr.presets:
        return normalize(dict(backend='instantpgsr'))
    return dict(backend='instantgs')


def selected():
    return normalize(json.loads(os.environ[ENV])) if ENV in os.environ else dict(backend='instantgs')


def activate():
    options = selected()
    if options['backend'] == 'instantpgsr':
        from instantmap.instantpgsr import activate as select_planes
        select_planes()
    return options
