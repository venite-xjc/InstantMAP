"""Reusable image-only structure from motion, independent of the GUI and InstantGS.

    model, measurements = reconstruct("images", video=False)
    write_colmap(model, "reconstruction/sparse/0")

The model contains SIMPLE_RADIAL intrinsics, world-to-camera matrices,
per-image feature positions and point associations, xyz, rgb and diagnostics.
All arrays reside on the CPU once reconstruction returns.
"""
from .offline import reconstruct, session, write_colmap

__all__ = ['reconstruct', 'write_colmap', 'session']
