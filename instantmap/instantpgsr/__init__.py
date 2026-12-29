"""Fused single-view plane supervision. Importing this module selects no native library."""
from .trainer import PlaneScene, activate, available, render_planes, save_planes, train

__all__ = ["train", "PlaneScene", "activate", "available", "render_planes", "save_planes"]
