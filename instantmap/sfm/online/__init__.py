"""Incremental SfM for ordered BGR images with no trainer or service dependency.

Use Tracker for the mapping/tracking cadence, or Session for mapping frames
only. Importing the package does not initialize a GPU or any native solver.
"""
from .session import Config, Session, matrices
from .tracker import Frame, Tracker, snapshot
from ..colmap import write_colmap

__all__ = ["Config", "Frame", "Session", "Tracker", "matrices", "snapshot", "write_colmap"]
