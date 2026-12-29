"""Legacy streaming solver imports. New code uses instantmap.sfm.online."""
from instantmap.sfm.online.session import Clock, Config, Session, err2, matrices, poses, ptr
from instantmap.sfm.online.native import map_library
import numpy as np


def __getattr__(name):
    # Legacy scripts also imported these native runtime objects from stream.
    if name == "lib":
        return map_library()
    if name == "v10":
        import sfm10
        return sfm10
    if name in ("pc", "cv2", "select_pairs"):
        import pipeline
        return getattr(pipeline, name)
    raise AttributeError(name)
