"""Legacy name for the online SfM module."""
import sys

from instantmap.sfm.online import repair as _implementation

sys.modules[__name__] = _implementation
