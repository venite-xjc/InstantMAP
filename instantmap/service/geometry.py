"""Compatibility import for instantmap.system.geometry."""
import sys
from instantmap.system import geometry as _module
sys.modules[__name__] = _module
