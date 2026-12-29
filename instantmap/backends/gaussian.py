"""Compatibility import for instantmap.instantgs.gaussian."""
import sys
from instantmap.instantgs import gaussian as _module
sys.modules[__name__] = _module
