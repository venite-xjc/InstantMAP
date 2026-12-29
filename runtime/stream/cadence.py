"""Compatibility import for instantmap.instantgs.cadence."""
import sys
from instantmap.instantgs import cadence as _module
sys.modules[__name__] = _module
