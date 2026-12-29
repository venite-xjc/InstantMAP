"""Compatibility import for instantmap.instantgs.online."""
import sys
from instantmap.instantgs import online as _module
sys.modules[__name__] = _module
