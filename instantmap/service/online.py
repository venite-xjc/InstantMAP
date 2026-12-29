"""Compatibility import for instantmap.system.online."""
import sys
from instantmap.system import online as _module
sys.modules[__name__] = _module
