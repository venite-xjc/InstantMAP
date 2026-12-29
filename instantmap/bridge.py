"""Compatibility import for instantmap.system.bridge."""
import sys
from instantmap.system import bridge as _module
sys.modules[__name__] = _module
