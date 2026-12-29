"""Compatibility import for instantmap.system.capabilities."""
import sys
from instantmap.system import capabilities as _module
sys.modules[__name__] = _module
