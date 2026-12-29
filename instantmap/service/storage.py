"""Compatibility import for instantmap.system.storage."""
import sys
from instantmap.system import storage as _module
sys.modules[__name__] = _module
