"""Compatibility import for instantmap.instantgs."""
import sys
from instantmap import instantgs as _module
sys.modules[__name__] = _module
