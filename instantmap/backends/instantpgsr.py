"""Compatibility import for instantmap.instantpgsr."""
import sys
from instantmap import instantpgsr as _module
sys.modules[__name__] = _module
