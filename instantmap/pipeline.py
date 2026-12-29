"""Compatibility import for instantmap.system.pipeline."""
import sys
from instantmap.system import pipeline as _module
sys.modules[__name__] = _module
