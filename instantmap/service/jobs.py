"""Compatibility import for instantmap.system.jobs."""
import sys
from instantmap.system import jobs as _module
sys.modules[__name__] = _module
