"""Compatibility import for instantmap.system.worker."""
import sys
from instantmap.system import worker as _module
sys.modules[__name__] = _module
if __name__ == '__main__':
    _module.serve()
