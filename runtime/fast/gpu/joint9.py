"""Compatibility import for instantmap.instantgs.joint9."""
import sys
if __name__ == '__main__':
    import runpy
    runpy.run_module('instantmap.instantgs.joint9', run_name='__main__')
else:
    from instantmap.instantgs import joint9 as _module
    sys.modules[__name__] = _module
