"""Compatibility import for the PGSR depth supervision adapter."""
import sys
from ..instantpgsr import prior as _module
sys.modules[__name__] = _module
