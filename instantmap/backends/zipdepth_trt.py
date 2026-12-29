"""Compatibility alias for the independent ZipDepth TensorRT runtime."""
import sys
from ..zipdepth import trt

sys.modules[__name__] = trt
