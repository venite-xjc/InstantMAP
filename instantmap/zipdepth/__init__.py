"""Standalone ZipDepth Base inference. Imports Torch only on first use."""
from .inference import available, estimate_inverse_depth

__all__ = ['available', 'estimate_inverse_depth']
