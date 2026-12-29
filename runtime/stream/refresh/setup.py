"""Build only the optional refresh scratch adapter, linking the stock InstantGS."""
import os
from pathlib import Path

import torch
import _instantgs
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

root = Path(__file__).resolve().parents[2]
adapter = CppExtension(
    '_scratch', sources=['scratch.cpp'],
    include_dirs=[str(root / 'InstantGS' / 'instantgs'), os.environ['CUDA_INC_PATH']],
    extra_link_args=[_instantgs.__file__],
    extra_compile_args=['-O1', '-g0', '-fvisibility=hidden',
        '-D__CUDA_NO_HALF_OPERATORS__', '-D__CUDA_NO_HALF_CONVERSIONS__',
        '-D__CUDA_NO_BFLOAT16_CONVERSIONS__', '-D__CUDA_NO_HALF2_OPERATORS__'])
setup(name='refresh_scratch', ext_modules=[adapter], cmdclass={'build_ext': BuildExtension})
