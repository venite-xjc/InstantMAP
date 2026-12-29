import os
from pathlib import Path
import torch, _instantgs
from torch.utils.cpp_extension import BuildExtension,CppExtension
from setuptools import setup
def extension(name):return CppExtension('_gs_'+name,sources=[name+'.cpp'],
    include_dirs=[str(Path(__file__).resolve().parents[2]/'InstantGS'/'instantgs'),os.environ['CUDA_INC_PATH']],
    extra_link_args=[_instantgs.__file__],
    extra_compile_args=['-O1' if name=='refresh' else '-O2','-g0','-fvisibility=hidden' if name=='refresh' else '-fvisibility=default','-D__CUDA_NO_HALF_OPERATORS__','-D__CUDA_NO_HALF_CONVERSIONS__',
                        '-D__CUDA_NO_BFLOAT16_CONVERSIONS__','-D__CUDA_NO_HALF2_OPERATORS__'])
setup(name='onlinegs_append',ext_modules=[extension(k) for k in ['refresh','append']],cmdclass={'build_ext': BuildExtension})
