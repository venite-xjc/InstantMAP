"""Build the pinned InstantGS CUDA training modules, excluding the Vulkan app.

Run from the InstantGS root, with build directories outside that checkout.
No source files in the upstream repository are changed.
"""
import os
from pathlib import Path
import runpy
import setuptools
from training_metrics import TrainingExtension

setup = setuptools.setup


def select_cuda_compilers():
    """Keep a Conda toolkit's GCC and sysroot together in this build process."""
    toolkit = os.environ.get('CUDA_HOME')
    if toolkit:
        binary = Path(toolkit) / 'bin'
        if (binary / 'x86_64-conda-linux-gnu-g++').is_file():
            os.environ['PATH'] = str(binary) + os.pathsep + os.environ['PATH']


def headless(**kwargs):
    cuda, context, loader = kwargs['ext_modules']
    if [m.name for m in (cuda, context, loader)] != [
        '_instantgs', 'instantgs_cuda_context', 'instantgs_image_loader'
    ]:
        raise RuntimeError('Unexpected InstantGS checkout revision')
    cuda.sources = [p for p in cuda.sources if not p.startswith('viewer/')]
    prefix = Path(os.environ.get('JPEG_PREFIX', '/usr'))
    loader.include_dirs = [str(prefix / 'include'), *loader.include_dirs]
    loader.library_dirs = [str(prefix / 'lib'), *loader.library_dirs]
    loader.runtime_library_dirs = [str(prefix / 'lib')]
    kwargs.update(cmdclass={'build_ext': TrainingExtension}, scripts=[])
    setup(**kwargs)


if __name__ == '__main__':
    select_cuda_compilers()
    setuptools.setup = headless
    runpy.run_path('setup.py', run_name='__main__')
