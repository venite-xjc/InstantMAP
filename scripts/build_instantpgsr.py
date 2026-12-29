"""Build InstantPGSR without modifying the InstantGS checkout or installed extension.

The source fragments matched and adapted below come from InstantGS (Apache-2.0),
https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2.
InstantMAP adds plane rendering and geometric supervision to a separate source
copy under workspace/pgsr for local compilation only.
"""
import os
import sysconfig
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NATIVE = ROOT/'instantmap/instantpgsr/native'
OUT = ROOT/'workspace/pgsr'
BASE = Path(os.environ.get('INSTANTGS_ROOT', ROOT/'runtime/InstantGS')).resolve()
SRC = OUT/'build-src/instantgs'


def prepare():
    # Keep the upstream source out of the release. Match the pinned version
    # explicitly and refuse to silently drop a hook after upstream changes.
    if not (BASE/'instantgs/tensors.cpp').is_file():
        raise FileNotFoundError(f'Expected InstantGS sources in {BASE}. Check INSTANTGS_ROOT.')
    for f in (BASE/'instantgs').rglob('*'):
        if f.suffix in ('.h','.cpp','.cu','.cuh'):
            dst=SRC/f.relative_to(BASE/'instantgs')
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(f,dst)
    for f in NATIVE.iterdir():
        if f.suffix in ('.cu','.cuh','.h'):shutil.copy2(f,SRC/f.name)

    def patch(file,old,new):
        dst=SRC/file
        data=dst.read_text()
        if data.count(old)!=1:
            raise RuntimeError(f'Unexpected {file} layout. Use InstantGS e2a14b9.')
        dst.write_text(data.replace(old,new))
    def include(file,name='pgsr.h'):
        dst=SRC/file
        dst.write_text('#include "'+name+'"\n'+dst.read_text())
    # Preserve 24-5 usable forward nodes. The auxiliary pass uses up to 6 more.
    patch('common/launch_graph.h','kMaxRecords = 24','kMaxRecords = 30')
    patch('common/launch_graph.h','kMaxArgBytes = 704','kMaxArgBytes = 832')
    patch('training/execution.cpp','kBackwardRecordsMax = 5','kBackwardRecordsMax = 11')
    patch('training/adam.h','float ema_weight;', '''float ema_weight;
    float* pg_buffer = nullptr;
    const uint8_t* pg_image = nullptr;
    float pg_flat = 0, pg_normal = 0;
    int pg_view = 0, pg_phase = 0;''')
    patch('training/execution.h','int render_record = 0;', '''int render_record = 0;
    const std::vector<at::Tensor>* pg_targets = nullptr;''')
    include('tensors.cpp')
    patch('tensors.cpp','result.render_record}, std::move(projected_grads)', 'result.render_record, &call.loss_targets}, std::move(projected_grads)')
    patch('tensors.cpp','\tRasterizer::backward(cams, scene, image,', '''
    auto& pg = pgsr::options;
    AdamStep& update = optimizer.step;
    const int offset=int(update.adam_step)-pg.start;
    at::Tensor pg_storage;
    if (P>0 && pg.flatten>0)
        update.pg_flat=pg.flatten*B/(P*std::max(0.0001f,execution.depth_scale));
    if (P>0 && offset>=0 && pg.normal>0 && offset%pg.interval==0) {
        const int seq=offset/pg.interval;
        update.pg_view=seq%B;
        update.pg_phase=(seq*7+seq/16)%16;
        update.pg_normal=pg.normal*B;
        update.pg_image=c.pg_targets->at(update.pg_view).data_ptr<uint8_t>();
        pg_storage=at::empty({pgsr::scratch(P,W,H,true)},s.means3D.options().dtype(at::kFloat));
        update.pg_buffer=pg_storage.data_ptr<float>();
        ++pg.draws;
    }
    Rasterizer::backward(cams, scene, image,''')
    include('rasterizer/rasterizer.cpp')
    patch('rasterizer/rasterizer.cpp','\tBACKWARD::preprocessAndStep(B,', '''
    if (step.pg_buffer)
        pgsr::run(cams,scene,image,imgState.ranges,binningState.point_list,geomState.means2D_conic_opacity,
            &step,(Mean2DConicColorGrad*)dL_dmean2D_conic_color,dL_dopacity,stream,record,step.pg_buffer);
    BACKWARD::preprocessAndStep(B,''')
    patch('rasterizer/rasterizer.cpp','finishForwardChain(chain, at, pending);','''finishForwardChain(chain, at, pending);
    if constexpr (RENDER) {
        if (pgsr::preview)
            pgsr::run(cams,scene,image,imgState.ranges,binningState.point_list,geomState.means2D_conic_opacity,
                nullptr,nullptr,nullptr,stream,nullptr,pgsr::preview);
    }''')
    patch('rasterizer/backward_step.cu','#include "training/adam.cuh"','#include "training/adam.cuh"\n#include "plane_axis.cuh"')
    patch('rasterizer/backward_step.cu','const bool skip_main_update = visible_any && step.sparse != 0','const bool skip_main_update = visible_any && step.sparse != 0 && !step.pg_buffer')
    patch('rasterizer/backward_step.cu','float* scale_warp = scale_gradient_warp[warp];','''if (update && visible_any && (step.pg_buffer || step.pg_flat>0)) {
        pgsr::planeStep(idx,mean,activations.scale,R,activations.rotation,activations.rotation_inv_norm,
            activations.rotation_clamped, viewmatrix+16*image_indices.index[step.pg_view],
            step,result.mean_gradient,grad_scale,grad_rotation);
    }
    float* scale_warp = scale_gradient_warp[warp];''')
    include('interface/render.cpp')
    patch('interface/render.cpp','  py::class_<RenderState>', '''  raster.def("pg_config", [](int start,int period,float weight,float flatten) {
    if (start<1 || period<1 || weight<0 || flatten<0) throw py::value_error("invalid plane settings");
    pgsr::options={start,period,weight,flatten,0};
  });
  raster.def("pg_draws", [] {return pgsr::options.draws;});
  py::class_<RenderState>''')
    patch('interface/render.cpp','    .def("render_byte_images",','''    .def("render_planes", [](RenderState& state, const Camera& camera) {
      int P=state.parameters.xyz.size(0), W=camera.image_width,H=camera.image_height;
      if (!P) throw py::value_error("No Gaussians");
      auto buffer=at::empty({pgsr::scratch(P,W,H,false)},state.parameters.xyz.options().dtype(at::kFloat));
      struct Guard { ~Guard() {pgsr::preview=nullptr;} } guard;
      pgsr::preview=buffer.data_ptr<float>();
      auto rgb=state.render(camera,std::nullopt);
      return py::make_tuple(rgb,buffer.narrow(0,4LL*P,6LL*W*H));
    })
    .def("render_byte_images",''')


    if '--v1' not in sys.argv:
        from instantmap.instantpgsr.fusion import apply
        apply(SRC,patch,include)


def build():
    from build_instantgs import select_cuda_compilers
    from setuptools import setup
    from torch.utils.cpp_extension import CUDAExtension
    from training_metrics import TrainingExtension
    select_cuda_compilers()
    os.chdir(SRC.parent)
    files=sorted(str(p.relative_to(SRC.parent)) for p in SRC.rglob('*')
                 if p.suffix in ('.cpp','.cu') and p.name not in ('context.cpp','image_loader.cpp'))
    files.sort(key=lambda s:s.endswith('.cpp'))
    flags=['-O3','-ffp-contract=off','-D__CUDA_NO_HALF_OPERATORS__','-D__CUDA_NO_HALF_CONVERSIONS__',
           '-D__CUDA_NO_BFLOAT16_CONVERSIONS__','-D__CUDA_NO_HALF2_OPERATORS__']
    ext=CUDAExtension('_instantgs',files,include_dirs=[str(SRC)],
                      extra_compile_args={'nvcc':['-O3'],'cxx':flags})
    setup(name='instantpgsr',packages=[],ext_modules=[ext],cmdclass={'build_ext':TrainingExtension},
          script_args=['build_ext','--build-lib',str(OUT/'staged'),'--build-temp',str(OUT/'obj')])
    publish()


def publish():
    # Publish atomically. Existing processes can keep using their mapped binary.
    name = '_instantgs'+sysconfig.get_config_var('EXT_SUFFIX')
    dest = OUT/('lib-v1' if '--v1' in sys.argv else 'lib-fused' if '--candidate' in sys.argv else 'lib')
    dest.mkdir(exist_ok=True)
    from instantmap.system.capabilities import write_manifest
    manifest = write_manifest(OUT/'staged'/name, v1='--v1' in sys.argv)
    os.replace(OUT/'staged'/name, dest/name)
    os.replace(manifest, dest/manifest.name)


if __name__=='__main__':
    old = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in SRC.rglob('*') if p.is_file()}
    prepare()
    for p, (data, stamp) in old.items():
        if p.is_file() and data == p.read_bytes():
            os.utime(p, ns=(stamp, stamp))
    if '--prepare-only' not in sys.argv:build()
