"""Reuse the original solver rather than teaching Linux modules about macOS.

The CUDA-only import side effects live outside the extracted functions.
Preserve the FP64 algebra and translate the per-thread indices at build time.
Fail the build on a changed boundary instead of compiling an incomplete solver.
"""
import shutil
from build_policy import gpu, base, functions

dest=base/'build/solve'
dest.mkdir(exist_ok=True,parents=True)
for name in ('direct','tri9','tri_async','fast_pose','bearing10','motion10',
             'resect10','memory_model','bundle'):
    if name=='bundle':
        text=(gpu/'bundle.py').read_text()
        text=text.replace('"CUDA LM"','"Apple CPU FP64 LM"').replace('GPU BA returned','Apple BA returned')
        (dest/'bundle.py').write_text(text)
    else:
        shutil.copyfile(gpu/f'{name}.py',dest/f'{name}.py')
(dest/'pipeline.py').write_text("from pathlib import Path\nROOT=Path(__file__).resolve().parent\n"
    "import pycolmap as pc\nfrom runtime.fast.apple.build.selection import select_pairs\n")
(dest/'geometry9.py').write_text("from runtime.fast.apple.build.geometry import Edges\n")
shutil.copyfile(gpu.parent/'export_model.py',dest/'export_model.py')
(dest/'sequence.py').write_text("from operator import index\nimport numpy as np\n"+
    functions('sequence9.py',['configure_sfm','ordered','_candidates'])+'\n')
guard = '''import cv2, os
import numpy as np
from types import SimpleNamespace
from runtime.fast.apple.gs.constraints import _run
'''
guard += functions('../../stream/onlinegs/stability.py',['depth_grid'])+'\n'
guard += functions('../../stream/geometry_filter.py',['enabled','apply_filter','GeometryConstraints','live_limit'])
(dest/'guard.py').write_text(guard+'\n')
preamble = '''# Generated from gpu/sfm10.py by build_solver.py
from copy import copy
import ctypes as ct
import numpy as np
import pipeline as engine
import bearing10, bundle, direct, fast_pose, resect10, memory_model, tri9
from instantmap.sfm.offline import coupling, recovery
'''
(dest/'solver.py').write_text(preamble+functions('sfm10.py',['orient','tracks','solve'])+'\n')

# Reuse the v9 CPU diagnostics with the native sorted observation layout.
source=(gpu/'bridge9.py').read_text()
(dest/'correction.py').write_text('from dataclasses import replace\nfrom pathlib import Path\n'
    'import ctypes as ct\nimport numpy as np\n'+source[source.index('_errors=ct.CDLL'):])


def region(source,start,stop):
    i=source.index(start)
    return source[i:source.index(stop,i)]


def replace_once(s,old,new):
    if s.count(old)!=1:
        raise RuntimeError(f'CUDA interface changed: {old!r}')
    return s.replace(old,new)


def generate_pose():
    src=(gpu/'pose.cu').read_text()
    types=region(src,'using Vec=','template<bool adaptive>').replace('__device__ ','')
    accum=region(src,'        double A[27]', '        for(int j=0;j<27;j++)')
    accum=replace_once(accum,'offsets[i]+t;k<end;k+=128','offsets[i];k<end;++k')
    update=region(src,'            double H[6][6]', '        __syncthreads();\n        if constexpr(adaptive)')
    update=replace_once(update,'            for(int a=0;a<27;a++)A[a]=sums[0][a]+sums[1][a]+sums[2][a]+sums[3][a];','')
    body='''template<bool adaptive>
static void fit(int i,Pose *poses,const int* offsets,const float4 *uv,double threshold,
                int* valid,int* updates,double epsilon) {
    Pose p=poses[i];
    bool done=false;
    for(int iter=0;iter<=8;++iter){
'''+accum+'        {\n'+update+'''        if constexpr(adaptive){if(done)iter=7;}
    }
    int votes=0;
    for(int k=offsets[i];k<offsets[i+1];++k) votes+=valid[k];
    const int sign=votes<0?-1:1;
    for(int k=offsets[i];k<offsets[i+1];++k) valid[k]=valid[k]==sign;
    p.t=double(sign)*p.t;poses[i]=p;
}
'''
    (dest/'pose_math.inc').write_text(types+body)


def generate_ba(source,stop,target):
    src=source.read_text()
    body=region(src,'using V=double3;', stop)+region(src,'__device__ V rotate(V v,V omega)', '#define CHECK')
    for kernel,idx in [('linearize','k'),('damp','t'),('step_cameras','c')]:
        body=replace_once(body,'__global__ void '+kernel+'(','static inline void '+kernel+'(int '+idx+',')
        body=replace_once(body,'    int '+idx+'=blockIdx.x*blockDim.x+threadIdx.x;\n','')
    (dest/target).write_text(body.replace('__device__ ','').replace('atomicAdd(','addTo('))


generate_pose()
generate_ba(gpu/'ba.cu','#ifdef SCHUR9','ba_math.inc')
generate_ba(gpu/'../../stream/localba/ba.cu','#include "schur9.cuh"','stream_ba_math.inc')


def generate_live():
    # Keep the production camera-ID, pose and calibration transaction.
    # The host arrays are already the backing store on a unified-memory Mac.
    src=functions('../../stream/gssink/__init__.py',['CameraSink'])
    methods=region(src,'    def _validate(', '    def bind_target(')
    for op in ('self._packed.copy_(self._host, non_blocking=True)',
               'torch.cuda.current_stream(self.device).synchronize()'):
        methods=replace_once(methods,'        '+op+'\n','')
    text=('import numpy as np\nfrom ..selection import camera_focal\n'
          'from collections import namedtuple\n'
          'Camera=namedtuple("Camera","uid image_height image_width world_view_transform '
          'camera_center view_rotation tanfovx tanfovy image_stack image_index original_image")\n'
          'class CameraPolicy:\n'+methods)
    text+=functions('../../stream/onlinegs/__init__.py',['seeds','world_motion'])+'\n'
    text+=functions('../../stream/onlinegs/history.py',['Replay'])+'\n'
    text+=functions('../../stream/onlinegs/warp.py',['rotations','centers','depth_scale'])+'\n'
    warp=functions('../../stream/onlinegs/warp.py',['warp'])
    text+=region(warp,'def warp(','    p=gs.g.gaussian_parameters').replace('def warp(','def elastic(')+(
        '    gs.g.transport(table,old_K,k,gs.sink.width,gs.sink.height)\n    return basis\n')
    text+=live_trainer()+mapper_policy()
    # BA-only publications carry no input timestamp. Exclude absent samples
    # before the original reducer so they do not become NaN in run.json.
    stats=functions('../../stream/onlinegs/save.py',['stats'])
    text+=replace_once(stats,'v=np.asarray(values,np.float64)',
                       'v=np.asarray([x for x in values if x is not None],np.float64)')+'\n'
    text+=export_policy()+pickup_policy()
    compile(text,'live_policy.py','exec')
    (dest/'live_policy.py').write_text(text)


def live_trainer():
    # Compile the original publication and budget decisions, replacing only
    # tensor operations, native storage calls and optimizer submission.
    src=functions('../../stream/onlinegs/__init__.py',['OnlineGS'])
    init=region(src,'    def __init__(', '    @torch.no_grad()')
    init=replace_once(init,'        self.opt=options()\n        self.schedule=training_schedule(self.opt)\n','')
    init=replace_once(init,'        self.bg=torch.zeros(3,device=sink.device)\n','')
    update=region(src,'    def update(', '    def render_for_error(')
    update=replace_once(update,'                    from .warp import warp as elastic\n','')
    update=replace_once(update,'deform(self.g,old,cur,units)','self.deform(motion,units)')
    update=replace_once(update,region(update,'                if self._state is not None:', '                self.extent=min('),'')
    update=replace_once(update,'\n                self.plan=self.schedule.compile(self.opt,self.extent)\n','\n')
    update=replace_once(update,region(update,'                    self.plan=self.schedule.compile(', '                    self.first_count=n'),
                        '                    self.initialize(xyz,rgb)\n')
    update=replace_once(update,region(update,'                    p=instantgs.gaussian_model.', '                    self.added+=n'),
                        '                    self.append(xyz,rgb,poses[-1],units)\n')
    update=replace_once(update,'        if n or warp:torch.cuda.current_stream().synchronize()\n','')
    update=replace_once(update,'len(self.g.get_xyz)','self.g.n')
    step=region(src,'    def step(', '    @torch.no_grad()')
    step=step.replace('len(self.g.get_xyz)','self.g.n')
    step=replace_once(step,'state,images=self._batch(n)',
        "images=list(self.replay.batches(self.train,n,self.iter,getattr(self,'replay_history',False)))")
    step=replace_once(step,region(step,'                state.train_step(i)','                self.replay.submitted(done)'),
                      '                self.draw(i,images[done])\n')
    step=replace_once(step,'            torch.cuda.current_stream().synchronize()\n','')
    step=replace_once(step,'        state.finalize_training()\n','')
    step=replace_once(step,'            from .stability import project\n            project(self,.85)',
                      '            self.g.project_live(.85)\n            self.projections+=1')
    step=replace_once(step,'        self.state_mem=max(self.state_mem,int(state.state_buffer_bytes))\n        del state',
                      "        self.state_mem=max(self.state_mem,self.g.metrics()['metal_peak_bytes'])")
    return ('from pathlib import Path\nfrom time import perf_counter as clock\nclass StreamPolicy:\n'+
            init+update+step)


def pickup_policy():
    path='../../stream/pickup_gs.py'
    src=functions(path,['PickupGS'])
    text=functions(path,['_anchors','_MixedViews'])
    # The public UIDs are permanent. Only local training slots wrap around.
    insert=region(src,'    def _insert(', '    @torch.no_grad()')
    insert=replace_once(insert,'extend(gs, sample, key)','self.extend(sample,key)')
    insert=replace_once(insert,'_gs_append.patch(gs.g.training_storage, torch.as_tensor(rows, device=sink.device))',
                        'self.append_patch(rows)')
    push=region(src,'    def push(', '    @torch.no_grad()')
    push=replace_once(push,region(push,'        raw = torch.as_tensor(', '        key = self._old'),'')
    push=replace_once(push,'        sink._target[key].copy_(target[0])',
                      '        sink.ingest(key,bgr)\n        sink._versions.pop(key,None)')
    push=replace_once(push,'        sink._cache[key] = sink.bind_target(key, sink._target, key, sink.calib_revision)\n','')
    tick=region(src,'    def tick(', '    @torch.no_grad()')
    return ('\nfrom types import SimpleNamespace\nfrom time import perf_counter\n'+text+
            '\nclass PickupPolicy:\n'+insert+push+tick)


def export_policy():
    src=functions('../../stream/onlinegs/save.py',['finish'])
    src=replace_once(src,region(src,'    scene=SimpleNamespace','    rows=[]'),
        '    start=clock()\n    gs.save_model(out/"onlinegs.ply")\n    saved=clock()\n'
        '    scores=dict(PSNR=[],SSIM=[])\n')
    src=replace_once(src,region(src,'        img=engine.render_byte_images','        name=f'),
        '        pred=gs.pixels(t).transpose(1,2,0)\n'
        '        ref=cam.original_image.transpose(1,2,0)\n'
        '        p,v=gs.quality(pred,cam.original_image)\n'
        "        scores['PSNR'].append(p)\n        scores['SSIM'].append(v)\n"
        '        if t not in select:continue\n        pred,ref=pred[:,:,::-1],ref[:,:,::-1]\n')
    src=replace_once(src,'    scores=metric.per_view_scores()',
                     '    scores={k:np.array(v) for k,v in scores.items()}')
    return 'import cv2,json\n'+src+'\n'


def mapper_policy():
    # Share camera publication, exposure budgets, probes and final guard.
    src=functions('../../../instantmap/instantgs/online.py',['Mapper'])
    commit=region(src,'    def commit(','    @torch.no_grad()')
    commit=replace_once(commit,'int(gs.conflicts.item())','int(gs.conflicts)')
    tick=region(src,'    def train_slice(','    def freeze_preview(')
    tick=tick.replace('    @torch.no_grad()\n','')
    tick=replace_once(tick,'            from onlinegs.coverage import extend\n','')
    tick=replace_once(tick,'count=extend(gs,self.last,i)','count=self.extend(self.last,i)')
    for line in ['from onlinegs.stability import clean','from geometry_filter import live_limit']:
        tick=replace_once(tick,'            '+line+'\n','')
    end=region(src,'    def finalize(', '    @torch.no_grad()')
    end=replace_once(end,'        from onlinegs import _gs_append\n','')
    end=replace_once(end,'backup=_gs_append.copy_params(gs.g.gaussian_parameters)','backup=gs.g.read()')
    end=replace_once(end,'        from onlinegs.stability import clean,project\n','')
    end=replace_once(end,'        project(gs)\n','        gs.g.project_live(1.)\n')
    end=replace_once(end,'        project(gs,.7)','        gs.g.project_live(.7)')
    end=replace_once(end,region(end,'        if gs._state is not None:', '        del backup'),
                     '        self.seal(None if accepted else backup)\n')
    end=replace_once(end,'        torch.cuda.current_stream().synchronize()\n','')
    clean=functions('../../stream/onlinegs/stability.py',['clean'])
    clean=clean[:clean.index('    p=gs.g.gaussian_parameters')]+(
        '    gs.conflicts=(gs.conflicts or 0)+gs.g.clean(T,np.stack(depths),gs.sink.width,gs.sink.height,gs.sink.focal)\n'
        '    gs.sweeps+=1\n')
    return ('\nfrom .guard import live_limit,depth_grid\nfrom instantmap.sfm.online import matrices\n'+
            clean+'\nclass MapperPolicy:\n'+commit+tick+end)


def generate_transport():
    # Reuse the actual top-four frusta, lens inversion and blend from deform.cu.
    src=(gpu/'../../stream/onlinegs/deform.cu').read_text()
    structs=region(src,'struct View {','__global__ void adjust(')
    structs=structs.replace('struct View','struct LiveView').replace('__device__ ','').replace(
        'dotr(const float*','dotr(device const float*')
    body=region(src,'    constexpr int L=', 'extern "C" int transport(')
    body=body.replace('const View &v','device const LiveView &v')
    body=body.replace('fmaxf(','max(').replace('logf(','log(').replace('rsqrtf(','rsqrt(')
    body=replace_once(body,'    float *dst=out+8*i;', '    float dst[8];')
    body=replace_once(body,'        return;\n    }\n    dst[0]=x1/sum;', '    }else{\n    dst[0]=x1/sum;')
    text=structs+'''kernel void liveWarp(device Gaussian *rows [[buffer(0)]],
                       device const LiveView *views [[buffer(1)]],
                       constant uint2 &shape [[buffer(2)]],
                       constant float *lens [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if(i>=shape.x)return;
    int m=int(shape.y);
    float hx=lens[0],hy=lens[1],ratio=lens[2],k0=lens[3],k1=lens[4];
    float3 p=rows[i].pos.xyz;
'''+body+'''
    rows[i].pos.xyz=float3(dst[0],dst[1],dst[2]);
    rows[i].logs.xyz+=dst[3];
    float3 b=float3(dst[5],dst[6],dst[7]);
    float4 q=rows[i].quat;
    rows[i].quat=float4(dst[4]*q.x-dot(b,q.yzw),dst[4]*q.yzw+q.x*b+cross(b,q.yzw));
}
'''
    src=(gpu/'../../stream/onlinegs/coverage.cu').read_text()
    body=region(src,'    int u=10*(', 'extern "C" int fill_seeds')
    body=body.replace('float *r=result','device float *r=result').replace('float3 p=points[j]','float3 p=float3(points[j])')
    body=body.replace('fabsf(','abs(').replace('fmaxf(','max(').replace('fminf(','min(').replace('logf(','log(')
    text+='''
kernel void liveCoverage(device const packed_float3 *points [[buffer(0)]],
                         device const float *pose [[buffer(1)]],
                         device const uchar *image [[buffer(2)]],
                         device const uchar *rendered [[buffer(3)]],
                         device float *result [[buffer(4)]],
                         constant int4 &shape [[buffer(5)]],constant float2 &lens [[buffer(6)]],
                         uint id [[thread_position_in_grid]]) {
    int i=int(id),w=shape.x,h=shape.y,n=shape.z,key=shape.w,sx=(w+9)/10;
    float f=lens.x,units=lens.y;
'''+body
    (dest/'transport.metal').write_text(text)


generate_live()
generate_transport()
