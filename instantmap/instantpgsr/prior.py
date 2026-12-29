"""Optional ZipDepth prior for the fused InstantPGSR backend.

Inference and fitting use only rectified *training* views. Native training
receives an FP16 disparity field per training UID, never a metric-depth label.
"""
import os
from time import perf_counter

from ..zipdepth.inference import BATCH, HEIGHT, WIDTH, get_engine, infer_maps
# Compatibility for callers of the original combined module.
from ..zipdepth.inference import ZIP, DIGEST, TorchGraph, available, load_model

_engine = get_engine


def align_maps(native,pred,model,rows,extent,fx_ndc,fy_ndc):
    """Calibrate inverse depth using rectified focal lengths in normalized coordinates."""
    import numpy as np
    import torch
    # model.ids maps SIFT observations to points. Keep order identical to the
    # UID assignment in joint6, never include a held-out image's depth map.
    def upload(a,dtype):
        return torch.from_numpy(np.ascontiguousarray(a,dtype=dtype)).to(pred.device,non_blocking=True)
    xyz=upload(model.xyz,np.float32)
    poses=upload(model.w2c[rows],np.float32)
    indices=upload(model.ids[rows],np.int32)
    coeff=native.pg_zip_align(pred,indices,xyz,poses,fx_ndc,fy_ndc,extent)
    return int((coeff.cpu().numpy()[:,0]>0).sum())


def multiscale_options(native, patch):
    """Opt-in for the fused kernel. An explicit zero always selects global only."""
    mode=os.environ.get("INSTANTPGSR_ZIP_MODE", "legacy")
    if patch == 0 or mode=="legacy":
        return None
    if mode!="multiscale":
        raise ValueError("INSTANTPGSR_ZIP_MODE must be legacy or multiscale")
    if not callable(getattr(native, "pg_zip_multiscale", None)):
        raise RuntimeError("Rebuild InstantPGSR to enable multiscale ZipDepth")
    local=float(patch if patch is not None else os.environ.get("INSTANTPGSR_ZIP_LOCAL", ".75"))
    plane=float(os.environ.get("INSTANTPGSR_ZIP_PLANE", "3."))
    coarse=float(os.environ.get("INSTANTPGSR_ZIP_COARSE", ".4"))
    if not (0 < local <= 1 and 0 <= plane <= 5 and 0 <= coarse <= 1):
        raise ValueError("Invalid ZipDepth multiscale weights")
    return dict(local=local, absolute=1.-local, plane=plane, coarse=coarse, scales=[16,32])


class Prior:
    def __init__(self,native,weight,progress,*,patch=None):
        supports_patch=callable(getattr(native, 'pg_zip_patch', None))
        if patch is not None and (type(patch) not in (float, int) or not 0 <= patch <= 1):
            raise ValueError('ZipDepth patch fraction must be in [0, 1]')
        self.multiscale=multiscale_options(native, patch)
        if patch is None:
            patch=.5 if supports_patch else 0.
        if patch > 0 and not supports_patch:
            raise RuntimeError('Rebuild InstantPGSR with scripts/build_instantpgsr.py to use ZipDepth patches')
        self.native=native
        self.progress=progress
        self.weight=weight
        self.patch=self.multiscale["local"] if self.multiscale else float(patch)
        self.metrics=None

    def __call__(self,scene,model):
        import torch
        self.native.pg_zipdepth_clear()
        self.progress('gs',.54,'ZipDepth')
        cams=scene.train_cameras
        first=cams.cameras[0]
        src=first.image_stack
        n=src.shape[0]
        if (n!=len(cams.indices) or not src.is_contiguous() or
            any(c.uid!=k or c.image_index!=k for k,c in enumerate(cams.cameras))):
            raise RuntimeError('ZipDepth requires ordered, shared training images')
        stream=torch.cuda.current_stream()
        stream.synchronize()
        begin=perf_counter()
        kind,engine=get_engine(src.device)
        stream.synchronize()
        start=perf_counter()
        maps=infer_maps(src,engine,device=src.device,prepare=self.native.pg_zip_input,restore_size=False)
        h,w=maps.shape[-2:]
        stream.synchronize()
        infer=perf_counter()
        # Normalized focal lengths stay fixed when training RGB and the
        # cropped prior have different pixel sizes from the SfM images.
        count=align_maps(self.native,maps,model,cams.indices,float(scene.cameras_extent),
                         1./first.tanfovx,1./first.tanfovy)
        if count==0:
            raise RuntimeError('No training camera has a reliable ZipDepth alignment. Disable ZipDepth for this input.')
        self.native.pg_zipdepth(maps,self.weight)
        if self.multiscale:
            opts=self.multiscale
            self.native.pg_zip_multiscale(opts["local"], opts["plane"], opts["coarse"])
        elif self.patch > 0:
            self.native.pg_zip_patch(self.patch)
        end=perf_counter()
        self.metrics=dict(backend=kind,cuda_graph=getattr(engine,'graph',None) is not None,model='ZipDepth Base',weight=self.weight,
                          patch=self.patch,train_views=n,aligned_views=count,rejected_views=n-count,
                          input_hw=[HEIGHT,WIDTH],cropped_hw=[h,w],batch=BATCH,
                          map_mb=maps.numel()*maps.element_size()/1.e6,
                          init_s=start-begin,infer_s=infer-start,align_s=end-infer,total_s=end-begin)
        if self.multiscale:
            self.metrics["multiscale"]=self.multiscale
