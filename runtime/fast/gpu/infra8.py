"""v6 image preparation. Submit work when the final SfM intrinsics are ready."""
import random
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from instantgs import camera_upload
import shared_rgb
from joint6 import SharedImages


def native_levels(stack,scales):
    return camera_upload.downscale_camera_images([(stack,i) for i in range(len(stack))],scales)


class PreparedImages(SharedImages):
    """One request only. No views, random state or tensors persist across requests."""
    def __init__(self,opt,schedule,levels):
        super().__init__()
        self.evaluate=opt.eval
        self.scales=tuple(s for s,_ in schedule.resolution_schedule)
        self.resize=levels

    def on_cameras_ready(self,intrinsics,names):
        # Mirror the split and the two shuffles without advancing the real
        # sampler. Check the predicted order against both native CameraSets.
        rng=random.Random(0)
        rng.setstate(random.getstate())
        indices=sorted(range(len(names)),key=lambda i:Path(names[i]).stem)
        self.train=[idx for i,idx in enumerate(indices) if not self.evaluate or i%8]
        self.test=indices[::8] if self.evaluate else []
        rng.shuffle(self.train)
        rng.shuffle(self.test)
        self.names=tuple(names)
        self.intrinsics=intrinsics.copy()
        self.start=perf_counter()
        self.rgb,self.focal=shared_rgb.rectify(self.bgr,intrinsics,1,order=self.train+self.test)
        self.images=self.rgb[:len(self.train)]
        self.held=self.rgb[len(self.train):]
        self.pyramid=self.resize(self.images,self.scales)
        self.enqueued=perf_counter()

    def check(self,model):
        if tuple(model.names)!=self.names or not np.array_equal(model.intrinsics,self.intrinsics):
            raise RuntimeError('SfM cameras changed during triangulation')

    def check_split(self,scene):
        if (scene.train_cameras.indices!=self.train or scene.test_cameras.indices!=self.test):
            raise RuntimeError('Camera order changed during image preparation')


def packed_transforms(stacked,rotations):
    """Validate the native contiguous [16N | 3N | 9N] allocation before writing."""
    view,center=stacked
    n=len(view)
    base=view.data_ptr()
    if (view.dtype!=torch.float32 or not view.is_contiguous() or
        view.numel()!=16*n or not center.is_contiguous() or center.numel()!=3*n or
        center.data_ptr()!=base+64*n or view.untyped_storage().nbytes()!=112*n or
        view.storage_offset()!=0 or len(rotations)!=n or
        any(t.data_ptr()!=base+76*n+36*i or not t.is_contiguous() or t.numel()!=9
            for i,t in enumerate(rotations))):
        return None
    return view.as_strided((28*n,),(1,))


def copy_transforms(cameras,stacked,rows):
    dst=packed_transforms(cameras.stacked_transforms,[cam.view_rotation for cam in cameras.cameras])
    src=packed_transforms(stacked,[row[2] for row in rows])
    if dst is None or src is None:
        return False
    dst.copy_(src)
    return True
