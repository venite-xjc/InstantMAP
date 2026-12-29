"""One session-owned nvJPEG encoder. The native renderer emits planar RGB8."""
import ctypes as ct
from pathlib import Path
import os
import torch

P,I,S=ct.c_void_p,ct.c_int,ct.c_size_t

class _Image(ct.Structure):
    _fields_=[('channel',P*4),('pitch',S*4)]

def _load():
    paths=['libnvjpeg.so.12', '/usr/local/cuda/lib64/libnvjpeg.so.12']
    if os.getenv('CUDA_HOME'):
        paths.append(str(Path(os.environ['CUDA_HOME'])/'lib64/libnvjpeg.so.12'))
    for path in paths:
        try:
            return ct.CDLL(path)
        except OSError:
            pass
    raise OSError("nvJPEG not found")

def _check(code):
    if code:raise RuntimeError(f'nvJPEG failed, status {code}')

class Encoder:
    def __init__(self):
        self.h,self.state,self.params=P(),P(),P()
        self.host=self.aligned=None
        a=self.lib=_load()
        for name,args in {
            'CreateSimple':[P], 'EncoderStateCreate':[P,P,P],
            'EncoderParamsCreate':[P,P,P], 'EncoderParamsSetSamplingFactors':[P,I,P],
            'EncoderParamsSetQuality':[P,I,P], 'EncodeGetBufferSize':[P,P,I,I,P],
            'EncodeImage':[P,P,P,P,I,I,I,P], 'EncodeRetrieveBitstream':[P,P,P,P,P],
            'EncoderParamsDestroy':[P], 'EncoderStateDestroy':[P], 'Destroy':[P]
        }.items():
            getattr(a,'nvjpeg'+name).argtypes=args
        self.quality=None
        stream=torch.cuda.current_stream().cuda_stream
        try:
            _check(a.nvjpegCreateSimple(ct.byref(self.h)))
            _check(a.nvjpegEncoderStateCreate(self.h,ct.byref(self.state),stream))
            _check(a.nvjpegEncoderParamsCreate(self.h,ct.byref(self.params),stream))
            _check(a.nvjpegEncoderParamsSetSamplingFactors(self.params,2,stream)) # 4:2:0
        except Exception:
            self.close()
            raise

    def encode(self,image,quality):
        if not (image.is_cuda and image.dtype==torch.uint8 and image.is_contiguous()
                and image.ndim==3 and image.shape[0]==3):
            raise ValueError('Expected CUDA uint8 CHW')
        _,height,width=image.shape
        st=torch.cuda.current_stream(image.device)
        stream=st.cuda_stream
        a=self.lib
        if self.quality!=quality:
            _check(a.nvjpegEncoderParamsSetQuality(self.params,quality,stream))
            self.quality=quality
        length=S()
        _check(a.nvjpegEncodeGetBufferSize(self.h,self.params,width,height,ct.byref(length)))
        if self.host is None or self.host.numel()<length.value:
            self.host=torch.empty(length.value,dtype=torch.uint8,device='cpu',pin_memory=True)
        ptr=self.host.data_ptr()
        # nvJPEG 12 uses vector loads in planar RGB conversion. An arbitrary
        # preview width (e.g. 801) can misalign both rows and plane starts.
        # Keep the requested pixel size and provide a padded row pitch.
        pitch=(width+15)//16*16
        if pitch!=width:
            if self.aligned is None or self.aligned.shape!=(3,height,pitch):
                self.aligned=torch.empty((3,height,pitch),dtype=image.dtype,device=image.device)
            self.aligned[:,:,:width].copy_(image)
            image=self.aligned
        planes=_Image()
        for i in range(3):
            planes.channel[i]=image.data_ptr()+i*pitch*height
            planes.pitch[i]=pitch
        _check(a.nvjpegEncodeImage(self.h,self.state,self.params,ct.byref(planes),3,width,height,stream))
        _check(a.nvjpegEncodeRetrieveBitstream(self.h,self.state,ptr,ct.byref(length),stream))
        st.synchronize()
        if not 0<length.value<=self.host.numel():
            raise RuntimeError('Invalid nvJPEG bitstream length')
        return ct.string_at(ptr,length.value)

    def close(self):
        if self.params:self.lib.nvjpegEncoderParamsDestroy(self.params)
        if self.state:self.lib.nvjpegEncoderStateDestroy(self.state)
        if self.h:self.lib.nvjpegDestroy(self.h)
        self.params=self.state=self.h=self.host=self.aligned=None

