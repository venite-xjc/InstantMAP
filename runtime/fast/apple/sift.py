"""Apple implementation of the quantized feature bank in gpu/graph.cu."""
import ctypes as ct
from threading import Lock
import numpy as np
from .matcher import ROOT, P, F, I, library, check


class Detector:
    def __init__(self,width,height,capacity=6144,threshold=1.6):
        self._ptr=P()
        self.lock=Lock()
        if (any(not isinstance(i,(int,np.integer)) for i in [width,height,capacity])
            or not (64<=width<=1_000_000 and 64<=height<=1_000_000)
            or int(width)*int(height)>64_000_000 or not 32<=capacity<=8192
            or capacity%32 or not np.isfinite(threshold) or threshold<=0):
            raise ValueError('Invalid SIFT dimensions or threshold')
        self.width,self.height,self.k=int(width),int(height),int(capacity)
        lib=library()
        lib.im_detector.argtypes=[ct.c_char_p,I,I,I,F,ct.POINTER(P)]
        lib.im_extract.argtypes=[P,P,P,P,P,ct.POINTER(I)]
        lib.im_free_detector.argtypes,lib.im_free_detector.restype=[P],None
        check(lib.im_detector(bytes(ROOT),self.width,self.height,self.k,threshold,ct.byref(self._ptr)))

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self):
        with self.lock:
            if self._ptr:
                library().im_free_detector(self._ptr)
                self._ptr=P()

    def __del__(self):
        if getattr(self,'_ptr',None):
            self.close()

    def extract(self,rgb,*,metadata=False):
        """Return (pixel centers, zero-padded uint8 descriptors, RGB at features)."""
        rgb=np.asarray(rgb)
        if rgb.dtype!=np.uint8 or rgb.shape!=(self.height,self.width,3):
            raise ValueError('Expected RGB uint8 with detector image size')
        rgb=np.ascontiguousarray(rgb)
        pos=np.empty((self.k,2),'f')
        desc=np.empty((self.k,128),'u1')
        extra=np.empty((self.k,4),'f') if metadata else None
        n=I()
        with self.lock:
            if not self._ptr:
                raise RuntimeError('Detector closed')
            check(library().im_extract(self._ptr,rgb.ctypes.data,pos.ctypes.data,
                  desc.ctypes.data,extra.ctypes.data if metadata else None,ct.byref(n)))
        xy=pos[:n.value]
        if not np.isfinite(xy).all():
            raise RuntimeError('Nonfinite Metal SIFT coordinates')
        x,y=np.clip(xy.astype('i4'),0,(self.width-1,self.height-1)).T
        data=xy.astype('f8'),desc,rgb[y,x]
        return data+(extra[:n.value],) if metadata else data
