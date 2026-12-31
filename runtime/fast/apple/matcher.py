"""The packed result has the layout consumed by InstantMAP's geometric verifier."""
import ctypes as ct
from pathlib import Path
from functools import lru_cache
import threading
import numpy as np

ROOT = Path(__file__).resolve().parent
P, I, F = ct.c_void_p, ct.c_int, ct.c_float


@lru_cache(maxsize=1)
def library():
    path = ROOT / 'build/libinstantmap_apple.dylib'
    if not path.exists():
        raise RuntimeError(f'Build the Apple front end with make -C {ROOT}')
    lib = ct.CDLL(str(path))
    lib.im_create.argtypes = [ct.c_char_p, ct.POINTER(P)]
    lib.im_destroy.argtypes, lib.im_destroy.restype = [P], None
    lib.im_error.argtypes, lib.im_error.restype = [], ct.c_char_p
    lib.im_name.argtypes, lib.im_name.restype = [P], ct.c_char_p
    lib.im_bank.argtypes = [P,P,I,I]
    lib.im_slot.argtypes = [P,P,I,I]
    lib.im_read_bank.argtypes = [P,P,ct.c_size_t]
    lib.im_match.argtypes = [P,P,I,I,F,I,P]
    lib.im_match_prefix.argtypes = [P,P,I,I,F,P,P]
    return lib


def check(rc):
    if rc:
        raise RuntimeError(library().im_error().decode())


class Matcher:
    """A per-scene bank. Serialize access within a scene, including close."""
    def __init__(self):
        self._lock = threading.RLock()
        self._ptr = P()
        self.shape = None
        check(library().im_create(bytes(ROOT), ct.byref(self._ptr)))
        self.device = library().im_name(self._ptr).decode()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self):
        with self._lock:
            if self._ptr.value:
                library().im_destroy(self._ptr)
                self._ptr = P()
                self.shape = None

    def __del__(self):
        if getattr(self,'_ptr',None):
            self.close()

    def upload(self, descriptors):
        with self._lock:
            if not self._ptr:
                raise RuntimeError('Matcher closed')
            x = np.asarray(descriptors)
            if (x.dtype != np.uint8 or x.ndim != 3 or x.shape[2]!=128 or not
                (2<=len(x)<=4096 and 32<=x.shape[1]<=8192 and x.shape[1]%32==0)):
                raise ValueError('Expected uint8 [2..4096, 32..8192 in multiples of 32, 128]')
            x = np.ascontiguousarray(x)
            check(library().im_bank(self._ptr,x.ctypes.data,*x.shape[:2]))
            self.shape = x.shape

    def update_slot(self,index,descriptors):
        """Replace an existing slot or append the next contiguous slot."""
        with self._lock:
            if not self._ptr:
                raise RuntimeError('Matcher closed')
            n = self.shape[0] if self.shape else 0
            x = np.ascontiguousarray(descriptors)
            if (not isinstance(index,(int,np.integer)) or not 0<=index<=n or index>=4096 or
                    x.ndim!=2 or x.dtype!=np.uint8 or x.shape[1]!=128 or
                    not 32<=len(x)<=8192 or len(x)%32 or (self.shape and len(x)!=self.shape[1])):
                raise ValueError('Invalid descriptor slot or stride')
            check(library().im_slot(self._ptr,x.ctypes.data,index,len(x)))
            self.shape = (max(n,index+1),len(x),128)

    def roots(self):
        """Read back the half-precision RootSIFT bank for verification."""
        with self._lock:
            if not self.shape:
                raise RuntimeError('No descriptors')
            x = np.empty(self.shape,dtype=np.float16)
            check(library().im_read_bank(self._ptr,x.ctypes.data,x.nbytes))
            return x

    def match(self,pairs,width,ratio,coarse=False,*,winners=None):
        with self._lock:
            if not self.shape:
                raise RuntimeError('No descriptors')
            a = np.asarray(pairs)
            if (a.ndim!=2 or a.shape[1]!=2 or not 0<len(a)<=8388608 or
                not np.issubdtype(a.dtype,np.integer) or a.min()<0 or a.max()>=self.shape[0]):
                raise ValueError('Invalid pair table')
            if (not isinstance(width,(int,np.integer)) or width%32 or
                not 32<=width<=self.shape[1] or not 0<ratio<1):
                raise ValueError('Invalid match width or ratio')
            a = np.ascontiguousarray(a,dtype=np.int32)
            out = np.empty(len(a) if coarse else (len(a),width),dtype=np.int32)
            if winners is not None:
                # Write both packed keys before rejection at 3072. At 6144
                # consume keys from the exact same ordered descriptor pairs.
                if (coarse or width not in (3072,6144) or not isinstance(winners,np.ndarray)
                        or winners.dtype!=np.uint32 or winners.shape!=(len(a),3072,2)
                        or not winners.flags.c_contiguous or (width==3072 and not winners.flags.writeable)):
                    raise ValueError('Invalid prefix winners')
                check(library().im_match_prefix(self._ptr,a.ctypes.data,len(a),width,ratio,
                                                 out.ctypes.data,winners.ctypes.data))
                return out
            check(library().im_match(self._ptr,a.ctypes.data,len(a),width,ratio,int(coarse),out.ctypes.data))
            return out


def select(matcher, args, select_pairs, *, pilot=None):
    """Reuse the global solver's graph policy. args is updated with the fine budget."""
    from instantmap.sfm.offline import coupling
    n = matcher.shape[0]
    if n<3:
        raise ValueError('Global matching requires at least three frames')
    pairs = np.column_stack(np.triu_indices(n,1)).astype(np.int32)
    counts = matcher.match(pairs,args.coarse,.84,True)
    if pilot is not None:
        pilot(pairs,counts)
    report = {}
    keep = coupling.propose(select_pairs,report)(pairs,counts,n,args)
    return pairs[keep],counts,report
