"""Relative inverse depth from RGB. No reconstruction runtime or native ops required."""
from functools import lru_cache
import hashlib
import os
import sys
from threading import Lock

from .assets import BATCH, HEIGHT, WIDTH, ZIP, WEIGHTS, SHA256 as DIGEST

_init_lock = Lock()


def available():
    """Check for local model files without importing PyTorch or initializing CUDA."""
    return ((ZIP/'ZipDepth/zipdepth/model/architecture.py').is_file()
            and (ZIP/WEIGHTS).is_file())


def load_model(device):
    """Load the official FP32 Base model and fuse reparameterizable layers."""
    if not available():
        raise RuntimeError('Install ZipDepth first with python3 scripts/setup_zipdepth.py')
    import torch
    path = ZIP/WEIGHTS
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise RuntimeError('ZipDepth Base checkpoint checksum mismatch')
    source = str(ZIP/'ZipDepth')
    sys.path.insert(0, source)
    try:
        from zipdepth.model.architecture import create_model
        from zipdepth.utils.model_utils import strip_state_dict_prefixes
    finally:
        sys.path.remove(source)
    with torch.random.fork_rng(devices=[]):
        model = create_model(variant='base', upsample_unfold=True)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        state = strip_state_dict_prefixes(checkpoint.get('model_state_dict', checkpoint))
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False)
        model.fuse_for_inference()
        return model.to(device=device, memory_format=torch.channels_last)


class TorchGraph:
    """One fixed-size PyTorch graph with stream-safe input and output ownership."""
    def __init__(self, device):
        import torch
        with torch.cuda.device(device), torch.inference_mode(), torch.autocast('cuda', enabled=False):
            self.device = torch.device('cuda', torch.cuda.current_device())
            self.model = load_model(self.device).half()
            self.input = torch.zeros((BATCH, 3, HEIGHT, WIDTH), device=self.device, dtype=torch.half)
            self.lock = Lock()
            self.done = torch.cuda.Event()
            capture = torch.cuda.Stream(device=self.device)
            capture.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture):
                for _ in range(3):
                    self.model(self.input.contiguous(memory_format=torch.channels_last))
            torch.cuda.current_stream().wait_stream(capture)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=capture, capture_error_mode='thread_local'):
                self.output = self.model(self.input.contiguous(memory_format=torch.channels_last))[:, 0]

    def __call__(self, x):
        import torch
        if x.device != self.device or x.dtype != self.input.dtype or x.shape != self.input.shape:
            raise ValueError(f'Expected FP16 {tuple(self.input.shape)} on {self.device}')
        with torch.cuda.device(self.device), torch.inference_mode(), self.lock:
            stream = torch.cuda.current_stream()
            # A Python lock orders enqueue calls. The event orders the work on
            # different streams, including the copy out of the graph's buffer.
            stream.wait_event(self.done)
            try:
                self.input.copy_(x)
                x.record_stream(stream)
                self.graph.replay()
                return self.output.to(dtype=torch.float32, copy=True)
            finally:
                self.done.record(stream)


@lru_cache(maxsize=None)
def _engine(device, backend):
    # Key by actual device and backend so automatic and explicit selection share
    # a single model. The cache lives for the lifetime of the worker.
    if backend == 'tensorrt':
        from .trt import load_engine
        return load_engine(device)
    return TorchGraph(device)


def get_engine(device, backend=None):
    """Return a backend label and callable for fixed-size normalized FP16 batches."""
    import torch
    if backend is None:
        backend = os.getenv('INSTANTMAP_ZIPDEPTH_BACKEND', 'auto')
    if backend not in ('auto', 'torch', 'tensorrt'):
        raise ValueError('ZipDepth backend must be auto, torch or tensorrt')
    if torch.device(device).type != 'cuda':
        raise ValueError('ZipDepth requires a CUDA device')
    # lru_cache alone can initialize the same engine twice on concurrent misses.
    with _init_lock, torch.cuda.device(device):
        device = torch.device('cuda', torch.cuda.current_device())
        if backend != 'torch':
            engine = _engine(device, 'tensorrt')
            if engine is not None:
                return 'tensorrt-fp16', engine
            if backend == 'tensorrt':
                raise RuntimeError('Build the ZipDepth engine with scripts/build_zipdepth_trt.py')
        return 'torch-fp16-cudagraph', _engine(device, 'torch')


def _prepare_rgb(chunk, h, w):
    """Match the native fused input kernel, including replicated padding."""
    import torch
    from torch.nn import functional as F
    top, left = (HEIGHT-h)//2, (WIDTH-w)//2
    x = F.interpolate(chunk.float(), size=(h, w), mode='bilinear', align_corners=False)
    x = F.pad(x, (left, WIDTH-w-left, top, HEIGHT-h-top), mode='replicate')
    x = x.mul_(1/255).half()
    if len(chunk) < BATCH:
        x = torch.cat((x, x[-1:].expand(BATCH-len(chunk), -1, -1, -1)))
    return x.contiguous()


def infer_maps(rgb, engine, *, device, prepare=_prepare_rgb, restore_size=True):
    """Batch inference shared with trainers that provide an optimized input kernel."""
    import torch
    from torch.nn import functional as F
    n, _, H, W = rgb.shape
    scale = min(WIDTH/W, HEIGHT/H)
    h, w = max(2, round(H*scale)), max(2, round(W*scale))
    top, left = (HEIGHT-h)//2, (WIDTH-w)//2
    size = (H, W) if restore_size else (h, w)
    maps = torch.empty((n, *size), device=device, dtype=torch.float32 if restore_size else torch.half)
    for i in range(0, n, BATCH):
        chunk = rgb[i:i+BATCH].to(device=device, non_blocking=True)
        batch = prepare(chunk, h, w)
        inv = engine(batch)[:len(chunk), top:top+h, left:left+w]
        if restore_size and (H, W) != (h, w):
            inv = F.interpolate(inv[:, None].float(), size=(H, W), mode='bilinear',
                                align_corners=False)[:, 0]
        maps[i:i+BATCH].copy_(inv)
    return maps


def estimate_inverse_depth(rgb, *, device=None, backend=None):
    """Return float32 [B,H,W] relative inverse depth on the selected CUDA device.

    Pass a nonempty uint8 RGB [B,3,H,W] Torch tensor. CPU inputs are uploaded
    eight images at a time. The default GPU is the input's device for CUDA
    inputs, otherwise the current CUDA device. Valid backends are 'auto',
    'torch' and 'tensorrt'. Results are uncalibrated, without a metric scale.
    """
    import torch
    if (not isinstance(rgb, torch.Tensor) or rgb.dtype != torch.uint8 or rgb.ndim != 4
            or rgb.shape[1] != 3 or min(rgb.shape) < 1 or rgb.device.type not in ('cpu', 'cuda')):
        raise ValueError('Expected a nonempty CPU or CUDA uint8 RGB tensor [B,3,H,W]')
    if device is None:
        device = rgb.device if rgb.is_cuda else 'cuda'
    if torch.device(device).type != 'cuda':
        raise ValueError('ZipDepth requires a CUDA device')
    if not torch.cuda.is_available():
        raise RuntimeError('ZipDepth requires CUDA-enabled PyTorch and a visible GPU')
    with torch.cuda.device(device), torch.inference_mode(), torch.autocast('cuda', enabled=False):
        if rgb.is_cuda and rgb.device.index == torch.cuda.current_device():
            # The caller may release the source allocation on another stream.
            rgb.record_stream(torch.cuda.current_stream())
        _, engine = get_engine(device, backend)
        return infer_maps(rgb, engine, device=device)
