"""Fixed-size ZipDepth Base inference on the current PyTorch CUDA stream.

TensorRT is optional. The only plan this module opens is our local build,
never a path from a scene, upload, or web request.
"""
from contextlib import contextmanager
import hashlib
import json
import sys
from threading import Lock
import warnings

from .assets import ZIP, BATCH, HEIGHT, WIDTH, SHA256 as DIGEST

PLAN = ZIP/'zipdepth_base_fp16.plan'
INFO = PLAN.with_suffix('.json')
DEPS = ZIP/'trt_deps'
SHAPE = (BATCH, 3, HEIGHT, WIDTH)


@contextmanager
def local_packages():
    """Leave the process search path unchanged outside imports and ONNX export."""
    path = str(DEPS)
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)


def bindings():
    with local_packages():
        try:
            import tensorrt_bindings as trt
        except ModuleNotFoundError:
            import tensorrt as trt
    return trt


def signature(trt, device):
    import torch
    return dict(weights=DIGEST, input_shape=list(SHAPE), engine_format=1,
                gpu=torch.cuda.get_device_name(device),
                capability=list(torch.cuda.get_device_capability(device)), trt=trt.__version__)


class _Engine:
    def __init__(self, data, trt, device):
        import torch
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = engine = self.runtime.deserialize_cuda_engine(data)
        if engine is None:
            raise RuntimeError('Could not deserialize the ZipDepth plan on this GPU')
        expected = {'rgb': (trt.TensorIOMode.INPUT, SHAPE, trt.float16),
                    'disparity': (trt.TensorIOMode.OUTPUT, (BATCH, 1, HEIGHT, WIDTH), trt.float32)}
        if engine.num_io_tensors != 2:
            raise ValueError('Unexpected ZipDepth engine bindings')
        for key, spec in expected.items():
            actual = (engine.get_tensor_mode(key), tuple(engine.get_tensor_shape(key)),
                      engine.get_tensor_dtype(key))
            if actual != spec or engine.get_tensor_format(key) != trt.TensorFormat.LINEAR:
                raise ValueError(f'Unexpected tensor format for {key}: {actual}')
        self.context = engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('Could not create a ZipDepth TensorRT context')
        self.lock = Lock()
        self.done = torch.cuda.Event()
        self.graph = None
        # A graph pins all TensorRT context addresses. Keep one private input
        # and one output alive and never rebind this context after capture.
        try:
            self._capture(torch)
        except RuntimeError as error:
            warnings.warn(f'ZipDepth graph unavailable, using plain TensorRT. {error}', RuntimeWarning)
            self._input = self._output = None

    def _enqueue(self, x, y, stream):
        if not (self.context.set_tensor_address('rgb', x.data_ptr())
                and self.context.set_tensor_address('disparity', y.data_ptr())
                and self.context.execute_async_v3(stream.cuda_stream)):
            raise RuntimeError('TensorRT ZipDepth enqueue failed')

    def _capture(self, torch):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._input = torch.zeros(SHAPE, dtype=torch.float16, device=self.device)
            self._output = torch.empty((BATCH, HEIGHT, WIDTH), dtype=torch.float32, device=self.device)
            for _ in range(3):
                self._enqueue(self._input, self._output, stream)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode='thread_local')
            try:
                self._enqueue(self._input, self._output, stream)
            finally:
                graph.capture_end()
            self.graph = graph

    def __call__(self, x):
        """[8,3,384,576] RGB FP16 in [0,1] -> [8,384,576] relative inverse depth."""
        import torch
        if x.device != self.device or x.dtype != torch.float16 or tuple(x.shape) != SHAPE:
            raise ValueError(f'Expected FP16 {SHAPE} on {self.device}')
        with torch.cuda.device(self.device), torch.inference_mode(), self.lock:
            stream = torch.cuda.current_stream()
            # Serialize context reuse even when the next draw changes streams.
            stream.wait_event(self.done)
            try:
                x.record_stream(stream)
                if self.graph is not None:
                    self._input.copy_(x)
                    self.graph.replay()
                    # The next replay overwrites the graph's static output.
                    self._input.record_stream(stream)
                    self._output.record_stream(stream)
                    return self._output.clone()
                x = x.contiguous()
                y = torch.empty((BATCH, HEIGHT, WIDTH), dtype=torch.float32, device=self.device)
                self._enqueue(x, y, stream)
                return y
            finally:
                self.done.record(stream)


def load_engine(device):
    """Return a reusable callable or None to fall back to the PyTorch path."""
    if not PLAN.is_file() or not INFO.is_file():
        return None
    try:
        import torch
        trt = bindings()
        with torch.cuda.device(device):
            meta = json.loads(INFO.read_text())
            if meta.get('signature') != signature(trt, device):
                raise ValueError('GPU, TensorRT or checkpoint changed')
            data = PLAN.read_bytes()
            if hashlib.sha256(data).hexdigest() != meta.get('sha256'):
                raise ValueError('Invalid plan checksum')
            return _Engine(data, trt, device)
    except (ImportError, OSError, AttributeError, ValueError, RuntimeError) as error:
        warnings.warn(f'ZipDepth TensorRT unavailable, using PyTorch. {error}', RuntimeWarning)
        return None
