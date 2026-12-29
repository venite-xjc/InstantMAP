"""Build the optional, machine-specific TensorRT FP16 engine for ZipDepth Base.

Use CUDA_VISIBLE_DEVICES to select one GPU, then run this script from InstantMAP
after setup_zipdepth.py. --install-deps targets workspace/zipdepth/trt_deps
only. A CUDA 12 PyTorch environment is required for that option.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def install():
    from instantmap.zipdepth.assets import asset_root
    target = asset_root()/'trt_deps'
    target.mkdir(parents=True, exist_ok=True)
    # NVIDIA wheels can exceed 3 GB. Stage them on the workspace volume.
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-cache-dir',
                        '--no-compile', '--target', str(target), '--extra-index-url',
                        'https://pypi.nvidia.com', '--only-binary=:all:',
                        'tensorrt-cu12-bindings==10.10.0.31', 'tensorrt-cu12-libs==10.10.0.31',
                        'onnx==1.17.0', 'protobuf==5.29.6'], check=True, env=dict(os.environ, TMPDIR=temp))


def export(model, x):
    """Trace the unmodified forward, including learned context and upsampling."""
    import torch
    import onnx
    graph = io.BytesIO()
    torch.onnx.export(model, x, graph, input_names=['rgb'], output_names=['disparity'],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    return graph.getvalue()


def compile_plan(trt, graph, level):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(graph):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    network.get_input(0).dtype = trt.float16
    network.get_output(0).dtype = trt.float32
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = level
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    print(f'Compiling {network.num_layers} layers at optimization level {level}', flush=True)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError('TensorRT could not build the ZipDepth engine')
    return bytes(data)


def verify(engine, model, x):
    """Compare to FP32 on exactly the same rounded RGB batch before publishing."""
    import torch
    ref = model(x.float())[:, 0]
    actual = engine(x)
    delta = (actual-ref).abs()
    rel = float(delta.mean()/ref.abs().mean().clamp_min(1e-6))
    if not (torch.isfinite(actual).all() and rel < .02):
        raise RuntimeError(f'TensorRT output failed FP32 validation, relative L1 {rel:.5f}')
    for _ in range(8):
        engine(x)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(50):
        engine(x)
    end.record()
    end.synchronize()
    return dict(relative_l1=rel, mae=float(delta.mean()), maximum=float(delta.max()),
                gpu_ms_per_batch=begin.elapsed_time(end)/50)


def publish(data, trt, device, level, stats):
    from instantmap.zipdepth.trt import PLAN, INFO, signature
    metadata = dict(signature=signature(trt, device), sha256=hashlib.sha256(data).hexdigest(),
                    optimization_level=level, validation=stats)
    for dest, content in ((PLAN, data), (INFO, json.dumps(metadata, indent=2).encode())):
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            f.write(content)
        os.replace(f.name, dest)
    print(f'Saved {PLAN} ({len(data)/1.e6:.1f} MB)', flush=True)


def sample(device, images=None):
    import torch
    from instantmap.zipdepth.trt import ZIP, SHAPE
    try:
        import cv2
    except ImportError:
        if images:
            raise RuntimeError('--images requires OpenCV for image decoding') from None
        cv2 = None
    if images:
        batch=[]
        for path in images:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f'Could not read {path}')
            rgb = cv2.resize(bgr, (SHAPE[3], SHAPE[2]), interpolation=cv2.INTER_AREA)
            batch.append(torch.as_tensor(rgb[:, :, ::-1].copy()).permute(2, 0, 1))
        return torch.stack(batch).contiguous().to(device=device, dtype=torch.half)/255
    path = ZIP/'ZipDepth/assets/examples/im0.jpg'
    if cv2 is not None and path.is_file():
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if rgb is not None:
            img = cv2.resize(rgb, (SHAPE[3], SHAPE[2]), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
            tensor = torch.as_tensor(img, device=device).permute(2, 0, 1).float()/255
            return torch.stack([tensor.roll(i * 5, dims=2) for i in range(SHAPE[0])]).half()
    generator = torch.Generator(device=device).manual_seed(153)
    return torch.rand(SHAPE, generator=generator, device=device).half()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install-deps', action='store_true', help='Install project-local CUDA 12 wheels')
    parser.add_argument('--level', type=int, choices=range(6), default=3,
                        help='TensorRT builder optimization level, use 1 for a quicker build')
    parser.add_argument('--check', action='store_true', help='Validate and time the installed plan without compiling')
    parser.add_argument('--images', nargs=8, metavar='FILE', help='Eight real images for FP32 validation')
    parser.add_argument('--force', action='store_true', help='Replace a compatible plan after validation')
    args = parser.parse_args()
    if args.check and args.force:
        parser.error('--check never rebuilds, do not use --force with it')
    if args.install_deps:
        install()
    import torch
    from instantmap.zipdepth.inference import load_model
    from instantmap.zipdepth.trt import _Engine, bindings, load_engine, local_packages, PLAN
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    with torch.inference_mode(), local_packages():
        if not args.force:
            start = time.monotonic()
            cached = load_engine(device)
            if args.check:
                if cached is None:
                    raise RuntimeError(f'No compatible engine found at {PLAN}')
                load_s = time.monotonic()-start
                stats = verify(cached, load_model(device), sample(device, args.images))
                print(json.dumps(dict(gpu=torch.cuda.get_device_name(), graph=cached.graph is not None,
                                      batch=8, warmup=8, runs=50, load_s=load_s, **stats)))
                return
            if cached is not None:
                print(f'Validated existing engine {PLAN}. Use --force to rebuild.')
                return
        trt = bindings()
        model = load_model(device)
        x = sample(device, args.images)
        graph = export(model.to(memory_format=torch.contiguous_format), x.float())
        start = time.monotonic()
        data = compile_plan(trt, graph, args.level)
        print(f'Build took {time.monotonic()-start:.2f} s', flush=True)
        stats = verify(_Engine(data, trt, device), model, x)
        print(json.dumps(stats), flush=True)
        publish(data, trt, device, args.level, stats)


if __name__ == '__main__':
    main()

