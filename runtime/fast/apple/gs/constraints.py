"""Bind the stock geometry filter's sparse depth grids to Metal."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np


def _run(engine, sink, state, order, pixels, strength, collect=True, cache=None):
    from ..build.solve.guard import depth_grid

    if len(order) < 4:
        return {}
    start = perf_counter()
    if cache:
        poses, grid = cache
    else:
        poses = np.array(state.C[order], dtype="f", copy=True)
        poses[:, 9:] *= sink.world_scale
        grid = np.zeros((len(order), (sink.height + 31) // 32, (sink.width + 31) // 32), "f")
        if strength:
            cfg = SimpleNamespace(sink=sink)
            for j, k in enumerate(order):
                depth = depth_grid(cfg, state, k)
                if depth is not None:
                    grid[j] = depth
        if cache is not None:
            cache.extend((poses, grid))
    bad, low, large = engine.constrain(
        poses, grid, sink.width, sink.height, sink.focal, pixels, strength
    )
    if not collect:
        return {}
    return dict(
        candidates=engine.n,
        views=len(order),
        attenuated=bad,
        low_alpha_after=low,
        scales_limited=large,
        pixels=float(pixels),
        strength=float(strength),
        elapsed_s=round(perf_counter() - start, 6),
    )
