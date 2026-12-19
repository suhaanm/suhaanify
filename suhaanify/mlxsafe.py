"""Keep MLX from starving macOS of memory.

By default mlx-lm raises the GPU *wired* memory limit to the device's recommended
working set (~27 GB on a 32 GB Mac) for every generation and training run, and the
general memory limit defaults to 1.5x that. Two such jobs at once can freeze or crash
the machine. `apply()` caps both and disables mlx-lm's automatic wiring.
"""
from __future__ import annotations

import os


def apply(mem_gb: float | None = None, wired_gb: float | None = None, cache_gb: float = 1.0) -> dict:
    import mlx.core as mx

    total = mx.device_info().get("memory_size", 32e9)
    mem_gb = mem_gb or float(os.environ.get("SUHAANIFY_MLX_MEM_GB", 0)) or round(total / 1e9 * 0.45, 1)
    wired_gb = wired_gb if wired_gb is not None else min(mem_gb * 0.5, 8.0)
    mx.set_memory_limit(int(mem_gb * 1e9))
    mx.set_cache_limit(int(cache_gb * 1e9))
    wired = int(wired_gb * 1e9)

    def capped_wired_limit():
        return mx.set_wired_limit(wired)

    import mlx_lm.generate as gen
    import mlx_lm.utils as utils
    utils.maybe_set_recommended_wired_limit = capped_wired_limit
    gen.maybe_set_recommended_wired_limit = capped_wired_limit
    try:
        import mlx_lm.tuner.trainer as trainer
        trainer.maybe_set_recommended_wired_limit = capped_wired_limit
    except ImportError:
        pass
    mx.set_wired_limit(wired)
    return {"mem_gb": mem_gb, "wired_gb": wired_gb, "cache_gb": cache_gb}
