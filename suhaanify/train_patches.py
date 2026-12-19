"""Training-time patch for Qwen3.5 on mlx-lm 0.32.x.

In training mode mlx-lm runs Qwen3.5's gated-delta (linear attention) layers as a Python loop over every
token (`gated_delta_ops`). For a 1,000-token example that is ~1,000 steps x 18 layers of tiny GPU ops: slow,
memory hungry, and it tripped macOS's GPU watchdog ("Impacting Interactivity").

MLX >= 0.32.5 ships a fused `mx.fast.gated_delta_update` with a backward pass. With no mask (the training
case: no cache, so mlx-lm passes mask=None) it is mathematically identical to `gated_delta_ops`; outputs
and gradients were checked to match exactly. Anything else falls back to mlx-lm's own code.
"""
import mlx.core as mx


def apply_fused_gated_delta() -> bool:
    if not hasattr(mx.fast, "gated_delta_update"):
        return False
    from mlx_lm.models import gated_delta as gd
    from mlx_lm.models import qwen3_5

    orig = gd.gated_delta_update

    def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None, mask=None, *,
                           use_kernel=True, lower_bound=None, allow_neg_eigval=False):
        if use_kernel or mask is not None:
            return orig(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=use_kernel,
                        lower_bound=lower_bound, allow_neg_eigval=allow_neg_eigval)
        beta = mx.sigmoid(b)
        if allow_neg_eigval:
            beta = beta * 2.0
        g = gd.compute_g(A_log, a, dt_bias) if lower_bound is None else \
            gd.compute_lower_bound_g(A_log, a, dt_bias, lower_bound)
        y, new_state = mx.fast.gated_delta_update(q, k, v, g, beta, state, None)
        return y.astype(q.dtype), new_state

    qwen3_5.gated_delta_update = gated_delta_update
    return True


# ---------------------------------------------------------------------------------------------------------
# Chunked LM head + cross entropy.
#
# Qwen3.5's vocabulary has 248,320 entries. In the backward pass the gradient through the output layer is a
# single matmul [tokens x 248320] @ [248320 x hidden]. With >= 512 token rows MLX picks a GEMM kernel that
# runs for seconds and macOS kills it ("Impacting Interactivity"); with 256 rows it takes ~0.04 s.
# This loss computes exactly what mlx-lm's default_loss computes (mean CE over the unmasked target tokens),
# but over fixed 256-row slices so every kernel stays short. Static slices keep it mx.compile friendly.
# ---------------------------------------------------------------------------------------------------------
CHUNK_ROWS = 256


def _body_and_head(model):
    lm = getattr(model, "language_model", model)
    body = lm.model
    if getattr(lm.args, "tie_word_embeddings", False):
        return body, body.embed_tokens.as_linear
    return body, lm.lm_head


def chunked_loss(model, batch, lengths):
    import mlx.nn as nn
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    body, head = _body_and_head(model)
    h = body(inputs)
    B, T = targets.shape
    steps = mx.arange(1, T + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
    hf = h.reshape(B * T, -1)
    tf = targets.reshape(-1)
    mf = mask.reshape(-1)
    total = mx.array(0.0, dtype=mx.float32)
    for s in range(0, B * T, CHUNK_ROWS):
        logits = head(hf[s:s + CHUNK_ROWS])
        ce = nn.losses.cross_entropy(logits, tf[s:s + CHUNK_ROWS]) * mf[s:s + CHUNK_ROWS]
        total = total + ce.astype(mx.float32).sum()
    ntoks = mask.sum()
    return total / ntoks, ntoks


def apply_chunked_loss() -> None:
    """Make mlx_lm.lora's train/evaluate use chunked_loss (lora.py never passes a loss explicitly)."""
    from functools import partial
    import mlx_lm.lora as lora
    from mlx_lm.tuner import trainer
    lora.train = partial(trainer.train, loss=chunked_loss)
    lora.evaluate = partial(trainer.evaluate, loss=chunked_loss)
