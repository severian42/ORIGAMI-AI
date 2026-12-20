"""Opt-in, post-AdamW spectral step for uniformly adapted LFM3."""

import numpy as np
from .mlx_placement import validate_squares
from .relational_spectrum import intervene


def lfm3_spectral_step(model, strength, *, policy="fixed", tokens=None, answers=None):
    """Apply one spectral update in place, return before/after motion diagnostics.

    Call after the ordinary optimizer step. Guided policies require ONE training
    rectangle with four rows ordered 00,01,10,11. Use equal-length prompts
    without padding. This function never reads from an evaluation set.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear

    if policy not in ("fixed", "scalar", "orig", "ce", "query", "reverse"):
        raise ValueError("unknown spectral policy")
    if not 0 <= strength <= 0.18:
        raise ValueError("strength must be in [0, .18]")
    params = dict(tree_flatten(model.trainable_parameters()))
    expected = set()
    for i in range(2, 23, 2):
        for proj in ("q_proj", "v_proj"):
            module = getattr(model.layers[i].self_attn, proj)
            if (
                not isinstance(module, LoRALinear)
                or module.lora_a.shape != (2048, 8)
                or module.lora_b.shape != (8, 2048 if proj == "q_proj" else 512)
                or module.scale != 8
            ):
                raise ValueError("expected uniform LFM3 Q/V LoRA rank 8, scale 8")
            expected.update(f"model.layers.{i}.self_attn.{proj}.lora_{s}" for s in "ab")
    if set(params) != expected:
        raise ValueError("expected only trainable Q/V adapters")
    grads = None
    mode = policy
    if policy in ("fixed", "scalar"):
        if tokens is not None or answers is not None:
            raise ValueError("no examples for fixed policies")
    else:
        x, y = validate_squares(
            np.asarray(tokens)[None, ...], np.asarray(answers)[None, ...]
        )

        def objective(m, t, a):
            z = m.model.embed_tokens.as_linear(m.model(t)[:, -1, :]).astype(mx.float32)
            if policy == "ce":
                return -nn.losses.cross_entropy(z, a, reduction="mean")
            signs = mx.array(
                [1.0, -1.0, 1.0, -1.0] if policy == "query" else [1.0, -1.0, -1.0, 1.0]
            )
            return ((z[:, a[0]] - z[:, a[1]]) * signs).mean()

        _, tree = nn.value_and_grad(model, objective)(
            model, mx.array(x[0]), mx.array(y[0])
        )
        grads = dict(tree_flatten(tree))
        mode = "reverse" if policy == "reverse" else "guided"
    updates, record, _ = intervene(params, grads, strength, mode)
    mx.eval(updates)
    model.load_weights(list(updates.items()), strict=False)
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in record.items()}
