"""Experimental Q/V placement for the 24-block LFM3 layout used in G18.

The caller owns the frozen, quantized language model. No model loading, tokenizer,
remote code or file writes here. The model must expose .layers and .model.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import numpy as np
from .placement import RankBudget, contrast, specificity


@dataclass(frozen=True)
class Placement:
    """Block indices are zero based. Q and V use the same rank at each block."""

    blocks: tuple[int, ...]
    ranks: tuple[int, ...]
    scores: tuple[float, ...]
    seed: int

    @property
    def trainable(self):
        return sum(self.ranks) * 6656


def validate_squares(token_ids, answers, vocab_size=128000):
    """Check rectangle structure before touching MLX. Semantic checks belong to the caller."""
    x, y = np.asarray(token_ids), np.asarray(answers)
    if x.ndim != 3 or x.shape[1] != 4 or not x.size or y.shape != x.shape[:2]:
        raise ValueError("Expected prompts [world, 4, sequence] and labels [world, 4]")
    for a in (x, y):
        if a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= vocab_size:
            raise ValueError("Expected in-vocabulary token ids")
    if not ((y[:, 0] == y[:, 3]) & (y[:, 1] == y[:, 2]) & (y[:, 0] != y[:, 1])).all():
        raise ValueError("Each answer quartet must be A B B A with A distinct from B")
    # Signed structural edits. Reject identical inputs or edits that depend on each other.
    a, b, c, d = x.astype(np.int64).transpose(1, 0, 2)
    if (
        np.any((a - b) != (c - d))
        or not ((a != b).any(1) & (a != c).any(1)).all()
        or np.any((a != b) & (a != c))
    ):
        raise ValueError("Use distinct, disjoint edits ordered 00, 01, 10, 11")
    return x.astype(np.int32), y.astype(np.int32)


def _sites(model):
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.lora import LoRALinear

    if tree_flatten(model.trainable_parameters()):
        raise ValueError("Expected a frozen backbone")
    sites = [
        (i, l.self_attn) for i, l in enumerate(model.layers) if l.is_attention_layer
    ]
    if len(model.layers) != 24 or [i for i, _ in sites] != list(range(2, 23, 2)):
        raise ValueError("Expected LFM3-1.7B attention blocks")
    for _, att in sites:
        for base, out in [(att.q_proj, 2048), (att.v_proj, 512)]:
            if isinstance(base, LoRALinear):
                raise ValueError("Refusing to replace an existing adapter")
            if (
                tuple(base.weight.shape) != (out, 512)
                or getattr(base, "bits", None) != 8
            ):
                raise ValueError("Expected 8-bit LFM3 projection dimensions")
    return sites


@contextmanager
def lfm3_adapters(model, plan):
    """Temporarily attach seeded trainable adapters. Save weights before exiting.

    Sets the global MLX random seed. Do not share the model between threads.
    """
    import mlx.core as mx
    from mlx_lm.tuner.lora import LoRALinear
    from mlx.utils import tree_flatten

    sites = _sites(model)
    if tuple(i for i, _ in sites) != plan.blocks or len(plan.ranks) != len(sites):
        raise ValueError("Mismatched blocks")
    if (
        any(type(r) != int or not 0 <= r <= 32 for r in plan.ranks)
        or sum(plan.ranks) != 88
    ):
        raise ValueError("Expected exactly 88 total rank with at most 32 per site")
    prev = []
    try:
        for (i, a), r in zip(sites, plan.ranks):
            if not r:
                continue
            for j, k in enumerate(("q_proj", "v_proj")):
                old = getattr(a, k)
                mx.random.seed(plan.seed * 1000 + 2 * i + j)
                l = LoRALinear.from_base(old, r=r, scale=8 * (8 / r) ** 0.5)
                mx.random.seed(plan.seed * 1000 + 2 * i + j + 100)
                l.lora_a = mx.random.uniform(
                    low=-1 / 2048**0.5, high=1 / 2048**0.5, shape=(32, 2048)
                )[:r].T
                prev.append((a, k, old))
                setattr(a, k, l)
        params = dict(tree_flatten(model.trainable_parameters()))
        if sum(x.size for x in params.values()) != plan.trainable:
            raise RuntimeError("Unexpected trainable parameter count")
        mx.eval(params)
        yield model
    finally:
        for a, k, old in prev:
            setattr(a, k, old)


def plan_lfm3(model, token_ids, answers, *, seed, sites=4):
    """Return a Q/V rank plan from train-only interventions. No optimizer step.

    Input prompts are equal length, unpadded, with no answer tokens appended.
    Use 4 sites for G18 sparse allocation or 11 for its coverage control.
    """
    x, y = validate_squares(token_ids, answers)
    if sites not in (4, 11):
        raise ValueError("Expected 4 or 11 sites")
    if type(seed) != int or not 0 <= seed < 4_000_000:
        raise ValueError("Invalid initialization seed")
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    blocks = tuple(i for i, _ in _sites(model))
    initial = Placement(blocks, (8,) * 11, (), seed)

    def objective(m, ids, labels, sign):
        a = m.model.embed_tokens.as_linear(m.model(ids)[:, -1, :]).astype(mx.float32)
        return ((a[:, labels[0]] - a[:, labels[1]]) * sign).sum()

    measured = []
    with lfm3_adapters(model, initial):
        fn = nn.value_and_grad(model, objective)
        for kind in ("binding", "query", "edit"):
            values = []
            for prompt, labels in zip(x, y):
                _, grads = fn(
                    model, mx.array(prompt), mx.array(labels), mx.array(contrast(kind))
                )
                grad = dict(tree_flatten(grads))
                values.append(
                    mx.stack(
                        [
                            sum(
                                mx.sum(
                                    grad[f"model.layers.{i}.self_attn.{p}.lora_b"] ** 2
                                )
                                for p in ("q_proj", "v_proj")
                            )
                            for i in blocks
                        ]
                    )
                )
                mx.eval(values[-1])
            measured.append(np.asarray(mx.stack(values)))
    scores = specificity(measured)
    budget = RankBudget(sites=sites, minimum=4 if sites == 11 else 8)
    return Placement(blocks, budget.allocate(scores), tuple(map(float, scores)), seed)
