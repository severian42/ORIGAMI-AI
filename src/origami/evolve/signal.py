"""Paired margin objectives for complementary answers with swapped meanings."""

import math


def components(a, b, backend):
    """Return means of the signal loss, offset penalty, signal and absolute offset.

    Inputs are gold minus foil logits for the first and second questions.
    Positive margins favor the correct answer in each order. The original
    sign of a label's shared bias is irrelevant, so every penalty is even in d.
    """
    s = (a + b) * 0.5
    d = (a - b) * 0.5
    if backend == "mlx":
        import mlx.core as mx
        from mlx.nn import softplus

        logaddexp = mx.logaddexp
        absolute = mx.abs
    else:
        import torch
        from torch.nn.functional import softplus

        logaddexp = torch.logaddexp
        absolute = torch.abs
    cost = logaddexp(d, -d) - math.log(2.0)
    return softplus(1 - s).mean(), cost.mean(), s.mean(), absolute(d).mean()


def verify_endpoints(tokenizer, pairs):
    """Refuse shared prefixes, multi-token labels and undecodable endpoints."""
    for pair in pairs:
        if len(pair) != 2 or pair[0][1][0] == pair[1][1][0]:
            raise ValueError(
                "Interference control needs distinct complementary answers"
            )
        for _, y, answer, _ in pair:
            if (
                tokenizer.encode(answer, add_special_tokens=False) != [y[0]]
                or tokenizer.decode([y[0]]) != answer
            ):
                raise ValueError(
                    "Interference control requires a single round-tripping token per answer"
                )


def training_summary(stats):
    import numpy as np

    cost, shared, offset = np.mean(stats, axis=0)[4:]
    return dict(
        regularizer=float(cost),
        signal=float(shared),
        offset=float(offset),
        weaker=float(shared - offset),
    )


def check_training(train, cfg, check, finite):
    check(("preservation" in train) == bool(cfg.interference))
    if not cfg.interference:
        return
    p = train["preservation"]
    check(set(p) == {"regularizer", "signal", "offset", "weaker"})
    check(all(finite(v) for v in p.values()))
    check(finite(train["counterfactual"]) and train["counterfactual"] >= 0)
    check(p["offset"] >= 0 and -1e-6 <= p["regularizer"] <= p["offset"] + 1e-5)
    check(math.isclose(p["weaker"], p["signal"] - p["offset"], abs_tol=1e-6))
