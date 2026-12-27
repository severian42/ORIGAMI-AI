"""Loss on one complete event in canonical ABBA order, plus four replay rows."""

import mlx.core as mx

# In signed-margin coordinates these are preference for the first mention,
# for a fixed participant, and for a fixed semantic role regardless of the query.
BASIS = (
    (1, -1, 1, -1, -1, 1, -1, 1),
    (1, -1, -1, 1, 1, -1, -1, 1),
    (1, -1, 1, -1, 1, -1, 1, -1),
)


def pressure(m, method):
    m = m.astype(mx.float32).reshape(2, 8)
    point = mx.logaddexp(0.0, 3.0 - m).mean()
    if method == "point":
        return point
    # Residual preference for the wrong rule. Switch attention to the largest
    # competing component without allowing training to game the weights.
    comp = (m[0] @ mx.array(BASIS, dtype=mx.float32).T) / 8
    magnitude = mx.sqrt(comp**2 + 1.0e-6)
    weights = (
        mx.stop_gradient(mx.softmax(magnitude))
        if method != "fixed"
        else mx.ones_like(magnitude) / 3
    )
    rival = mx.sum(weights * mx.logaddexp(0.0, 3.0 + magnitude - m[0].mean()))
    # Mean and half difference for the same question across the two layouts.
    # For ordinal questions the canonical second layout swaps the two queries.
    # Their labels already encode reversal. A blind equalizer suppresses it.
    second = m[1, 4:].reshape(2, 2)[:, ::-1].flatten()
    right = mx.stack([m[0, 4:], -second if method == "blind" else second])
    left = m[:, :4]
    center = (left + right) * 0.5
    displacement = mx.sqrt(((left - right) * 0.5) ** 2 + 1.0e-6)
    # Margin on the less favorable arrangement plus a smooth penalty for
    # excess order sensitivity. Never force equality by shrinking all logits.
    paired = mx.logaddexp(0.0, 3.0 - center + displacement).mean()
    consistency = mx.logaddexp(0.0, displacement - 1.0).mean()
    return 0.35 * point + 0.30 * paired + 0.20 * rival + 0.15 * consistency


def auxiliary(n, b, h, z, method):
    from .binding_mlx import hidden_margins
    from .homeostasis_mlx import measures

    if method == "ce":
        return mx.array(0.0)
    m = measures(z, b)[:8].flatten() if method == "output" else hidden_margins(n, b, h)
    return pressure(m, method)
