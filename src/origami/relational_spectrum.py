"""Spectral interventions for MLX-style LoRA factors A @ B, with no change of gauge."""

import numpy as np


def equal_motion(s, fixed, g):
    """Maximize g @ x with x>=0, ||x||=||fixed|| and s @ x=s @ fixed.
    Positive input singular values, a unique top g/s and an interior target assumed.
    Fall back to the feasible reference in degenerate cases.
    """
    s, fixed, g = [np.asarray(a, dtype=float) for a in (s, fixed, g)]
    if (
        s.ndim != 1
        or s.shape != fixed.shape
        or s.shape != g.shape
        or not np.all(np.isfinite([s, fixed, g]))
        or np.any(s <= 0)
        or np.any(fixed < 0)
    ):
        raise ValueError("invalid spectrum")
    L = np.linalg.norm(s)
    n = np.linalg.norm(fixed)
    if not L or not n:
        return fixed.copy()
    u = s / L
    center = fixed @ u
    radius = np.linalg.norm(fixed - center * u)
    q = g - (g @ u) * u
    length = np.linalg.norm(q)
    if length <= 1e-12 * np.linalg.norm(g) or radius <= 1e-12 * n:
        return fixed.copy()
    q = q / length
    x = center * u + radius * q
    if np.min(x) < 0:
        # x = n * positive(q - lambda*u) / ||positive(q - lambda*u)||
        lo = -center / radius
        hi = np.max(q / u)
        for _ in range(65):
            mid = (lo + hi) / 2
            y = np.maximum(q - mid * u, 0)
            norm = np.linalg.norm(y)
            if not norm:
                hi = mid
                continue
            x = (n / norm) * y
            gap = x @ u - center
            if abs(gap) < 1e-14 * n:
                break
            if gap > 0:
                lo = mid
            else:
                hi = mid
        if abs(x @ u - center) > 1e-10 * n:
            return fixed.copy()
    return x


def spectral_map(aa, bb, gb, strength, mode="fixed"):
    """Return left multiplier for B, telemetry, and per-mode diagnostics.
    Inputs are batched A.T@A, B@B.T and grad_B@B.T where grad_B is for ascent.
    """
    aa, bb, gb = [np.asarray(p, dtype=float) for p in (aa, bb, gb)]
    if (
        aa.ndim != 3
        or aa.shape[1] != aa.shape[2]
        or not aa.size
        or aa.shape != bb.shape
        or aa.shape != gb.shape
        or not np.isfinite([aa, bb, gb]).all()
    ):
        raise ValueError("expected finite same-size batched Gram matrices")
    if not 0 <= strength <= 0.18 or mode not in (
        "fixed",
        "scalar",
        "guided",
        "reverse",
        "identity",
    ):
        raise ValueError("strength or mode")
    R = np.linalg.cholesky(aa).swapaxes(1, 2)
    C = R @ bb @ R.swapaxes(1, 2)
    e, U = np.linalg.eigh(0.5 * (C + C.swapaxes(1, 2)))
    s = np.sqrt(np.maximum(0, e))
    active = s > np.maximum(s[:, -1:] * 1e-5, 1e-20)
    right = U.swapaxes(1, 2) @ R
    left = np.linalg.solve(R, U)
    # Change B by left[:,i] @ right[i,:] @ B to rescale mode i.
    elasticity = np.diagonal(
        left.swapaxes(1, 2) @ gb @ right.swapaxes(1, 2), axis1=1, axis2=2
    )
    grad = np.divide(elasticity, s, where=active, out=np.zeros_like(s))
    rms = np.sqrt(np.mean(s**2, axis=1, keepdims=True))
    ref = np.maximum(
        0.5 * s,
        s
        - strength
        * (2.5 * s * (1 - (s / np.maximum(s[:, -1:], 1e-20)) ** 4) + 0.15 * rms),
    )
    a = s[active]
    f = ref[active]
    g = grad[active]
    if mode in ("guided", "reverse"):
        new = equal_motion(a, f, g if mode == "guided" else -g)
    elif mode == "scalar":
        new = a * np.linalg.norm(f) / max(np.linalg.norm(a), 1e-24)
    elif mode == "identity":
        new = a
    else:
        new = f
    mult = np.ones_like(s)
    mult[active] = new / a
    transform = (left * mult[:, None, :]) @ right
    norm = max(np.linalg.norm(a), 1e-24)
    record = dict(
        norm_ratio=np.linalg.norm(new) / norm,
        relative_step=np.linalg.norm(new - a) / norm,
        ref_norm=np.linalg.norm(f) / norm,
        ref_step=np.linalg.norm(f - a) / norm,
        predicted_vs_fixed=(new - f) @ g,
        zeroed=int(np.sum(new == 0)),
        max_gain=float(mult.max()),
    )
    return transform.astype(np.float32), record, np.stack([s, ref, grad, mult])


def intervene(params, grads, strength, mode):
    """MLX. Return only updated lora_b arrays for load_weights, plus diagnostics.
    Supply a flat mapping of lora_a/lora_b and corresponding ascent gradients.
    All sites must have the same rank and LoRA scale.
    """
    import mlx.core as mx

    keys = sorted(k for k in params if k.endswith(".lora_b"))
    if not keys:
        raise ValueError("no LoRA factors")
    rows = []
    for k in keys:
        a, b = params[k[:-1] + "a"].astype(mx.float32), params[k].astype(mx.float32)
        bb = b @ b.T
        rows.append(
            mx.stack(
                [
                    a.T @ a,
                    bb,
                    (
                        grads[k].astype(mx.float32) @ b.T
                        if grads is not None
                        else mx.zeros_like(bb)
                    ),
                ]
            )
        )
    gram = np.asarray(mx.stack(rows))
    transform, info, detail = spectral_map(
        gram[:, 0], gram[:, 1], gram[:, 2], strength, mode
    )
    T = mx.array(transform)
    return (
        {
            k: (T[i] @ params[k].astype(mx.float32)).astype(params[k].dtype)
            for i, k in enumerate(keys)
        },
        info,
        detail,
    )
