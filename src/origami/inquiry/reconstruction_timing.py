"""Time-specific intervention on the signed attention block. One evolving cache."""
import numpy as np
from .reconstruction import inputs, forward, top, design, result, STEPS, GROUPS

def generate_timed(reader, batch, policy, when):
    """Activate the joint features at the start, afterwards, always or never."""
    if when not in ('orig','remove','late','early') or policy['group'] != 'orig':
        raise ValueError('Use a fixed ORIG policy with a valid timing intervention')
    mx = reader.mx
    token, valid, marks = inputs(reader, batch)
    states = reader.m.make_cache()
    w = mx.array(policy['w'], dtype=mx.float32)
    x = token
    words, probs = [], []
    for step in range(STEPS):
        use_joint = when == 'orig' or when == ('early' if step == 0 else 'late')
        group = 'orig' if use_joint else 'pointer'
        z, ptr = forward(reader, x, valid, states, 1)
        k, raw = top(mx, z)
        f = design(mx, token, marks, x[:, -1:], mx.array([[[step]]]), k, raw, ptr, group)
        s = raw + f @ w[:GROUPS[group]]
        idx = mx.argmax(s, axis=-1)
        x = mx.take_along_axis(k, idx[..., None], axis=2)[..., 0]
        p = mx.take_along_axis(z, x[..., None], axis=2)[..., 0] - mx.logsumexp(z, axis=-1)
        words.append(x)
        probs.append(p)
        valid = mx.concatenate([valid, mx.ones_like(x, dtype=mx.bool_)], axis=1)
    ys, ps = mx.concatenate(words, 1), mx.concatenate(probs, 1)
    mx.eval(ys, ps)
    return [dict(result(reader, y, p), pair=b['pair'], prompt=b['prompt'])
            for b, y, p in zip(batch, np.asarray(ys), np.asarray(ps), strict=True)]
