"""Test sufficiency and cancellation at the following block."""

import numpy as np
from .verify import require


def charge(session, ids, ledger, name, edited=False):
    """Charge completed passes immediately, even if a later check fails."""
    ledger.append(name)
    session._work["prefills"] += 1
    session._work["prompt_tokens"] += len(ids)
    session._work["edits"] += int(edited)


def intervene(session, m, A, report, *, ledger=None):
    if ledger is None:
        ledger = []
    require(m["info"]["profile"] == session.profile, "checkpoint mismatch")
    b = session._backend
    target = report["site"]  # zero-based index of the *next* block
    ids = m["calls"][0]["ids"]
    delta = A["delta" + str(2 * len(m["options"]))].copy()
    out = {}
    for tag, mode, enabled in [
        ("transplant", "edit", False),
        ("cancel", "edit", True),
        ("reverse_transplant", "reverse", False),
        ("reverse_cancel", "reverse", True),
    ]:
        moved = mode + "_after"
        incoming = A[moved if enabled else "clean_after"]
        replacement = A["clean_after" if enabled else moved][-1].copy()
        step = delta if mode == "edit" else -delta
        seen = []
        layers = b.layers
        if hasattr(b, "torch"):
            T = b.torch

            def pre(_module, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                seen.append(x[0].detach().float().cpu().numpy().copy())
                y = x.clone()
                y[0, -1] = T.as_tensor(replacement, device=x.device, dtype=x.dtype)
                if args:
                    return (y, *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": y}

            handle = layers[target].register_forward_pre_hook(pre, with_kwargs=True)
        else:
            mx = b.engine.mx

            class Patch:
                def __getattr__(self, key):
                    return getattr(layers[target], key)

                def __call__(self, x, *args, **kwargs):
                    seen.append(np.array(x[0].astype(mx.float32)))
                    y = mx.concatenate(
                        [
                            x[:, :-1],
                            mx.array(replacement, dtype=x.dtype)[None, None, :],
                        ],
                        axis=1,
                    )
                    return layers[target](y, *args, **kwargs)

            b.layers = list(layers)
            b.layers[target] = Patch()
        try:
            _, z, _ = b.run(ids, (), (target, step) if enabled else None, 0)
            charge(session, ids, ledger, tag, True)
        finally:
            if hasattr(b, "torch"):
                handle.remove()
            else:
                b.layers = layers
        require(
            len(seen) == 1 and np.array_equal(incoming, seen[0]),
            "unexpected next-layer input",
        )
        out[tag] = z.copy()
    out["reverse_direct"] = b.run(ids, (), (target, -delta), 0)[1].copy()
    charge(session, ids, ledger, "reverse_direct", True)
    out["fresh"] = b.run(ids, (), None, 0)[1].copy()
    charge(session, ids, ledger, "fresh")
    if hasattr(b, "engine"):
        mx = b.engine.mx
        net = b.engine.net
        hidden = net.model(mx.array([ids]))
        charge(session, ids, ledger, "projection_trunk")
        # Use the same unedited trunk twice. Vary only the shape of the tied output projection.
        for name, x in [("all_positions", hidden), ("last_only", hidden[:, -1])]:
            logits = net.model.embed_tokens.as_linear(x)
            out[name] = np.asarray(
                (logits[0, -1] if name == "all_positions" else logits[0]).astype(
                    mx.float32
                )
            ).copy()
    return out


def check(A, out):
    pairs = [("transplant", "edit_logits"), ("cancel", "clean_logits"), ("fresh", "z0")]
    if "reverse_direct" in out:
        pairs.extend(
            [
                ("reverse_direct", "reverse_logits"),
                ("reverse_transplant", "reverse_logits"),
                ("reverse_cancel", "clean_logits"),
            ]
        )
    required = len(pairs)
    if "all_positions" in out:
        pairs.extend([("all_positions", "native"), ("last_only", "z0")])
    for k, v in pairs:
        require(
            out[k].shape == A[v].shape and np.isfinite(out[k]).all(),
            "invalid control shape or values",
        )
    errors = {k: float(np.max(abs(out[k] - A[v]))) for k, v in pairs}
    require(
        all(v == 0 for v in list(errors.values())[:required]),
        f"causal replay failed {errors}",
    )
    return errors


def replay(session, result):
    """Only the stored local prompt is replayed. Nothing is written to the checkpoint."""
    from .capture import parameters

    report = result.verify()
    require(report["level"] == "causal", "causal evidence required")
    m, a, _ = result._evidence
    require(session.profile == m["info"]["profile"], "checkpoint mismatch")
    b = session._backend
    ids = m["calls"][0]["ids"]
    from ..portable.agent import _prompt, _label_ids

    require(
        ids == session._ids(_prompt(m["question"], m["options"]))
        and m["labels"] == _label_ids(session)[: len(m["options"])],
        "tokenizer mismatch",
    )
    require(parameters(b) == m["before"], "wrong parameter digest")
    out = intervene(session, m, a, report)
    require(parameters(b) == m["after"], "parameter change")
    return check(a, out)
