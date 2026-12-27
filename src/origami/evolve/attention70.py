"""Continuous query and key interventions inside a frozen causal decoder."""

from contextlib import contextmanager
import numpy as np
from .engram import _finite
from .consolidation_backend import matrix
from .residual68 import pool


def unrotate(v, positions, base):
    """Inverse full-width, split-half rotary map, before the model applies RoPE."""
    w = v.shape[-1] // 2
    theta = np.asarray(positions)[..., None] * base ** (-np.arange(w) / w)
    a, b = np.split(v, 2, axis=-1)
    c, s = np.cos(theta), np.sin(theta)
    return np.concatenate([a * c + b * s, b * c - a * s], axis=-1).astype(np.float32)


def _hf_padded(batch):
    # ID 0 repeated after short inputs can overflow FP16 on SmolLM2.
    # Repeat each final real token and exclude all pad states before pooling.
    a = matrix(batch)
    for i, ids in enumerate(batch):
        a[i, len(ids) :] = ids[-1]
    return a


def _hf_pool(array, lens):
    mask = np.arange(array.shape[1])[None, :] < np.asarray(lens)[:, None]
    return pool(_finite(np.where(mask[:, :, None], array, 0.0)), lens)


def features(engine, ids):
    """No pooling across examples. Use the same three depths in both backends."""
    m = engine.net.model
    depths = (0, len(m.layers) // 2, len(m.layers) - 1)
    out = []
    with engine._original():
        for i in range(0, len(ids), 16):
            batch = ids[i : i + 16]
            lens = list(map(len, batch))
            a = matrix(batch)
            if engine.backend == "mlx":
                import mlx.core as mx
                from mlx_lm.models.base import create_attention_mask

                x = m.embed_tokens(mx.array(a))
                mask = create_attention_mask(x)
                states = [x]
                for j, layer in enumerate(m.layers[:-1], 1):
                    x = layer(x, mask)
                    if j in depths:
                        states.append(x)
                mx.eval(*states)
                rows = [
                    pool(np.array(y.astype(mx.float32), copy=True), lens)
                    for y in states
                ]
            else:
                import torch

                with torch.inference_mode():
                    y = m(
                        input_ids=torch.as_tensor(
                            _hf_padded(batch), device=engine.device, dtype=torch.long
                        ),
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    rows = [
                        _hf_pool(y.hidden_states[d].float().cpu().numpy(), lens)
                        for d in depths
                    ]
            out.append(np.column_stack(rows))
    return _finite(np.vstack(out).astype(np.float32))


class _Write:
    def __init__(self, layer, values, positions, heads, ledger):
        import mlx.core as mx

        self.layer = layer
        self.values = mx.array(values)
        self.pos = mx.array(positions, dtype=mx.int32)
        self.heads = heads
        self.ledger = ledger

    def __call__(self, x):
        import mlx.core as mx

        y = self.layer(x)
        h = y.reshape(*y.shape[:2], self.heads, -1)
        before = h[:, self.pos]
        # Leave every unselected token unchanged, including the output values.
        h = h.at[:, self.pos].add(self.values[:, :, None, :].astype(y.dtype) - before)
        actual = h[:, self.pos].astype(mx.float32)
        self.ledger.append(
            (
                mx.max(mx.linalg.norm(actual, axis=-1)),
                mx.max(mx.abs(actual - self.values[:, :, None, :])),
            )
        )
        return h.reshape(y.shape)


class Receiver:
    def __init__(self, n):
        self.n = n
        self.m = m = n.net.model
        self.mlx = n.backend == "mlx"
        cfg = m.args if self.mlx else n.net.config
        if (
            getattr(cfg, "model_type", None) not in ("llama", "qwen2")
            or getattr(cfg, "rope_traditional", False)
            or getattr(cfg, "rope_interleaved", False)
            or getattr(m, "swa_idx", None) is not None
            or getattr(m, "pipeline_size", 1) != 1
            or "sliding_attention" in (getattr(cfg, "layer_types", None) or [])
            or not all(hasattr(block, "self_attn") for block in m.layers)
        ):
            raise ValueError("Use a full-attention dense Llama or Qwen2 decoder")
        rope = (
            getattr(cfg, "rope_parameters", None)
            or getattr(cfg, "rope_scaling", None)
            or {}
        )
        if (
            rope.get("rope_type", rope.get("type", "default")) != "default"
            or rope.get("partial_rotary_factor", 1) != 1
        ):
            raise ValueError("Only unscaled full rotary coordinates are supported")
        self.hidden = cfg.hidden_size
        self.base = float(rope.get("rope_theta", getattr(cfg, "rope_theta", 10000.0)))
        self.h = cfg.num_attention_heads
        self.g = cfg.num_key_value_heads
        self.width = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.h
        if (
            not 8 <= self.width <= 256
            or self.width % 2
            or self.base <= 0
            or not np.isfinite(self.base)
        ):
            raise ValueError("Invalid attention dimensions")

    @contextmanager
    def _write(self, sites, query, keys, slots, last, ledger):
        undo = []

        def hf_hook(v, pos, heads):
            import torch

            def hook(module, args, y):
                h = y.view(*y.shape[:2], heads, -1).clone()
                t = torch.as_tensor(v, device=y.device)[:, :, None, :]
                h[:, pos] = t.to(y.dtype)
                actual = h[:, pos].float()
                ledger.append((actual.norm(dim=-1).amax(), (actual - t).abs().amax()))
                return h.reshape_as(y)

            return hook

        try:
            for j in sites:
                att = self.m.layers[j].self_attn
                for attr, v, pos, heads in [
                    ("q_proj", query, [last], self.h),
                    ("k_proj", keys, slots, self.g),
                ]:
                    proj = getattr(att, attr)
                    if self.mlx:
                        setattr(att, attr, _Write(proj, v, pos, heads, ledger))
                        undo.append(
                            lambda att=att, attr=attr, p=proj: setattr(att, attr, p)
                        )
                    else:
                        handle = proj.register_forward_hook(hf_hook(v, pos, heads))
                        undo.append(handle.remove)
            yield
        finally:
            for restore in reversed(undo):
                restore()

    def read(self, labels, q, k, sites, *, stem="\nName:", sharpness=32.0):
        """Q and K are independent inputs. Only the native model sees them jointly."""
        if (
            not isinstance(labels, (list, tuple))
            or not 2 <= len(labels) <= 8
            or any(
                not isinstance(t, str) or not t.strip() or len(t) > 64 for t in labels
            )
        ):
            raise ValueError("Use 2..8 output names")
        if not isinstance(stem, str) or not stem.strip() or len(stem) > 100:
            raise ValueError("Invalid name prefix")
        if (
            not 0 < sharpness <= 48
            or len(sites) > 8
            or len(set(sites)) != len(sites)
            or any(type(j) != int or not 0 <= j < len(self.m.layers) for j in sites)
        ):
            raise ValueError("Invalid write budget")
        n = self.n
        tok = n.tok
        special = set(getattr(tok, "all_special_ids", ()))
        if hasattr(tok, "native"):
            special.update(
                i for i, v in tok.native.get_added_tokens_decoder().items() if v.special
            )
        prefix = tok.encode(stem, add_special_tokens=False)
        ids = []
        slots = []
        names = []
        for text in labels:
            part = tok.encode(text, add_special_tokens=False)
            if (
                len(part) != 1
                or part[0] in names
                or part[0] in special
                or part[0] == tok.eos_token_id
                or tok.decode(part) != text
            ):
                raise ValueError(
                    "Use distinct round-tripping single tokens, including leading space"
                )
            ids += prefix
            slots.append(len(ids))
            names += part
            ids += part
        ids += prefix
        if not prefix or len(ids) > min(128, n.cfg.max_length):
            raise ValueError("Invalid receiver template")
        if (
            q.ndim != 2
            or q.shape[1] != self.width - 1
            or not 1 <= len(q) <= 32
            or k.shape != (len(q), len(labels), self.width - 1)
        ):
            raise ValueError("Invalid latent dimensions")
        for a in (q, k):
            if np.max(np.linalg.norm(_finite(a), axis=-1)) > 1.0001:
                raise ValueError("Unbounded input")
        # Last coordinate provides a constant preference for the visible candidate
        # locations over the prompt scaffolding. It cannot rank the candidates.
        query = unrotate(
            np.column_stack([5 * q, np.full(len(q), 4.0)])[:, None, :],
            [len(ids) - 1],
            self.base,
        )
        keys = unrotate(
            np.concatenate([sharpness * k, np.full((*k.shape[:2], 1), 25.0)], axis=-1),
            slots,
            self.base,
        )
        ledger = []
        with (
            n._original(),
            self._write(sites, query, keys, slots, len(ids) - 1, ledger),
        ):
            if self.mlx:
                import mlx.core as mx

                y = self.m(mx.array([ids] * len(q)))[:, -1]
                head = getattr(n.net, "lm_head", None)
                logits = (
                    head(y) if head is not None else self.m.embed_tokens.as_linear(y)
                ).astype(mx.float32)
                best = mx.argmax(logits, axis=-1)
                probs = mx.max(logits, axis=-1) - mx.logsumexp(logits, axis=-1)
                selected = logits[:, mx.array(names)]
                mx.eval(best, probs, selected, y, *[v for pair in ledger for v in pair])
                winners = best.tolist()
                tied = (
                    mx.sum(logits == mx.max(logits, axis=1, keepdims=True), axis=1) > 1
                ).tolist()
                gaps = np.array(selected, copy=True)
                logp = np.array(probs, copy=True)
                h = np.array(y.astype(mx.float32), copy=True)
            else:
                import torch

                with torch.inference_mode():
                    y = self.m(
                        input_ids=torch.tensor([ids] * len(q), device=n.device),
                        use_cache=False,
                    ).last_hidden_state[:, -1]
                    logits = n.net.lm_head(y).float()
                    winners = logits.argmax(-1).tolist()
                    tied = (
                        (logits == logits.amax(-1, keepdim=True)).sum(-1) > 1
                    ).tolist()
                    gaps = logits[:, names].cpu().numpy()
                    logp = (logits.amax(-1) - torch.logsumexp(logits, -1)).cpu().numpy()
                    h = y.float().cpu().numpy()
        if len(ledger) != 2 * len(sites):
            raise RuntimeError("Missing attention hook")
        observed = np.asarray([[x.item(), y.item()] for x, y in ledger], float).reshape(
            -1, 2, 2
        )
        peak = _finite(observed).max(axis=0, initial=0.0)
        if peak[0, 0] > 6.6 or peak[1, 0] > 55 or peak[:, 1].max() > 0.55:
            raise RuntimeError("Invalid realized write")
        record = dict(
            answers=[None if t else tok.decode([i]) for i, t in zip(winners, tied)],
            tied=tied,
            ids=winners,
            candidate_logits=_finite(gaps).tolist(),
            log_probability=_finite(logp).tolist(),
            positions=len(ids) * len(q),
            sites=list(sites),
            max_query=float(peak[0, 0]),
            max_key=float(peak[1, 0]),
            max_rounding_error=float(peak[:, 1].max()),
        )
        return record, _finite(h)
