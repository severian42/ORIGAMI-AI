"""SmolLM3 native projection training. No changes to the attention or tokenizer."""

from __future__ import annotations
from collections import Counter, defaultdict
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from ..integrated.runtime import MLX


class Native:
    def __init__(self, model):
        self.base = MLX(model, memory_limit="16GB", max_length=512)
        if (
            self.base.kind != "smollm3"
            or not self.base.cfg.get("tie_word_embeddings")
            or any(t != "full_attention" for t in self.base.cfg.get("layer_types", []))
        ):
            raise ValueError("Use dense, tied, full-attention SmolLM3 weights")
        self.profile = self.base.fingerprint
        self.net = self.base.net
        self.m = self.net.model
        self.projection = self.m.layers[-1].mlp.down_proj
        self.key = f"model.layers.{len(self.m.layers)-1}.mlp.down_proj.weight"
        self.initial = self.projection.weight
        self.norm = mx.linalg.norm(self.initial.astype(mx.float32)).item()
        self.eps = self.base.cfg["rms_norm_eps"]
        self.work = Counter()
        self.mx = mx
        self.V = self.m.embed_tokens.weight
        self.dtype = self.initial.dtype
        if (
            self.dtype != mx.bfloat16
            or tuple(self.initial.shape) != (2048, 11008)
            or not np.isfinite(self.norm)
            or self.norm <= 0
        ):
            raise ValueError("Expected the original BF16 SmolLM3-3B checkpoint")

    def encode(self, text):
        return self.base.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.base.tok.decode(ids, skip_special_tokens=False)

    def project(self, h):
        return self.m.embed_tokens.as_linear(self.m.norm(h)).astype(mx.float32)

    def capture(self, ids):
        h = self.m.embed_tokens(ids)
        mask = create_attention_mask(h)
        for layer in self.m.layers[:-1]:
            h = layer(h, mask)
        l = self.m.layers[-1]
        shortcut = h + l.self_attn(l.input_layernorm(h), mask)
        from mlx_lm.models.activations import swiglu

        u = l.post_attention_layernorm(shortcut)
        a = swiglu(l.mlp.gate_proj(u), l.mlp.up_proj(u))
        return a, shortcut

    def relative(self, w):
        return (
            mx.linalg.norm(
                w.astype(mx.float32) - self.initial.astype(mx.float32)
            ).item()
            / self.norm
        )

    def set(self, w):
        if (
            w.shape != self.initial.shape
            or w.dtype != self.dtype
            or not mx.isfinite(w).all().item()
        ):
            raise ValueError("Wrong projection")
        self.projection.weight = w

    def greedy(self, prompts, tokens=9):
        """Full model forward from raw text, without any candidate list."""
        from mlx_lm.models.cache import make_prompt_cache

        if (
            type(tokens) != int
            or not isinstance(prompts, (list, tuple))
            or not 1 <= len(prompts) <= 2048
            or not 1 <= tokens <= 64
        ):
            raise ValueError("Use 1–2048 prompts and 1–64 tokens")
        groups = defaultdict(list)
        for i, p in enumerate(prompts):
            if not isinstance(p, str) or not p.strip():
                raise ValueError("Invalid prompt")
            ids = self.encode(p)
            if not 0 < len(ids) <= 512 - tokens:
                raise ValueError("Prompt exceeds budget")
            groups[len(ids)].append((i, ids))
        output = [None] * len(prompts)
        for size, group in groups.items():
            for j in range(0, len(group), 24):
                part = group[j : j + 24]
                cache = make_prompt_cache(self.net)
                batch = mx.array([q for i, q in part])
                words = [[] for _ in part]
                for pos in range(tokens):
                    logits = self.m.embed_tokens.as_linear(
                        self.m(batch, cache=cache)[:, -1]
                    )
                    last = mx.where(
                        mx.isfinite(logits).all(1),
                        mx.argmax(logits, 1).astype(mx.int32),
                        -1,
                    )
                    self.work["generate_positions"] += batch.size
                    for k, token in enumerate(last.tolist()):
                        i = part[k][0]
                        if token < 0:
                            raise FloatingPointError("Nonfinite prediction")
                        if output[i] is not None:
                            continue
                        if token not in self.base.eos:
                            words[k].append(token)
                        text = self.decode(words[k])
                        if token in self.base.eos or "\n" in text:
                            output[i] = text.split("\n")[0].strip()
                    if all(output[i] is not None for i, _ in part):
                        break
                    batch = last[:, None]
        return output


class Bank:
    """Replay the final MLP on compacted rows. Rounding can differ from live generation."""

    def __init__(self, native, rows, verify=True):
        self.n = native
        self.rows = rows
        data = []
        self.index = []
        self.options = {}
        labels = []
        self.spans = []
        for i, r in enumerate(rows):
            q = native.encode(r["prompt"])
            if r.get("options"):
                opts = [native.encode(" " + v) for v in r["options"]]
                if any(len(x) != 1 for x in opts):
                    raise ValueError("Non-token option")
                self.options[i] = [x[0] for x in opts]
                y = native.encode(" " + r["answer"])
            else:
                y = native.encode(" " + r["answer"]) + native.encode("\n")
            if (
                not q
                or len(q) > 496
                or not 1 <= len(y) <= 16
                or len(q) + len(y) > 512
                or native.base.eos.intersection(y)
            ):
                raise ValueError(f"Invalid context or response at row {i}")
            offset = len(labels)
            data.append((q + y[:-1], len(q) - 1, i))
            self.index.extend([i] * len(y))
            self.spans.append(list(range(offset, offset + len(y))))
            labels.extend(y)
        if len(labels) > 8192:
            raise ValueError("Maximum 8192 target positions per bank")
        self.index = np.array(self.index)
        self.labels = np.asarray(labels, dtype=np.int32)
        data.sort(key=lambda item: len(item[0]))
        order = []
        x = []
        skip = []
        step = 0
        while data:
            num = min(24, len(data))
            while len(data[num - 1][0]) * num > 2304:
                num -= 1
            part = data[:num]
            del data[:num]
            length = len(part[-1][0])
            ids = mx.array([a + [0] * (length - len(a)) for a, _, _ in part])
            ix = mx.array([k for k, (a, off, _) in enumerate(part) for _ in a[off:]])
            pos = mx.array([p for a, off, _ in part for p in range(off, len(a))])
            a, b = native.capture(ids)
            ai, bi = a[ix, pos], b[ix, pos]
            mx.eval(ai, bi)
            if verify and step == 0:
                check = native.m(ids)[ix, pos]
                actual = native.m.norm(b + native.projection(a))[ix, pos]
                compact = native.m.norm(bi + native.projection(ai))
                native.work["compact_flips"] += int(
                    mx.sum(
                        mx.argmax(native.m.embed_tokens.as_linear(compact), -1)
                        != mx.argmax(native.m.embed_tokens.as_linear(check), -1)
                    ).item()
                )
                native.work["compact_compared"] += int(check.shape[0])
                err = mx.max(mx.abs(check - actual)).item()
                native.work["identity_checks"] += 1
                if err != 0:
                    raise ArithmeticError(f"Cached receiver drift {err}")
            x.append(ai)
            skip.append(bi)
            native.work["prefix_positions"] += ids.size
            order.extend(t for _, _, i in part for t in self.spans[i])
            step += 1
        idx = mx.array(np.argsort(order).astype(np.int32))
        self.x = mx.concatenate(x)[idx]
        self.skip = mx.concatenate(skip)[idx]
        self.scale = mx.maximum(
            mx.linalg.norm(self.x.astype(mx.float32), axis=-1, keepdims=True), 1e-8
        )
        self.unit = self.x.astype(mx.float32) / self.scale
        mx.eval(self.x, self.skip, self.unit, self.scale)

    def tokens(self, rows):
        return np.asarray([p for i in rows for p in self.spans[i]], dtype=np.int32)

    def logits(self, w, indices):
        selected = mx.array(indices.astype(np.int32))
        h = self.skip[selected] + self.x[selected] @ w.T
        z = self.n.project(h)
        self.n.work["vocab_rows"] += len(indices)
        return h, z

    def info(self, w, indices):
        """Raw token identity and the advantage over the strongest wrong token."""
        pred = []
        gaps = []
        rms = []
        for j in range(0, len(indices), 96):
            sub = indices[j : j + 96]
            h, z = self.logits(w, sub)
            truth = mx.array(self.labels[sub])
            target = z[mx.arange(len(sub)), truth]
            wrong = mx.where(
                mx.arange(z.shape[1])[None, :] == truth[:, None], -mx.inf, z
            )
            margin = target - mx.max(wrong, axis=1)
            predicted = mx.argmax(z, axis=1)
            norm = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2, axis=1) + self.n.eps)
            mx.eval(predicted, margin, norm)
            pred.extend(predicted.tolist())
            gaps.extend(margin.tolist())
            rms.extend(norm.tolist())
        if not np.isfinite(gaps).all():
            raise FloatingPointError("Invalid logit")
        return (
            np.array(pred),
            np.array(gaps, dtype=np.float32),
            np.array(rms, dtype=np.float32),
        )

    def evaluate(self, w, rows):
        rows = list(rows)
        indices = self.tokens(rows)
        if all(r in self.options for r in rows):
            scores = []
            for j in range(0, len(rows), 64):
                sub = indices[j : j + 64]
                _, z = self.logits(w, sub)
                opts = [self.options[i] for i in rows[j : j + 64]]
                ids = mx.array([q + q[:1] * (4 - len(q)) for q in opts])
                v = mx.take_along_axis(z, ids, 1)
                if not mx.isfinite(v).all().item():
                    raise FloatingPointError("Nonfinite protection logits")
                out = mx.take_along_axis(ids, mx.argmax(v, 1)[:, None], 1)
                scores.extend(out.flatten().tolist())
            return np.asarray(scores) == self.labels[indices], np.asarray(scores)
        if self.options:
            raise ValueError("Use a separate bank for multiple choice")
        pred, gap, _ = self.info(w, indices)
        matches = pred == self.labels[indices]
        start = np.cumsum([0] + [len(self.spans[i]) for i in rows][:-1])
        return np.logical_and.reduceat(matches, start), np.minimum.reduceat(gap, start)


def ridge(x, y, lam):
    """Dual ridge, independent of hidden width in the factored linear solve."""
    gram = np.array(x @ x.T)
    gram.flat[:: len(gram) + 1] += np.float32(lam)
    coeff = np.linalg.solve(gram, np.asarray(y))
    if not np.isfinite(coeff).all():
        raise FloatingPointError("Ridge failed")
    return mx.array(coeff.T.copy()) @ x


def suggest(bank, w, idx, margin=6.0):
    n = bank.n
    t = mx.array(idx)
    pred, gaps, rms = bank.info(w, idx)
    scale = bank.scale[t]
    direction = n.V[mx.array(bank.labels[idx])].astype(
        mx.float32
    ) * n.m.norm.weight.astype(mx.float32)
    unit = direction / mx.maximum(mx.sum(direction**2, axis=1, keepdims=True), 1e-8)
    correction = mx.array(np.clip(margin - gaps, 0, 40) * rms)[:, None] * unit / scale
    return correction, pred, gaps


def history_delta(bank, idx, desired, prior, anchor, mode, seed):
    """Fit a linear displacement in the span of past changes. Never sees test data."""
    if not prior:
        return 0.0, []
    X = bank.unit[mx.array(idx)]
    signals = []
    for p in prior:
        shift = X @ p.T
        sensitive = anchor @ p.T
        signals.append(mx.concatenate([shift.flatten(), 0.45 * sensitive.flatten()]))
    basis = mx.stack(signals)
    dim = len(idx) * desired.shape[-1]
    gram = basis @ basis.T
    if mode == "shuffled":
        perm = np.random.default_rng(seed).permutation(len(idx))
        desired = desired[mx.array(perm.astype(np.int32))]
    rhs = basis[:, :dim] @ desired.flatten()
    mx.eval(gram, rhs)
    gram = np.asarray(gram, dtype=np.float64)
    reg = max(float(np.trace(gram)) / len(prior) * 0.15, 1e-9)
    coeff = np.clip(
        np.linalg.solve(gram + reg * np.eye(len(gram)), np.asarray(rhs)), -0.6, 0.9
    )
    if mode == "current":
        coeff[:] = 0.0
    change = sum(float(t) * p for t, p in zip(coeff, prior))
    return change, coeff.tolist()


def solve(bank, source, idx, old, anchors, prior, mode, seed, style, iteration):
    """Current residual, inherited update, paired contrasts and interference constraints."""
    native = bank.n
    indices = bank.tokens(idx)
    alpha, margin, strength = style
    X = bank.unit[mx.array(indices)]
    Y, _, gaps = suggest(bank, source, indices, margin)
    # Teacher captures the latest shared state, not a routed skill.
    old_idx = bank.tokens(old)
    limits = [anchors.unit]
    goals = [mx.zeros((len(anchors.labels), native.initial.shape[0]))]
    if len(old_idx):
        old_x = bank.unit[mx.array(old_idx)]
        correction, _, _ = suggest(bank, source, old_idx, 2.0)
        limits.append(old_x)
        goals.append(0.22 * correction)
    limits = mx.concatenate(limits)
    goals = mx.concatenate(goals)
    change, coef = history_delta(bank, indices, Y, prior, limits, mode, seed)
    pieces = [X, 1.5 * limits]
    moves = [Y, 1.5 * goals]
    if strength:
        # Compare both sides at the first response token at which the answers differ.
        m = {t: k for k, t in enumerate(indices)}
        left = []
        right = []
        for a, b in zip(idx[::2], idx[1::2]):
            for l, r in zip(bank.spans[a], bank.spans[b]):
                if bank.labels[l] != bank.labels[r]:
                    left.append(m[l])
                    right.append(m[r])
                    break
        if left:
            a, b = mx.array(left), mx.array(right)
            pieces.append(strength * (X[a] - X[b]))
            moves.append(strength * (Y[a] - Y[b]))
    mat = mx.concatenate(pieces)
    rhs = mx.concatenate(moves)
    if coef:
        rhs = rhs - mat @ change.T
    update = change + ridge(mat, rhs, alpha)
    w = (source.astype(mx.float32) + update).astype(source.dtype)
    mx.eval(w)
    native.work["ridge_solves"] += 1
    return w, dict(
        ancestry=coef, active_tokens=int((gaps < margin).sum()), anchors=len(limits)
    )


def adam(bank, w, idx, state, lr):
    """Conventional full-vocabulary teacher forcing on the same weight matrix."""
    t = bank.tokens(idx)
    x = bank.x[mx.array(t)]
    h = bank.skip[mx.array(t)]
    truth = mx.array(bank.labels[t])

    def loss(delta):
        from mlx.nn.losses import cross_entropy

        weight = (w.astype(mx.float32) + delta).astype(w.dtype)
        z = bank.n.project(h + x @ weight.T)
        return mx.mean(cross_entropy(z, truth))

    from .apple import _adam

    d = state.get("delta", mx.zeros(w.shape, dtype=mx.float32))
    score, grad = mx.value_and_grad(loss)(d)
    out = _adam({"d": d}, {"d": grad}, state, lr)["d"]
    state["delta"] = out
    bank.n.work["vocab_rows"] += len(t)
    bank.n.work["adam_steps"] += 1
    if not np.isfinite(score.item()):
        raise FloatingPointError("Bad cross entropy")
    return (w.astype(mx.float32) + out).astype(w.dtype)
