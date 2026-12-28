"""Native MLX kernels for Evolve. Policy, gates and evidence use the common engine."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..learning.generative import divergence
from ..portable.backend import AppleDecoder
from .engine import Evolve
from .artifacts import Artifact
from .boundary import BINS, lexical
from .traces import unit


class Tokenizer:
    def __init__(self, base):
        self.native = base.engine.tok
        self.eos_token_id = int(np.atleast_1d(base.engine.cfg["eos_token_id"])[0])

    def encode(self, text, *, add_special_tokens=False):
        return self.native.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, *, clean_up_tokenization_spaces=False):
        return self.native.decode(ids, skip_special_tokens=False)


class Projection(nn.Module):
    def __init__(self, base, rank, rng, width):
        super().__init__()
        self.base = base
        out = base.weight.shape[0]
        if min(out, width) < rank:
            raise ValueError("Use a smaller fold rank")
        span = 1 / math.sqrt(width)
        self.A = mx.array(rng.uniform(-span, span, (rank, width)).astype(np.float32))
        self.B = mx.zeros((out, rank))
        self.enabled = True
        self.gate = None

    def __call__(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        delta = (x.astype(mx.float32) @ self.A.T) @ self.B.T
        updated = y + (2 * delta).astype(y.dtype)
        if self.gate is None:
            return updated
        if y.ndim != 3 or y.shape[0] != self.gate.shape[0]:
            raise ValueError("Incompatible adapter batch")
        return mx.where(self.gate, updated, y)


def _targets(layer):
    if hasattr(layer, "self_attn"):
        yield from (("self_attn", k) for k in ("q_proj", "v_proj", "o_proj"))
    else:
        yield from (("conv", k) for k in ("in_proj", "out_proj"))
    if hasattr(layer, "feed_forward"):
        yield from (("feed_forward", k) for k in ("w1", "w2"))
    else:
        yield from (("mlp", k) for k in ("gate_proj", "down_proj"))


class Fold(Artifact):
    storage = "np"

    def __init__(self, net, fingerprint, cfg):
        layers = net.model.layers
        if cfg.depth > len(layers):
            raise ValueError("Fold depth exceeds the decoder")
        self.blocks = {}
        self.meta = dict(
            schema="origami.evolve.mlx.1",
            base=fingerprint,
            rank=str(cfg.rank),
            depth=str(cfg.depth),
            scale="2",
            scoped=str(cfg.scoped),
            stop=cfg.stop,
            tokens=str(cfg.tokens),
        )
        rng = np.random.default_rng(cfg.seed)
        norm = 0.0
        for i in range(len(layers) - cfg.depth, len(layers)):
            for parent, key in _targets(layers[i]):
                module = getattr(layers[i], parent)
                linear = getattr(module, key)
                weight = linear.weight
                if isinstance(linear, nn.QuantizedLinear):
                    # One projection at a time. No dense copy of the checkpoint.
                    weight = mx.dequantize(
                        weight,
                        linear.scales,
                        linear.biases,
                        group_size=linear.group_size,
                        bits=linear.bits,
                        mode=linear.mode,
                    )
                elif not isinstance(linear, nn.Linear):
                    raise ValueError("Unsupported MLX projection")
                norm += mx.sum(mx.square(weight.astype(mx.float32))).item()
                block = Projection(linear, cfg.rank, rng, weight.shape[1])
                setattr(module, key, block)
                self.blocks[f"{i}.{parent}.{key}"] = block
        self.norm = math.sqrt(norm)
        self.count = sum(v.size for v in self.params.values())
        if self.norm <= 0 or not math.isfinite(self.norm) or self.count > 32000000:
            raise ValueError("Invalid or oversized adapter")
        self.aux = {}
        width = (
            net.model.layers[-1].operator_norm.weight.size
            if hasattr(layers[-1], "operator_norm")
            else net.model.embed_tokens.weight.shape[1]
        )
        if cfg.selective:
            self.meta["boundary"] = "context-ngram-v1"
            self.aux["boundary"] = np.zeros(2 * width + 2 * BINS + 1, np.float32)
        if cfg.scoped:
            self.aux["scope"] = np.zeros(width + 1, np.float32)

    def vector(self, name):
        return self.aux[name]

    @property
    def params(self):
        return {
            f"{name}.{k}": getattr(block, k)
            for name, block in self.blocks.items()
            for k in ("A", "B")
        }

    @property
    def tensors(self):
        return {**self.params, **self.aux}

    def assign(self, values):
        for name, value in values.items():
            path, field = name.rsplit(".", 1)
            setattr(self.blocks[path], field, value)

    def snapshot(self):
        return {k: np.array(v, copy=True) for k, v in self.tensors.items()}

    def restore(self, values):
        expected = self.tensors
        if values.keys() != expected.keys():
            raise ValueError("Incomplete adapter")
        for k, v in values.items():
            if (
                v.shape != expected[k].shape
                or v.dtype != np.float32
                or not np.isfinite(v).all()
            ):
                raise ValueError("Invalid fold weights")
        self.assign({k: mx.array(values[k]) for k in self.params})
        for k in self.aux:
            self.aux[k][:] = values[k]

    def relative(self):
        sq = sum(
            mx.sum((m.B.T @ m.B) * (m.A @ m.A.T)) for m in self.blocks.values()
        ).item()
        if not math.isfinite(sq) or sq < 0:
            raise FloatingPointError("Invalid relative step")
        return 2 * math.sqrt(sq) / self.norm

    def contract(self, factor):
        if not 0 < factor <= 1:
            raise ValueError("Expected contraction")
        for m in self.blocks.values():
            m.B = m.B * factor


def _pads(xs):
    lengths = mx.array([len(x) for x in xs])
    width = max(map(len, xs))
    return mx.array([x + [0] * (width - len(x)) for x in xs]), lengths


def _fork(z, rows):
    i, j, u, v = mx.array(divergence(rows)).T
    return z[i, j, u] - z[i, j, v], z[i + 1, j, v] - z[i + 1, j, u]


def _ce(z, y):
    valid = y != -100
    losses = nn.losses.cross_entropy(z, mx.maximum(y, 0))
    return mx.sum(mx.where(valid, losses, 0)) / valid.sum()


def _adam(params, grad, state, lr):
    # Bias-corrected AdamW, matching the reference defaults and global clipping.
    norm = mx.sqrt(sum(mx.sum(g * g) for g in grad.values()))
    scale = mx.minimum(1.0, 1.0 / (norm + 1e-6))
    step = state["step"] + 1
    moments = {}
    updates = {}
    for k, p in params.items():
        g = grad[k] * scale
        a, b = state["moments"].get(k, (0.0, 0.0))
        a = 0.9 * a + 0.1 * g
        b = 0.999 * b + 0.001 * g * g
        moments[k] = (a, b)
        updates[k] = (1 - lr * 0.01) * p - (lr / (1 - 0.9**step)) * a / (
            mx.sqrt(b / (1 - 0.999**step)) + 1e-8
        )
    mx.eval(norm, updates, moments)
    if not math.isfinite(norm.item()):
        raise FloatingPointError("Nonfinite training gradient")
    state.update(step=step, moments=moments)
    return updates


class AppleEvolve(Evolve):
    def _open(self, model, device, limit):
        base = AppleDecoder(model, limit)
        self.backend = self.device = "mlx"
        self.tok = Tokenizer(base)
        self.net = base.engine.net
        self.vocab_size = base.engine.cfg["vocab_size"]
        return base, Fold

    def _project(self, h):
        return (
            self.net.lm_head(h)
            if hasattr(self.net, "lm_head")
            else self.net.model.embed_tokens.as_linear(h)
        ).astype(mx.float32)

    def _views(self, rows, context):
        out = []
        with self._original():
            for i in range(0, len(rows), self.config.batch):
                group = [r[0] for r in rows[i : i + self.config.batch]]
                ids, lens = _pads(group)
                states = (
                    self.net.model(ids) if context else self.net.model.embed_tokens(ids)
                ).astype(mx.float32)
                mask = mx.arange(ids.shape[1])[None, :] < lens[:, None]
                pool = (states * mask[:, :, None]).sum(1)
                if context:
                    last = states[mx.arange(len(group)), lens - 1]
                    lex = np.stack([lexical(self.tok.decode(q)) for q in group])
                    out.append(
                        np.hstack([unit(np.asarray(pool)), unit(np.asarray(last)), lex])
                        / 2
                    )
                else:
                    out.append(unit(np.asarray(pool)))
                self.work[
                    "scope_positions" if context else "embedding_positions"
                ] += ids.size
        return np.vstack(out)

    def _features(self, rows):
        return self._views(rows, False)

    def _boundary_features(self, rows):
        return self._views(rows, True)

    def _forward(self, rows):
        m = max(len(y) for _, y, *_ in rows)
        # MLX 0.32 vector attention has no backward LSE on short sequences.
        # Future right padding cannot influence any supervised causal position.
        width = max(17, max(len(x) + len(y) - 1 for x, y, *_ in rows))
        if len(rows) * width > 16384 or len(rows) * m * self.vocab_size > 65000000:
            raise ValueError("Reduce training batch or response length")
        ids, _ = _pads([x + y[:-1] for x, y, *_ in rows])
        if ids.shape[1] < width:
            ids = mx.pad(ids, [(0, 0), (0, width - ids.shape[1])])
        positions, _ = _pads(
            [list(range(len(x) - 1, len(x) + len(y) - 1)) for x, y, *_ in rows]
        )
        labels = mx.array([y + [-100] * (m - len(y)) for _, y, *_ in rows])
        h = self.net.model(ids)
        chosen = h[mx.arange(len(rows))[:, None], positions]
        self.work["fit_positions"] += ids.size
        self.work["vocab_rows"] += len(rows) * m
        return self._project(chosen), labels

    def _score(self, rows, features=False):
        losses, vectors = [], []
        tail = self.tok.encode("\n")
        for i in range(0, len(rows), self.config.batch):
            group = rows[i : i + self.config.batch]
            ids, _ = _pads([x + y[:-1] for x, y, *_ in group])
            labels = [token for _, y, *_ in group for token in y]
            if len(labels) * self.vocab_size > 32000000 or ids.size > 16384:
                raise ValueError("Reduce trace batch")
            with self._route(group):
                h = self.net.model(ids)
            chosen = []
            for j, (x, y, *_) in enumerate(group):
                chosen.append(h[j, len(x) - 1 : len(x) + len(y) - 1])
                if features:
                    stop = 1 if y[-1] == self.tok.eos_token_id else len(tail)
                    if len(y) <= stop:
                        raise ValueError("Need at least one response state")
                    vectors.append(
                        np.asarray(
                            h[j, len(x) : len(x) + len(y) - stop]
                            .astype(mx.float32)
                            .mean(0)
                        )
                    )
            ce = np.asarray(
                nn.losses.cross_entropy(
                    self._project(mx.concatenate(chosen)), mx.array(labels)
                )
            )
            offset = 0
            for _, y, *_ in group:
                losses.append(float(ce[offset : offset + len(y)].mean()))
                offset += len(y)
            self.work["fit_positions"] += ids.size
            self.work["vocab_rows"] += len(labels)
        if not np.isfinite(losses).all():
            raise FloatingPointError("Invalid trace loss")
        return np.asarray(losses), vectors

    def _teacher(self, pairs):
        teacher = []
        for pair in pairs:
            ref = nn.log_softmax(self._forward(pair)[0], axis=-1)
            mx.eval(ref)
            teacher.append(ref)
        return teacher

    def _optimizer(self):
        return dict(step=0, moments={})

    def _step(self, batch, pair, reference, sampler, draws, opt):
        cfg = self.config
        adaptive = sampler is not None and cfg.rehearsal == "adaptive"

        def objective(values):
            self.fold.assign(values)
            old, labels = self._forward(pair)
            logp = nn.log_softmax(old, axis=-1)
            valid = labels != -100
            token_kl = (mx.exp(reference) * (reference - logp)).sum(-1)
            kl = mx.sum(mx.where(valid, token_kl, 0)) / valid.sum()
            _, pos, u, v = divergence(pair)[0]
            gap = old[:, pos, u] - old[:, pos, v]
            a, b = gap - (reference[:, pos, u] - reference[:, pos, v])
            drift = ((a - b) / 2) ** 2 + 0.25 * ((a + b) / 2) ** 2
            geometry = mx.array(0.0)
            if cfg.curriculum != "off":
                from .curriculum import curriculum_forward

                z, y, geometry, alignment = curriculum_forward(self, batch)
            else:
                z, y = self._forward(batch)
            ce = _ce(z, y)
            paired = mx.array(0.0)
            need = mx.zeros((0,))
            extra = [geometry, alignment] if cfg.curriculum != "off" else []
            penalty = mx.array(0.0)
            form = mx.array(0.0)
            if cfg.receiver_weight:
                geometry = self._reversal.loss(z, batch, "mlx")
                extra = [geometry]
            if cfg.format_objective != "off":
                from .invariant import components

                a, b = _fork(z, batch)
                extra = components(a, b, cfg.format_objective, "mlx")
                form = extra[0]
            elif cfg.interference:
                from .signal import components

                a, b = _fork(z, batch[: draws * 2])
                paired, penalty, shared, offset = components(a, b, "mlx")
                extra = [penalty, shared, offset]
            elif cfg.counterfactual:
                a, b = _fork(z, batch[: draws * 2])
                paired = nn.softplus(1 - (a + b) * 0.5).mean()
            if adaptive:
                a, b = _fork(z, batch)
                need = mx.sigmoid(-mx.minimum(a, b))
            total = (
                ce
                + (cfg.receiver_weight or cfg.geometry_weight) * geometry
                + cfg.format_weight * form
                + cfg.counterfactual * paired
                + cfg.interference * penalty
                + 0.1 * _ce(old, labels)
                + 0.4 * kl
                + (0.2 if cfg.policy == "invariant" else 0.0) * drift
            )
            if getattr(self, "_plain_sft", False):
                total = ce
            return total, mx.stack([ce, kl, drift, paired, *extra]), need

        params = self.fold.params
        try:
            (loss, stats, need), grad = mx.value_and_grad(objective)(params)
            mx.eval(loss, stats, need, grad)
        finally:
            self.fold.assign(params)
        if not math.isfinite(loss.item()):
            raise FloatingPointError("Nonfinite training")
        if adaptive:
            sampler.feedback(need.tolist(), stats[2].item())
        self.fold.assign(_adam(params, grad, opt, cfg.lr))
        return stats.tolist()

    def _sampler(self, seed):
        key = mx.random.key(seed)

        def sample(z):
            nonlocal key
            key, sub = mx.random.split(key)
            k = min(40, z.shape[1])
            ids = mx.argpartition(-z, k - 1, axis=1)[:, :k]
            logits = mx.take_along_axis(z, ids, axis=1) / 0.75
            col = mx.random.categorical(logits, key=sub)
            return ids[mx.arange(z.shape[0]), col]

        return sample

    def _decode(self, rows, *, paths=None, sample=None):
        from mlx_lm.models.cache import make_prompt_cache

        # Equal-length buckets avoid masking padding inside a recurrent convolution.
        buckets = {}
        for i, r in enumerate(rows):
            buckets.setdefault(len(r[0]), []).append(i)
        results = [None] * len(rows)
        sequences = [None] * len(rows)
        cfg = self.cfg
        for width, indices in buckets.items():
            for start in range(0, len(indices), cfg.decode_batch):
                idx = indices[start : start + cfg.decode_batch]
                group = [rows[i] for i in idx]
                if len(group) * (width + cfg.tokens) > 16384:
                    raise ValueError("Reduce decode_batch")
                with self._route(group):
                    cache = make_prompt_cache(self.net)
                    inputs = mx.array([r[0] for r in group])
                    pieces = []
                    for _ in range(cfg.tokens):
                        z = self._project(self.net.model(inputs, cache=cache)[:, -1])
                        if not pieces and hasattr(paths, "batch"):
                            paths.batch(idx, width, z.dtype)
                        token = mx.argmax(z, axis=1) if sample is None else sample(z)
                        token = mx.where(
                            mx.isfinite(z).all(1), token.astype(mx.int32), -1
                        )
                        mx.eval(token)
                        pieces.append(token)
                        inputs = token[:, None]
                        # Stop only a finished deterministic singleton. Preserve sample
                        # draws and full trace generation in diagnostic calls.
                        if len(group) == 1 and sample is None and paths is None:
                            value = token.item()
                            if value < 0 or value == self.tok.eos_token_id or (
                                cfg.stop == "line" and "\n" in self.tok.decode([value])
                            ):
                                break
                    self.work["decode_positions"] += (width + len(pieces) - 1) * len(
                        group
                    )
                    for i, ids in zip(idx, mx.stack(pieces, axis=1).tolist()):
                        if -1 in ids:
                            raise FloatingPointError("Invalid generated logits")
                        if paths is not None:
                            for j, token in enumerate(ids, 1):
                                if token == self.tok.eos_token_id or (
                                    cfg.stop == "line"
                                    and "\n" in self.tok.decode(ids[:j])
                                ):
                                    break
                            sequences[i] = ids[:j]
                        stopped = self.tok.eos_token_id in ids
                        if stopped:
                            ids = ids[: ids.index(self.tok.eos_token_id)]
                        text = self.tok.decode(ids)
                        if cfg.stop == "line" and "\n" in text:
                            text = text.split("\n", 1)[0]
                            stopped = True
                        results[i] = text.strip() if stopped else None
        if paths is not None:
            paths.extend(sequences)
        return results
