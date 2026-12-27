"""Bounded last-prompt edits on MLX. No fitting, labels or companion inputs here."""

from collections import defaultdict
import numpy as np
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.base import create_attention_mask
from .correction import _lex, _indices, _similarity, tangent_step, parse_record


def batches(n, prompts, block=1):
    if type(block) != int or not 1 <= block <= 24 or not 0 < len(prompts) <= 2048:
        raise ValueError("Invalid batch size")
    buckets = defaultdict(list)
    for j, p in enumerate(prompts):
        rec = parse_record(p)
        if rec is None:
            raise ValueError("Expected an in-scope record")
        enc = n.base.tok.encode(p, add_special_tokens=False)
        if not 0 < len(enc.ids) <= 506:
            raise ValueError("Prompt exceeds 506 tokens")
        options = [n.encode(" " + a) for a in rec[0]]
        if any(len(x) != 1 for x in options) or options[0] == options[1]:
            raise ValueError("Need two distinct single-token codes")
        buckets[len(enc.ids)].append(
            (
                j,
                enc.ids,
                _indices(rec[1], enc.offsets),
                _lex(rec[1]),
                [v[0] for v in options],
            )
        )
    for group in buckets.values():
        for start in range(0, len(group), block):
            yield group[start : start + block]


class Tap:
    def __init__(self, n, batch):
        self.n = n
        self.idx = [r[0] for r in batch]
        self.opts = mx.array([r[4] for r in batch])
        self.ids = mx.array([r[1] for r in batch])
        self.boundary = len(n.m.layers) - 3
        self.cache = make_prompt_cache(n.net)
        self.mask = create_attention_mask(self.ids[:, :, None], self.cache[0])
        self.work = len(batch) * self.ids.shape[1]
        self.tail_count = 0
        self.decode_count = 0
        self.outputs = 0
        h = n.m.embed_tokens(self.ids)
        W = n.m.embed_tokens.weight[self.opts].astype(mx.float32)
        self.diff = W[:, 0] - W[:, 1]
        snapshots = [h]
        gaps = []
        for i, layer in enumerate(n.m.layers[: self.boundary], 1):
            h = layer(h, self.mask, self.cache[i - 1])
            if i in (self.boundary // 3, self.boundary // 2):
                snapshots.append(h)
            if self.boundary - i in (9, 6, 4, 2, 1, 0):
                gaps.append(
                    mx.sum(n.m.norm(h[:, -1]).astype(mx.float32) * self.diff, axis=1)
                )
        self.h = h
        raw = h[:, -1].astype(mx.float32)
        self.axis = np.asarray(self.diff * n.m.norm.weight.astype(mx.float32))
        self.raw = np.asarray(raw)
        g = np.asarray(mx.stack(gaps, axis=1))
        views = [np.asarray(x.astype(mx.float32)) for x in snapshots]
        self.x = np.array(
            [
                item[3] + _similarity([v[j] for v in views], item[2]) + g[j].tolist()
                for j, item in enumerate(batch)
            ],
            float,
        )
        if self.x.shape != (len(batch), 40) or not np.isfinite(self.x).all():
            raise FloatingPointError("Invalid prompt features")

    def _fork(self):
        cache = make_prompt_cache(self.n.net)
        for c, orig in zip(cache[: self.boundary], self.cache[: self.boundary]):
            c.state = orig.state
        return cache

    def branch(self, dose, *, rotate=False, score=False, check=False):
        n = self.n
        delta = tangent_step(self.raw, self.axis, dose)
        if rotate:
            a, b = np.split(delta, 2, axis=-1)
            delta = np.concatenate([b, -a], axis=1)
        h = self.h
        cache = self._fork()
        if score:
            delta = np.zeros_like(delta)
        edit = mx.array(self.raw + delta).astype(h.dtype)
        if np.any(delta):
            h = mx.concatenate([h[:, :-1], edit[:, None]], axis=1)
        self.tail_count += self.work
        for i, layer in enumerate(n.m.layers[self.boundary :], self.boundary):
            h = layer(h, self.mask, cache[i])
        z = n.project(h[:, -1])
        if score:
            # Same signed score change as a nominal gap edit.
            i = mx.arange(len(self.idx))
            v = mx.array(np.asarray(dose, np.float32)) * 0.5
            z[i, self.opts[:, 0]] += v
            z[i, self.opts[:, 1]] -= v
        if check:
            full = n.m.embed_tokens.as_linear(
                n.m(self.ids, cache=make_prompt_cache(n.net))[:, -1]
            ).astype(mx.float32)
            if not mx.all(full == z).item():
                raise ArithmeticError("Split forward differs from native logits")
        actual = np.asarray(edit.astype(mx.float32)) - self.raw
        relative = np.linalg.norm(actual, axis=-1) / np.maximum(
            np.linalg.norm(self.raw, axis=-1), 1e-12
        )
        if np.max(relative) > 0.129:
            raise ArithmeticError("Rounding budget exceeded")
        return cache, z, relative

    def finish(self, branch):
        cache, z, relative = branch
        n = self.n
        count = len(self.idx)
        tokens = [[] for _ in self.idx]
        decoded = [None] * count
        done = [False] * count
        self.outputs += count
        for t in range(6):
            if not mx.all(mx.isfinite(z)).item():
                raise FloatingPointError("Nonfinite logits")
            last = mx.argmax(z, axis=1).astype(mx.int32)
            ids = last.tolist()
            if not t:
                first = ids
                options = z[mx.arange(count)[:, None], self.opts].tolist()
                peak = mx.max(z, axis=1).tolist()
            for j, tok in enumerate(ids):
                if done[j]:
                    continue
                tokens[j].append(tok)
                text = (
                    n.decode(tokens[j])
                    if tok not in n.base.eos
                    else n.decode(tokens[j][:-1])
                )
                if tok in n.base.eos or "\n" in text:
                    decoded[j] = text.split("\n")[0].strip()
                    done[j] = True
            if all(done) or t == 5:
                break
            self.decode_count += count
            z = n.m.embed_tokens.as_linear(
                n.m(last[:, None], cache=cache)[:, -1]
            ).astype(mx.float32)
        return [
            dict(
                text=decoded[i],
                tokens=tokens[i],
                first=first[i],
                scores=options[i],
                peak=peak[i],
                relative=float(relative[i]),
            )
            for i in range(count)
        ]


def observe(n, events, stamp, deadline):
    from .correction import _validate_events
    from time import monotonic

    prompts, y = _validate_events(events)
    rows = [r for g in events for task in ("role", "order") for r in g[task]]
    arms = {str(k): [None] * len(y) for k in (0, -18, 18, -9, 9)}
    x = np.zeros((len(y), 40))
    for j, batch in enumerate(batches(n, prompts)):
        if monotonic() > deadline or mx.get_active_memory() > 24 * 2**30:
            raise TimeoutError("Calibration budget exceeded")
        tap = Tap(n, batch)
        x[tap.idx] = tap.x
        for k, answers in arms.items():
            for idx, result in zip(
                tap.idx,
                tap.finish(
                    tap.branch(np.full(len(batch), int(k)), check=k == "0" and j == 0)
                ),
                strict=True,
            ):
                answers[idx] = result
    return dict(state=stamp, rows=rows, x=x.tolist(), y=y.tolist(), arms=arms)


def respond(n, policy, prompt, method):
    from .correction import _CHECKED, _choose, _request

    record = parse_record(prompt)
    t = Tap(n, next(batches(n, [prompt])))
    if method == "invalid_forced" or (method == "native" and policy is None):
        from .correction import _repair_invalid

        native = t.finish(t.branch([0]))[0]
        answer, action = native["text"], "preserve"
        if method == "invalid_forced":
            answer, action = _repair_invalid(record[0], native)
        return dict(
            answer=answer,
            action=action,
            method=method,
            score=0.0,
            dose=0,
            predicted=None,
            relative=0.0,
            prefix_positions=t.work,
            tail_positions=t.tail_count,
            continuations=t.outputs,
            decode_positions=t.decode_count,
            native=native["text"],
        )
    values = {k: v[0] for k, v in policy.signals(t.x).items()}
    native = None
    if method in _CHECKED or method == "native":
        native = t.finish(t.branch([0]))[0]
    request = _request(method, record[0], values, policy, native)
    alt = None
    if request[0] or native is None:
        alt = t.finish(
            t.branch([request[0]], rotate=method == "rotate", score=method == "score")
        )[0]
        if native is None and not request[0]:
            native = alt
    chosen, action = _choose(method, request, native, alt)
    return dict(
        answer=chosen["text"],
        method=method,
        action=action,
        score=request[1],
        dose=request[0],
        predicted=request[2],
        relative=chosen["relative"],
        prefix_positions=t.work,
        tail_positions=t.tail_count,
        continuations=t.outputs,
        decode_positions=t.decode_count,
        native=native["text"] if native is not None else None,
    )
