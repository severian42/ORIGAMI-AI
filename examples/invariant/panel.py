"""MLX experiment for local Qwen3 and SmolLM3 text checkpoints. Do not serve trial adapters."""

import random, time
from dataclasses import asdict
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from origami.evolve import Evolve, EvolveConfig, format_rows, starter
from origami.evolve.apple import _pads
from study import render, load, pack
from data import TASKS


def prompt(arch, x, q, o, v):
    prefix = "<|begin_of_text|>" if arch == "s3" else ""
    body = render(x, q, o, v).strip()
    if "<|" in body:
        raise ValueError("Chat delimiter in source")
    return (
        prefix
        + "<|im_start|>system\nPick the correct option. Give only A or B.<|im_end|>\n<|im_start|>user\n"
        + body
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def advance(net, h, start, stop):
    for layer in net.layers[start:stop]:
        window = net.sliding_window if getattr(layer, "use_sliding", False) else None
        mask = create_attention_mask(h, None, window_size=window)
        h = layer(h, mask, cache=None)
    return h


def balanced(cases, n):
    groups = {}
    for x in cases:
        key = (x.key.split("-")[0], x.correct)
        groups.setdefault(key, []).append(x)
    kept = {x.key for items in groups.values() for x in items[: n // 8]}
    if len(kept) != n:
        raise ValueError("Uneven classes")
    return [x for x in cases if x.key in kept]


def chunks(rows, size=32):
    keys = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    for start in range(0, len(keys), size):
        indices = keys[start : start + size]
        yield indices, [rows[i] for i in indices]


class Bank:
    """Share only the frozen prefix. Use the same precision and compare against full calls."""

    def __init__(self, e):
        self.cut = len(e.net.model.layers) - e.config.depth
        self.model = e.profile
        self.store = {}
        self.positions = self.checks = 0

    def prefix(self, e, rows):
        if (
            self.model != e.profile
            or self.cut != len(e.net.model.layers) - e.config.depth
        ):
            raise ValueError("Different backbone or adapter boundary")
        ids, _ = _pads([q + y[:-1] for q, y, *_ in rows])
        if ids.shape[1] < 17:
            ids = mx.pad(ids, [(0, 0), (0, 17 - ids.shape[1])])
        if ids.size > 16384:
            raise ValueError("Oversize group")
        self.positions += ids.size
        net = e.net.model
        h = advance(net, net.embed_tokens(ids), 0, self.cut)
        mx.eval(h)
        return h

    def suffix(self, e, rows, h):
        net = e.net.model
        x = net.norm(advance(net, h, self.cut, len(net.layers)))
        width = max(len(y) for _, y, *_ in rows)
        pos, _ = _pads(
            [list(range(len(q) - 1, len(q) + len(y) - 1)) for q, y, *_ in rows]
        )
        labels = mx.array([y + [-100] * (width - len(y)) for _, y, *_ in rows])
        return e._project(x[mx.arange(len(rows))[:, None], pos]), labels

    def key(self, rows):
        return tuple(tuple(q + y[:-1]) for q, y, *_ in rows)

    def fill(self, e, lessons, anchors):
        from origami.evolve.invariant import FormatBatches

        cfg = e.config
        rng = random.Random(cfg.seed)
        plan = FormatBatches(lessons, cfg, random.Random(rng.getrandbits(64)))
        self.store = {}
        for items in anchors + [plan.draw()[0] for _ in range(cfg.steps)]:
            key = self.key(items)
            if key not in self.store:
                self.store[key] = self.prefix(e, items)
        for items in (anchors[0], items):
            self.verify(e, items, self.forward(e, items)[0])

    def forward(self, e, rows):
        h = self.store[self.key(rows)]
        e.work["fit_positions"] += len(rows) * h.shape[1]
        e.work["vocab_rows"] += len(rows) * max(len(y) for q, y, *_ in rows)
        return self.suffix(e, rows, h)

    def verify(self, e, rows, cached):
        full = e._forward(rows)[0]
        if not mx.array_equal(cached, full).item():
            raise ArithmeticError(
                ("prefix mismatch", mx.abs(cached - full).max().item())
            )
        self.checks += 1


def config(seed, method, lr, steps):
    return EvolveConfig(
        seed=seed,
        steps=steps,
        batch=16,
        tokens=6,
        rounds=1,
        depth=2,
        rank=8,
        lr=lr,
        rehearsal="paired",
        format_objective=method,
        format_weight=0.35,
        candidates=0,
        stop="eos",
        step_projection=True,
    )


def setup(model, data, arch):
    start = time.perf_counter()
    cfg = config(42, "augment", 0.0001, 64)
    with Evolve(model, backend="mlx", config=cfg, max_weight_gb=8) as e:
        rows = format_rows(
            balanced(load(data, "train"), 64), render=lambda *a: prompt(arch, *a)
        )
        lessons = pack(e, rows)
        anchors = pack(e, starter()["anchors"])
        bank = Bank(e)
        teacher = e._teacher(anchors)
    print(
        "Prepared training data",
        bank.positions,
        bank.checks,
        round(time.perf_counter() - start, 2),
        flush=True,
    )
    return bank, lessons, anchors, teacher


def fit(e, shared):
    start = time.perf_counter()
    bank, lessons, anchors, teacher = shared
    e._discovery_pairs = None
    if e.profile != bank.model:
        raise ValueError("Mismatched checkpoint")
    e._forward = lambda rows: bank.forward(e, rows)
    try:
        stats = e._learn({}, anchors, teacher, random.Random(e.config.seed), lessons)
    finally:
        del e._forward
    meta = dict(
        config=asdict(e.config),
        stats=stats,
        identifier=e.fold.identifier(),
        relative=e.fold.relative(),
        work=e.work.copy(),
        seconds=time.perf_counter() - start,
    )
    check = anchors[-1]
    bank.verify(e, check, bank.forward(e, check)[0])
    return meta, e.fold.snapshot()


def choices(e, cases, arch, views):
    ids = [e.tok.encode(c) for c in "AB"]
    if any(len(t) != 1 for t in ids):
        raise ValueError("Need single tokens")
    labels = [t[0] for t in ids]
    rows = []
    for x in cases:
        for v in views:
            for flip in (0, 1):
                text = prompt(
                    arch, x.text, x.question, x.choices[::-1] if flip else x.choices, v
                )
                q = e.tok.encode(text)
                if len(q) > e.cfg.max_length:
                    raise ValueError("No truncation allowed")
                rows.append((q, [labels[0]], None, None))
    return rows, labels
