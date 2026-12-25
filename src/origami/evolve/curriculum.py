"""Supervise relational geometry at the input to the last decoder block."""

from collections import defaultdict
import numpy as np

OBJECTIVES = ("off", "shuffle", "staged", "output", "category", "intrinsic")


def check_config(cfg):
    if (
        cfg.curriculum not in OBJECTIVES
        or type(cfg.geometry_weight) not in (int, float)
        or not 0 <= cfg.geometry_weight <= 10
    ):
        raise ValueError("Check curriculum and geometry_weight")
    if cfg.curriculum != "off" and (
        cfg.candidates
        or cfg.rehearsal != "paired"
        or cfg.depth < 2
        or cfg.counterfactual
        or cfg.format_objective != "off"
        or cfg.interference
    ):
        raise ValueError(
            "Curriculum requires supervised paired rehearsal, depth >= 2 and no other pair objective"
        )


def curriculum_rows(rows, coordinates):
    """Compile verified pairs. Stage and coordinates stay out of the tokenized prompts."""
    if not isinstance(coordinates, dict) or not 2 <= len(coordinates) <= 128:
        raise ValueError("Map 2–128 distinct answers to numeric vectors")
    dim = None
    for key, v in coordinates.items():
        if (
            not isinstance(key, str)
            or not key
            or key.strip() != key
            or not isinstance(v, (tuple, list))
            or not 1 <= len(v) <= 16
            or any(type(x) not in (float, int) or not -10000 <= x <= 10000 for x in v)
            or dim not in (None, len(v))
        ):
            raise ValueError("Expected finite equal-width vectors of dimension 1–16")
        dim = len(v)
    groups = defaultdict(list)
    additive = None
    for i, r in enumerate(rows):
        if (
            i >= 4096
            or not isinstance(r, dict)
            or set(r) - {"path"} != {"prompt", "answer", "pair", "stage"}
        ):
            raise ValueError("Use up to 4096 rows with prompt, answer, pair, stage")
        if (
            type(r["stage"]) is not int
            or not 0 <= r["stage"] <= 99
            or any(
                not isinstance(r[k], str) or not r[k].strip()
                for k in ("pair", "prompt", "answer")
            )
            or r["answer"].strip() not in coordinates
        ):
            raise ValueError("Missing answer vector or invalid stage")
        if additive is None:
            additive = "path" in r
        if additive != ("path" in r):
            raise ValueError("Provide paths for all examples or none")
        if additive:
            path = r["path"]
            if (
                not isinstance(path, (list, tuple))
                or not 1 <= len(path) <= 64
                or any(not isinstance(c, str) or c not in coordinates for c in path)
            ):
                raise ValueError("Supply a path of 1–64 declared relation keys")
        groups[r["pair"]].append(r)
    if len(groups) < 2:
        raise ValueError("Use at least two pairs for meaningful alignment")

    def vector(r):
        if additive:
            return tuple(
                sum(axis) for axis in zip(*(coordinates[c] for c in r["path"]))
            )
        return coordinates[r["answer"].strip()]

    out = []
    for i, p in enumerate(groups.values()):
        if (
            len(p) != 2
            or p[0]["stage"] != p[1]["stage"]
            or p[0]["answer"].strip() == p[1]["answer"].strip()
        ):
            raise ValueError("Supply two different answers per pair at the same stage")
        vectors = [",".join(str(x) for x in vector(r)) for r in p]
        # Bind the orientation. Reordering an already compiled pair would silently
        # teach each example the other example's vector.
        marker = 2 * i + int(p[0]["answer"].strip() > p[1]["answer"].strip())
        pair = f'{p[0]["stage"]}~{vectors[0]}~{vectors[1]}~{marker}'
        if additive:
            pair = "+" + pair
        coordinates_for(pair)
        if len(pair) > 100:
            raise ValueError("Use more compact relation coordinates")
        out.extend(dict(prompt=r["prompt"], answer=r["answer"], pair=pair) for r in p)
    return out


def coordinates_for(pair):
    if not isinstance(pair, str) or pair.count("~") != 3:
        raise ValueError("Use curriculum_rows to compile paired lessons")
    level, u, v, key = pair.split("~")
    a, b = [tuple(map(float, x.split(","))) for x in (u, v)]
    if (
        not key.isdecimal()
        or not 0 <= int(level) <= 99
        or len(a) != len(b)
        or not 1 <= len(a) <= 16
        or not all(abs(x) <= 10000 for x in a + b)
        or a == b
    ):
        raise ValueError("Invalid stage or paired vectors")
    return int(level), a, b


class CurriculumBatches:
    """First sweep from simpler to harder tasks, then interleaved complete sweeps."""

    def __init__(self, lessons, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.groups = defaultdict(list)
        self.pool = list(lessons)
        self.seen = set()
        self.queue = []
        self.sweeps = 0
        targets = {}
        ids = set()
        endpoints = {}
        dimensions = set()
        modes = set()
        for p in lessons:
            if len(p) != 2 or p[0][3] != p[1][3] or p[0][3] in ids:
                raise ValueError("Use distinct linked pairs")
            stage, a, b = coordinates_for(p[0][3])
            if int(p[0][3].split("~")[-1]) % 2 != int(p[0][2] > p[1][2]):
                raise ValueError("Keep the original order within each compiled pair")
            ids.add(p[0][3])
            modes.add(p[0][3].startswith("+"))
            dimensions.add(len(a))
            for r, v in zip(p, (a, b)):
                if cfg.curriculum == "output" and r[1] is not None:
                    if endpoints.setdefault(r[2], r[1][0]) != r[1][0]:
                        raise ValueError("Use consistent first answer tokens")
                if targets.setdefault(r[2], v) != v and not p[0][3].startswith("+"):
                    raise ValueError("Conflicting answer geometry")
            self.groups[stage].append(p)
        if len(set(endpoints.values())) != len(endpoints):
            raise ValueError("Output alignment needs distinct first tokens per answer")
        if (
            len(ids) < 2
            or not 2 <= len(targets) <= 128
            or len(dimensions) != 1
            or len(modes) != 1
        ):
            raise ValueError("Inconsistent curriculum dimensions")
        self.additive = modes.pop()
        self.dimension = len(next(iter(targets.values())))

    def draw(self):
        result = []
        while len(result) < self.cfg.batch:
            if not self.queue:
                if self.sweeps or self.cfg.curriculum == "shuffle":
                    self.queue = self.pool.copy()
                    self.rng.shuffle(self.queue)
                else:
                    for stage in sorted(self.groups, reverse=True):
                        group = self.groups[stage].copy()
                        self.rng.shuffle(group)
                        self.queue.extend(group)
                self.sweeps += 1
            p = self.queue.pop()
            self.seen.add(p[0][3])
            result.extend(p)
        return result, len(result) // 2

    def summary(self, stats):
        value, match = np.mean(stats, axis=0)[4:]
        return dict(
            distinct=len(self.seen),
            pairs=len(self.pool),
            target="sum" if self.additive else "answer",
            stages=len(self.groups),
            dimension=self.dimension,
            loss=float(value),
            alignment=float(match),
        )


def aligned_loss(hidden, coords, backend):
    """One minus centered linear kernel alignment. Both arguments are [case, feature]."""
    if backend == "mlx":
        import mlx.core as xp
    elif backend == "hf":
        import torch as xp
    else:
        raise ValueError("Unknown backend")
    if (
        hidden.ndim != 2
        or coords.ndim != 2
        or len(hidden) != len(coords)
        or len(hidden) < 2
    ):
        raise ValueError("Use aligned nonempty matrices")

    def gram(x):
        h = x - x.mean(0)
        k = h @ h.T
        return k / xp.sqrt((k * k).sum() + 1e-12)

    return 1 - (gram(hidden) * gram(coords)).sum()


def hidden_forward(engine, batch):
    """Take the residual at the last prompt token, before the answer or its EOS."""
    captured = []
    layers = engine.net.model.layers
    last = layers[-1]
    positions = [len(q) - 1 for q, *_ in batch]
    if engine.backend == "hf":
        import torch

        def record(module, args):
            h = args[0]
            captured.append(
                h[
                    torch.arange(len(batch), device=h.device),
                    torch.tensor(positions, device=h.device),
                ].float()
            )

        handle = last.register_forward_pre_hook(record)
        try:
            z, y = engine._forward(batch)
        finally:
            handle.remove()
    else:
        import mlx.core as mx

        class Tap:
            def __getattr__(self, name):
                return getattr(last, name)

            def __call__(self, h, *args, **kwargs):
                captured.append(
                    h[mx.arange(len(batch)), mx.array(positions)].astype(mx.float32)
                )
                return last(h, *args, **kwargs)

        layers[-1] = Tap()
        try:
            z, y = engine._forward(batch)
        finally:
            layers[-1] = last
    if len(captured) != 1:
        raise ValueError("Need one accessible last transformer block")
    return z, y, captured[0]


def curriculum_forward(engine, batch):
    z, y, h = hidden_forward(engine, batch)
    backend = engine.backend
    if backend == "mlx":
        import mlx.core as xp

        tensor = lambda x: xp.array(x, dtype=xp.float32)
    else:
        import torch as xp

        tensor = lambda x: xp.tensor(x, device=h.device, dtype=xp.float32)
    method = engine.config.curriculum
    coords = [v for r in batch[::2] for v in coordinates_for(r[3])[1:]]
    target = tensor(coords)
    # Per-row RMS limits accidental length and activation-scale effects.
    x = h / xp.sqrt((h * h).mean(-1, keepdims=True) + 1e-8)
    loss = aligned_loss(x, target, backend)
    match = 1 - loss
    if method == "category":
        ids = [r[2] for r in batch]
        equality = tensor([[float(a == b) for b in sorted(set(ids))] for a in ids])
        loss = aligned_loss(x, equality, backend)
    elif method == "output":
        ids = sorted({t[0] for _, t, *_ in batch})
        loss = aligned_loss(
            z[:, 0, xp.array(ids) if backend == "mlx" else ids], target, backend
        )
    elif method in ("shuffle", "staged"):
        loss = loss * 0
    return z, y, loss, match


def predict_coordinates(
    primitive_states, primitive_targets, query_states, *, ridge=0.1
):
    """Decode query coordinates using only labelled primitives. No query labels or model updates."""
    if type(ridge) not in (int, float) or not 1e-8 <= ridge <= 100:
        raise ValueError("Use ridge in [1e-8, 100]")
    arrays = []
    for values in (primitive_states, primitive_targets, query_states):
        a = np.asarray(values)
        if (
            a.ndim != 2
            or min(a.shape) < 1
            or a.shape[0] > 1024
            or a.shape[1] > 32768
            or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
            or np.max(np.abs(a.astype(float))) > 1e15
        ):
            raise ValueError("Require bounded real matrices with up to 1024 rows")
        arrays.append(a.astype(np.float64))
    h, y, q = arrays
    if len(h) < 2 or len(h) != len(y) or h.shape[1] != q.shape[1] or y.shape[1] > 16:
        raise ValueError(
            "Provide compatible states and 1–16 target coordinates per primitive"
        )

    def rms(x):
        return x / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-8)

    x = rms(h)
    test = rms(q) - x.mean(0)
    x -= x.mean(0)
    k = x @ x.T
    if k.trace() <= 1e-12 or (y == y[0]).all():
        raise ValueError("The reference set needs variation in states and targets")
    center = y.mean(0)
    alpha = np.linalg.solve(k + ridge * k.trace() / len(k) * np.eye(len(k)), y - center)
    return center + (test @ x.T) @ alpha
