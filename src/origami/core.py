"""A small response-surface experiment. No ML framework required."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from itertools import combinations
from pathlib import Path
import hashlib, json, math, time
import numpy as np


@dataclass(frozen=True)
class Config:
    batch: int = 8
    pilot: int = 4
    steps: int = 24
    seed: int = 42
    risk: float = 0.25
    margin: float = 0.002
    max_harm: float | None = None
    weights: dict[str, float] | None = None
    pairs: bool = True

    def __post_init__(self):
        if any(
            type(x) is not int for x in (self.batch, self.pilot, self.steps, self.seed)
        ):
            raise ValueError("batch, pilot, steps and seed must be integers")
        if (
            self.batch < 2
            or self.batch % 2
            or self.pilot < 1
            or self.steps < self.pilot
            or self.seed < 0
        ):
            raise ValueError(
                "Use an even batch, 1 <= pilot <= steps, and a nonnegative seed"
            )
        if not 0 <= self.risk <= 1 or not math.isfinite(self.margin) or self.margin < 0:
            raise ValueError("risk must be in [0,1] and margin finite and nonnegative")
        if self.max_harm is not None and (
            not math.isfinite(self.max_harm) or self.max_harm < 0
        ):
            raise ValueError("max_harm must be finite and nonnegative")


def allocations(total, k):
    if k == 1:
        yield (total,)
    else:
        for i in range(total + 1):
            for r in allocations(total - i, k - 1):
                yield (i, *r)


def apportion(size, batch):
    raw = batch * np.array(size, dtype=float) / sum(size)
    a = np.floor(raw).astype(int)
    a[np.argsort(a - raw, kind="stable")[: batch - int(a.sum())]] += 1
    return tuple(map(int, a))


def batches(counts, sizes, steps, seed):
    """Deterministic, source-specific streams, shuffled at each wrap."""
    if (
        len(counts) != len(sizes)
        or min(sizes) <= 0
        or min(counts) < 0
        or sum(counts) < 1
    ):
        raise ValueError("Invalid source sizes or draw counts")
    rng = [np.random.default_rng([seed, i]) for i in range(len(sizes) + 1)]
    queues = [[] for _ in sizes]
    for _ in range(steps):
        batch = []
        for i, n in enumerate(counts):
            while len(queues[i]) < n:
                queues[i].extend(rng[i].permutation(sizes[i]).tolist())
            batch.extend((i, queues[i].pop()) for _ in range(n))
        rng[-1].shuffle(batch)
        yield batch


def forecast(w, singles, pairs):
    """Quadratic mixture interpolation through vertices and edge midpoints."""
    w = np.asarray(w, float)
    out = w @ singles
    for (i, j), mid in pairs.items():
        out = out + 4 * w[..., i, None] * w[..., j, None] * (
            mid - (singles[i] + singles[j]) / 2
        )
    return out


def _json(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(p)


def run(task, out, config=Config(), *, compare=True, plan_only=False, progress=None):
    """Train resets to one starting state. Evaluate returns mean loss per skill."""
    t = time.perf_counter()
    c = config
    src = list(task.sources)
    sizes = list(map(int, task.sizes))
    k = len(src)
    if not 2 <= k <= 6 or len(set(src)) != k or len(sizes) != k or min(sizes) < 1:
        raise ValueError("Provide 2–6 unique, nonempty training sources")
    if c.batch < k or math.comb(c.batch + k - 1, k - 1) > 250000:
        raise ValueError(
            "Choose an even batch >= source count with at most 250,000 mixtures"
        )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose a new or empty output directory ({out})")
    calls = []

    def train(a, n):
        if progress:
            progress(f"Training {n} steps · {dict(zip(src, a))}")
        t0 = time.perf_counter()
        task.train(a, n, c.seed)
        calls.append(
            dict(
                counts=list(a),
                steps=n,
                seconds=time.perf_counter() - t0,
                **getattr(task, "work", {}),
            )
        )

    skills = sorted(task.skills)
    if not skills or len(set(skills)) != len(skills):
        raise ValueError("Expected unique skills")
    sw = c.weights if c.weights is not None else dict.fromkeys(skills, 1.0)
    if not isinstance(sw, dict) or set(sw) != set(skills):
        raise ValueError(f"Weights must cover exactly {skills}")
    if not all(isinstance(x, (float, int)) for x in sw.values()):
        raise ValueError("Use numeric skill weights")
    v = np.array([sw[j] for j in skills], float)
    if not np.isfinite(v).all() or min(v) < 0 or not 0 < v.sum() < np.inf:
        raise ValueError("Invalid skill weights")
    v /= v.sum()

    def utility(g):
        return (1 - c.risk) * (g @ v) + c.risk * np.min(g, axis=-1)

    def safe(g):
        return bool(c.max_harm is None or np.min(g) >= -c.max_harm)

    def evaluate(split):
        val = task.evaluate(split)
        if set(val) != set(skills):
            raise ValueError(f"All skills required in {split}")
        x = np.array([val[j] for j in skills], float)
        if x.shape != (len(skills),) or not np.isfinite(x).all():
            raise ValueError("Invalid loss values")
        return x

    balanced = apportion([1] * k, c.batch)
    natural = apportion(sizes, c.batch)
    train(balanced, 0)
    base = evaluate("probe")

    def measure(a):
        train(a, c.pilot)
        return base - evaluate("probe")

    vertices = [tuple(c.batch * int(i == j) for j in range(k)) for i in range(k)]
    S = np.stack([measure(a) for a in vertices])
    P = {}
    if c.pairs:
        for i, j in combinations(range(k), 2):
            a = tuple((x + y) // 2 for x, y in zip(vertices[i], vertices[j]))
            P[i, j] = measure(a)
    grid = np.array(list(allocations(c.batch, k)))
    W = grid / c.batch

    def choose(pairs):
        g = forecast(W, S, pairs)
        scores = utility(g)
        if c.max_harm is not None:
            scores[g.min(1) < -c.max_harm] = -np.inf
        if not np.isfinite(scores).any():
            return balanced
        return tuple(map(int, grid[scores.argmax()]))

    cand = dict(balanced=balanced, proportional=natural, linear=choose({}))
    if P:
        cand["pairwise"] = choose(P)
    # No test query until recipe.json exists. A second split evaluates the short list.
    train(balanced, 0)
    gbase = evaluate("gate")
    cache = {}
    gate = {}
    for name, a in cand.items():
        if a not in cache:
            train(a, c.pilot)
            cache[a] = gbase - evaluate("gate")
        g = cache[a]
        pred = forecast(np.array(a) / c.batch, S, P)
        gate[name] = dict(
            counts=list(a),
            gain=g.tolist(),
            utility=float(utility(g)),
            safe=safe(g),
            forecast=pred.tolist(),
            forecast_mae=float(np.abs(pred - g).mean()),
        )
    valid = [j for j in gate if gate[j]["safe"]]
    winner = max(valid, key=lambda j: gate[j]["utility"]) if valid else None
    reason = "Best eligible validation utility"
    if not winner or (c.max_harm is not None and gate[winner]["utility"] < 0):
        winner = "unchanged"
        reason = "Guard rejected the pilots. Keep the starting model."
    elif (
        gate["balanced"]["safe"]
        and gate[winner]["utility"] <= gate["balanced"]["utility"] + c.margin
    ):
        if c.max_harm is None or gate["balanced"]["utility"] >= 0:
            winner = "balanced"
            reason = (
                "No eligible alternative cleared the margin over balanced sampling."
            )
    a = cand.get(winner, balanced)
    n = 0 if winner == "unchanged" else c.steps
    recipe = dict(
        sources=src,
        counts=list(a) if n else [0] * k,
        steps=n,
        seed=c.seed,
        policy=winner,
        reason=reason,
        config=asdict(c),
        info=getattr(task, "info", {}),
    )
    _json(out / "recipe.json", recipe)
    seal = hashlib.sha256((out / "recipe.json").read_bytes()).hexdigest()
    result = dict(
        version="0.1.0",
        recipe=recipe,
        recipe_sha256=seal,
        skills=skills,
        source_sizes=sizes,
        probe_base=base.tolist(),
        gate_base=gbase.tolist(),
        singles=S.tolist(),
        pairs=[dict(i=i, j=j, gain=g.tolist()) for (i, j), g in P.items()],
        gate=gate,
        weights=v.tolist(),
        grid_size=len(W),
        calls=calls,
        tests={},
    )
    result["planning_steps"] = sum(row["steps"] for row in calls)
    result["planning_seconds"] = time.perf_counter() - t
    if not plan_only:
        train(balanced, 0)
        test0 = evaluate("test")
        result["test_base"] = test0.tolist()
        seen = {}
        final = {**(cand if compare else {}), "selected": a}
        for name, allocation in final.items():
            steps = n if name == "selected" else c.steps
            key = (allocation, steps)
            if key not in seen:
                train(allocation, steps)
                loss = evaluate("test")
                g = test0 - loss
                seen[key] = dict(
                    loss=loss.tolist(),
                    mean=float(loss @ v),
                    gain=g.tolist(),
                    utility=float(utility(g)),
                    within_tolerance=safe(g),
                )
                if key == (a, n) and n:
                    task.save(out / "model")
            result["tests"][name] = seen[key]
    result["seconds"] = time.perf_counter() - t
    from .geometry import geometry

    _json(out / "geometry.json", geometry(result))
    _json(out / "metrics.json", result)
    from .report import render

    render(result, out / "report.html")
    return result
