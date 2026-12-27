"""Experimental NEXUS intrinsic binding. No MLX dependency until a model is opened."""

from dataclasses import asdict, dataclass
from pathlib import Path
import math, random, time, shutil
import numpy as np
from .homeostasis import HomeostasisConfig
from .nexus import digest, _atomic, _read, _file
from .consolidation import _check_rows, _fold_check
from .job import _writer


@dataclass(frozen=True)
class BindingConfig:
    """One hidden tap, a bounded number of AdamW steps, four equal validation opportunities."""

    seed: int = 73
    depth: int = 6
    rank: int = 8
    tap: int = 3
    steps: int = 128
    mode: str = "binding"
    lr: float = 0.00025
    weight: float = 0.12

    def __post_init__(self):
        if any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (self.lr, self.weight)
        ):
            raise ValueError("Expected finite scalar settings")
        HomeostasisConfig(
            depth=self.depth,
            rank=self.rank,
            seed=self.seed,
            steps=self.steps,
            lr=self.lr,
            strength=self.weight,
        )
        from .disentangle import MODES

        if (
            type(self.tap) != int
            or not 0 < self.tap < self.depth
            or self.mode
            not in (
                "ce",
                "binding",
                "point",
                "output",
                "wrong",
                "mean",
                *("order_" + k for k in MODES),
            )
        ):
            raise ValueError("Use a supported mode and an interior tap")


def _flatten(events, seen=None):
    if seen is None:
        seen = set(), set()
    keys, texts = seen
    if not isinstance(events, list) or not 1 <= len(events) <= 128:
        raise ValueError("Expected 1–128 events")
    result = []
    for event in events:
        if (
            not isinstance(event, dict)
            or not isinstance(event.get("key"), str)
            or not isinstance(event.get("rows"), list)
            or len(event["rows"]) != 8
        ):
            raise ValueError("Provide a key and two four-row layouts")
        key = " ".join(event["key"].casefold().split())
        if not key or len(key) > 128 or key in keys:
            raise ValueError("Repeated or invalid event")
        keys.add(key)
        rows = _check_rows(event["rows"], texts)
        a, b = [v["answer"] for v in rows[:2]]
        if [r["answer"] for r in rows] != [a, b, b, a] * 2:
            raise ValueError("Expected A B B A twice")
        result.extend(rows)
    return result


def _inputs(teach, dev, rehearsal):
    seen = set(), set()
    train = _flatten(teach, seen)
    valid = _flatten(dev, seen)
    _check_rows(rehearsal, seen[1])
    if len(teach) < 2 or len(rehearsal) < 4:
        raise ValueError("Need two events and two rehearsal pairs")
    return train + rehearsal, valid, seen


def _schedule(cfg, teach, pairs):
    if cfg.mode.startswith("order_"):
        from .disentangle import _order_schedule

        return _order_schedule(cfg, teach, pairs)
    rng = random.Random(cfg.seed)
    order = []
    # Pair disjoint names whenever possible so the exchanged-axis control is informative.
    names = [{r["answer"] for r in event["rows"]} for event in teach]
    eligible = [[j for j, y in enumerate(names) if not x & y] for x in names]
    if cfg.mode == "wrong" and not all(eligible):
        raise ValueError("Wrong-axis checks need disjoint partners")
    batches = []
    for _ in range(cfg.steps):
        if not order:
            order = list(range(len(teach)))
            rng.shuffle(order)
        i = order.pop()
        j = rng.choice(eligible[i] or [k for k in range(len(teach)) if k != i])
        batches.append(
            [4 * k + q for k in (i, j) for q in range(4)]
            + rng.sample(range(len(teach) * 4, len(teach) * 4 + pairs), 2)
        )
    return batches


def score_bindings(events, answers):
    """Exact generated answers. No multiple choice fallback or partial credit for a whole event."""
    rows = _flatten(events)
    if (
        not isinstance(answers, list)
        or len(answers) != len(rows)
        or any(x is not None and not isinstance(x, str) for x in answers)
    ):
        raise ValueError("Incomplete generations")
    hits = np.array([a == r["answer"] for r, a in zip(rows, answers)]).reshape(
        -1, 2, 2, 2
    )
    return dict(
        exact=int(hits.sum()),
        n=hits.size,
        quartets=int(hits.all((2, 3)).sum()),
        reversals=int(hits.all(2).sum()),
        complete=int(hits.all((1, 2, 3)).sum()),
        passed=hits.all((1, 2, 3)).tolist(),
        hits=hits.flatten().tolist(),
    )


def _exact_tokens(n, rows):
    tokens = [n.encode(" " + r["answer"]) for r in rows]
    if any(
        len(t) != 1 or n.decode(t) != " " + r["answer"] for t, r in zip(tokens, rows)
    ):
        raise ValueError(
            "Each leading-space binding answer must round-trip as one token"
        )


def _best(history):
    # Whole cases first, then exact rows, then earlier checkpoint.
    return max(
        range(len(history)),
        key=lambda j: (history[j]["complete"], history[j]["exact"], -j),
    )


def _development(bits):
    a = np.asarray(bits)
    if a.dtype.kind != "b" or a.ndim != 1 or not 8 <= a.size <= 1024 or a.size % 8:
        raise ValueError("Incomplete development panel")
    return dict(
        complete=int(a.reshape(-1, 8).all(1).sum()), exact=int(a.sum()), bits=a.tolist()
    )


def _verification(folder):
    root = Path(folder)
    rec = _read(root / "run.json")
    spec = rec["spec"]
    cfg = BindingConfig(**spec["config"])
    study = rec["study"]
    if (
        digest(spec) != rec["binding"]
        or digest(study) != spec["study"]
        or cfg.steps != len(study["loss"])
        or not np.isfinite(study["loss"]).all()
    ):
        raise ValueError("Changed binding record")
    train, dev, seen = _inputs(**rec["data"])
    if cfg.mode.startswith("order_"):
        from .disentangle import _check_groups

        _check_groups(rec["data"]["dev"])
    if (
        spec["data"] != digest(rec["data"])
        or study["schedule"]
        != _schedule(cfg, rec["data"]["teach"], len(rec["data"]["rehearsal"]) // 2)
        or study["work"]["updates"] != cfg.steps
        or len(study["history"]) != 4
    ):
        raise ValueError("Changed schedule or inputs")
    for item in study["history"]:
        if len(item["bits"]) != len(dev) or item != _development(item["bits"]):
            raise ValueError("Changed validation results")
    if spec["picked"] != (_best(study["history"]) + 1) * (cfg.steps // 4):
        raise ValueError("Changed development choice")
    file = root / "candidate.safetensors"
    if (
        root.is_symlink()
        or file.is_symlink()
        or file.stat().st_size > 150_000_000
        or _file(file) != rec["file"]
    ):
        raise ValueError("Changed candidate file")
    _fold_check(file, rec, spec["candidate"])
    return rec, seen


def verify_binding(folder):
    """Replay schedule, row accounting, development selection and adapter identity without MLX."""
    rec, _ = _verification(folder)
    return {**rec["spec"], "research_only": True}


class BindingLearner:
    """Fit a provisional binding adapter. Fit always returns to the frozen model."""

    def __init__(self, model, *, config=None):
        from .homeostasis_mlx import Receiver

        self.config = BindingConfig() if config is None else config
        if not isinstance(self.config, BindingConfig):
            raise TypeError("Expected BindingConfig")
        c = self.config
        self._shape = c.depth, c.rank, c.seed
        self.n = Receiver(model, *self._shape)
        self._cache = None
        self._seen = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._cache = self._seen = self.n = None

    def _check(self):
        if self.n is None:
            raise RuntimeError("Learner is closed")
        c = self.config
        if not isinstance(c, BindingConfig) or (c.depth, c.rank, c.seed) != self._shape:
            raise ValueError("Reopen with the correct shape or seed")

    def reset(self):
        """Bypass the learned update while preserving the audit exclusion list."""
        self._check()
        self.n.fold.assign(self.n.zero)
        return self

    def load_candidate(self, folder):
        """Explicitly opt in to an unapproved research candidate and restore split exclusions."""
        self._check()
        rec, seen = _verification(folder)
        spec = rec["spec"]
        if spec["config"] != asdict(self.config) or spec["base"] != self.n.profile:
            raise ValueError("Wrong model or configuration")
        try:
            stamp = self.n.fold.load(
                Path(folder) / "candidate.safetensors", audit_digest=rec["binding"]
            )
            if stamp != spec["candidate"]:
                raise ValueError("Wrong binding state")
        except Exception:
            self.reset()
            raise
        self._seen = seen
        return self

    def generate(self, prompts, *, tokens=6):
        """Greedy, full-vocabulary, one prompt per response, with no diagnostic patch."""
        self._check()
        return self.n.greedy(prompts, tokens=tokens)

    def _audit_rows(self, events):
        self._check()
        seen = None if self._seen is None else tuple(s.copy() for s in self._seen)
        rows = _flatten(events, seen)
        _exact_tokens(self.n, rows)
        return rows

    def audit(self, events):
        """Measure free generation with the current state on new, complete events."""
        rows = self._audit_rows(events)
        answers = self.generate([r["prompt"] for r in rows])
        return dict(answers=answers, **score_bindings(events, answers))

    def intervene(self, events):
        """Diagnostic only. Uses all paired inputs to edit residuals, never for ordinary generation."""
        from .binding_mlx import live_diagnose

        return live_diagnose(self.n, self._audit_rows(events), self.config.tap)

    def fit(self, teach, dev, *, rehearsal, folder, seconds=1800):
        """Train from the base, recording a dev-selected candidate. Use a new private directory."""
        from .homeostasis_mlx import Bank, metrics
        from .binding_mlx import step

        self._check()
        if type(seconds) not in (int, float) or not 0 < seconds <= 7200:
            raise ValueError("Invalid time budget")
        n = self.n
        cfg = self.config
        start = time.monotonic()
        folder = Path(folder)
        data = dict(teach=teach, dev=dev, rehearsal=rehearsal)
        train, valid, seen = _inputs(**data)
        if cfg.mode.startswith("order_"):
            from .disentangle import _check_groups

            _check_groups(dev)
        mark = digest(data)
        schedule = _schedule(cfg, teach, len(rehearsal) // 2)

        def check():
            if (
                time.monotonic() - start > seconds
                or (folder / "STOP").exists()
                or (folder.parent / "STOP").exists()
            ):
                raise TimeoutError("Training paused")
            if (
                n.mx.get_active_memory() > 26 * 1024**3
                or shutil.disk_usage(folder).free < 5 * 1024**3
            ):
                raise MemoryError("Insufficient local resources")

        with _writer(folder):
            if any(x.name != "writer.lock" for x in folder.iterdir()):
                raise FileExistsError("Use a fresh run folder")
            self.reset()
            self._seen = seen
            try:
                check()
                initial = n.work.copy()
                if self._cache is None or self._cache[0] != mark:
                    self._cache = None
                    _exact_tokens(n, train[: len(teach) * 8] + valid)
                    self._cache = mark, Bank(n, train), Bank(n, valid)
                _, bank, probe = self._cache
                indices = list(range(len(valid) // 2))
                params = n.zero
                before = n.fold.identifier()
                state = dict(step=0, moments={})
                losses = []
                history = []
                work = n.work.copy()
                for i, ids in enumerate(schedule, 1):
                    check()
                    params, value = step(n, bank.batch(ids), params, state, cfg)
                    losses.append(value)
                    if not i % (cfg.steps // 4):
                        history.append(
                            _development(metrics(n, probe, params, indices)["bits"])
                        )
                        if _best(history) == len(history) - 1:
                            best = params
                check()
                n.fold.assign(best)
                study = dict(
                    schedule=schedule,
                    history=history,
                    loss=losses,
                    work=dict(n.work - work),
                    setup=dict(work - initial),
                )
                spec = dict(
                    base=n.profile,
                    config=asdict(cfg),
                    data=mark,
                    study=digest(study),
                    picked=(_best(history) + 1) * (cfg.steps // 4),
                    candidate=n.fold.identifier(),
                    initial=before,
                    norm=n.fold.relative(),
                    parameters=n.fold.count,
                )
                file = folder / "candidate.safetensors"
                n.fold.export(file, audit_digest=digest(spec))
                _atomic(
                    folder / "run.json",
                    dict(
                        spec=spec,
                        study=study,
                        data=data,
                        binding=digest(spec),
                        file=_file(file),
                        seconds=time.monotonic() - start,
                        peak=n.mx.get_peak_memory(),
                    ),
                )
                return verify_binding(folder)
            finally:
                self.reset()

    def screen(self, folder, events, *, guards):
        """Run a live preservation check. Return evidence and always restore the frozen base."""
        self.reset()
        try:
            self.load_candidate(folder)
            seen = tuple(s.copy() for s in self._seen)
            rows = _flatten(events, seen)
            _exact_tokens(self.n, rows)
            _check_rows(guards, seen[1])
            prompts = [r["prompt"] for r in rows + guards]
            after = self.generate(prompts, tokens=12)
            self.reset()
            before = self.generate(prompts, tokens=12)
            return _screen(events, guards, before, after)
        finally:
            self.reset()


def _screen(events, guards, before, after):
    size = len(events) * 8
    a = score_bindings(events, before[:size])
    b = score_bindings(events, after[:size])
    if not guards or any(len(z) != size + len(guards) for z in (before, after)):
        raise ValueError("Incomplete screen")
    old = [row["answer"] == x for row, x in zip(guards, before[size:])]
    new = [row["answer"] == x for row, x in zip(guards, after[size:])]
    lost = [
        i
        for i, (x, y) in enumerate(zip(a["hits"] + old, b["hits"] + new))
        if x and not y
    ]
    passed = b["complete"] > a["complete"] and not lost and any(old)
    return dict(
        before=before,
        after=after,
        complete=[a["complete"], b["complete"]],
        guards=[sum(old), sum(new)],
        losses=lost,
        passed=passed,
        research_only=True,
    )


def binding_contrast(states):
    """Extract the assignment-by-question interaction from [...,4,width] residuals."""
    a = np.asarray(states)
    if (
        a.ndim < 2
        or a.shape[-2] != 4
        or not a.size
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected finite real states ordered 00, 01, 10, 11")
    return np.einsum("...rd,r->...d", a, np.array([0.25, -0.25, -0.25, 0.25]))
