"""Receiver-specific consolidation over verified, aligned transformation families."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import math, random, shutil, time
import numpy as np
from .nexus import _atomic, _file, _read, digest, validate
from .homeostasis import HomeostasisConfig

VIEWS = (
    "anchor",
    "wording",
    "roles",
    "irrelevant",
    "composition",
    "competing",
    "uncertain",
)
WIDTH = len(VIEWS)


@dataclass(frozen=True)
class ConsolidationConfig:
    """Research settings. The baseline controls change one or more factors explicitly."""

    seed: int = 73
    rank: int = 16
    depth: int = 3
    steps: int = 32
    rounds: int = 4
    lr: float = 0.00024
    strength: float = 0.12
    max_norm: float = 0.16
    objective: str = "family"
    focus: str = "weakest"
    gate: str = "invariant"

    def __post_init__(self):
        for k in ("lr", "strength", "max_norm"):
            if type(getattr(self, k)) not in (float, int) or not math.isfinite(
                getattr(self, k)
            ):
                raise ValueError("Invalid finite scalar")
        HomeostasisConfig(
            seed=self.seed,
            rank=self.rank,
            depth=self.depth,
            steps=self.steps,
            lr=self.lr,
            strength=self.strength,
            max_norm=self.max_norm,
        )
        if (
            type(self.rounds) != int
            or not 1 <= self.rounds <= 32
            or self.objective not in ("family", "shuffled", "ce")
            or self.focus not in ("weakest", "uniform")
            or self.gate not in ("invariant", "accuracy")
        ):
            raise ValueError("Invalid consolidation settings")


def _flatten(groups, *, seen_keys, seen_text):
    if not isinstance(groups, list) or not 1 <= len(groups) <= 128:
        raise ValueError("Use 1–128 relationship families")
    rows = []
    for g in groups:
        if (
            not isinstance(g, dict)
            or set(g) != {"key", "views"}
            or not isinstance(g["key"], str)
            or not g["key"].strip()
            or len(g["key"]) > 128
            or not isinstance(g["views"], dict)
            or set(g["views"]) != set(VIEWS)
        ):
            raise ValueError("Supply a key and seven complete views per family")
        key = " ".join(g["key"].split()).casefold()
        if key in seen_keys:
            raise ValueError("Overlapping family key")
        seen_keys.add(key)
        views = g["views"]
        for name in VIEWS:
            if not isinstance(views[name], list) or len(views[name]) != 2:
                raise ValueError("Each view needs two rows")
        _check_rows([r for name in VIEWS for r in views[name]], seen_text)
        anchor = [r["answer"] for r in views["anchor"]]
        for name in ("wording", "roles", "irrelevant"):
            if [r["answer"] for r in views[name]] != (
                anchor[::-1] if name == "roles" else anchor
            ):
                raise ValueError(
                    "Wording and irrelevant details must preserve labels. Roles must reverse them."
                )
        rows.extend(r for name in VIEWS for r in views[name])
    return rows


def _check_rows(rows, seen_text):
    keys = validate([dict(name="control", test=rows)], "test")
    if keys & seen_text or any("\r" in r["answer"] for r in rows):
        raise ValueError("Overlapping prompts or multiline answer")
    seen_text.update(keys)
    return rows


def _inputs(teach, dev, confirm, rehearsal, guards):
    keys = set()
    texts = set()
    sets = []
    for groups in (teach, dev, confirm):
        sets.append(_flatten(groups, seen_keys=keys, seen_text=texts))
    if min(len(teach), len(dev), len(confirm)) < 2:
        raise ValueError(
            "Use at least two families in every training and calibration split"
        )
    _check_rows(rehearsal, texts)
    _check_rows(guards, texts)
    if len(sets[2]) + len(guards) > 2048:
        raise ValueError("Live confirmation too large")
    return sets[0] + rehearsal, sets[1], sets[2] + guards, keys, texts


def _layout(bits, count):
    a = np.asarray(bits)
    if (
        type(count) != int
        or not 1 <= count <= 128
        or a.dtype.kind != "b"
        or a.ndim != 1
        or len(a) < 2 * count * WIDTH
    ):
        raise ValueError("Incomplete Boolean observations")
    n = 2 * count * WIDTH
    return a[:n].reshape(count, WIDTH, 2), a[n:]


def _stats(bits, count):
    rows, protected = _layout(bits, count)
    views = rows.all(axis=2)
    pairs = views.sum(axis=0)
    return dict(
        families=count,
        complete=int(views.all(axis=1).sum()),
        pairs=int(pairs.sum()),
        worst=int(pairs.min()),
        exact=int(rows.sum()),
        total=rows.size,
        guards=int(protected.sum()),
        guard_total=len(protected),
        by_view={
            k: dict(
                both=int(pairs[i]),
                correct=int(rows[:, i].sum()),
                left=int(rows[:, i, 0].sum()),
                right=int(rows[:, i, 1].sum()),
            )
            for i, k in enumerate(VIEWS)
        },
    )


def score_families(families, answers):
    """Grade one first line per row in family, VIEWS, pair order. None means failure."""
    rows = _flatten(families, seen_keys=set(), seen_text=set())
    if (
        not isinstance(answers, list)
        or len(answers) != len(rows)
        or any(s is not None and not isinstance(s, str) for s in answers)
    ):
        raise ValueError("Provide a list containing one string or None per prompt")
    return _stats([r["answer"] == x for r, x in zip(rows, answers)], len(families))


def _compare(old, new, count, gate):
    a, g = _layout(old, count)
    b, h = _layout(new, count)
    if g.shape != h.shape or gate not in ("invariant", "accuracy"):
        raise ValueError("Mismatched comparison")
    before = _stats(old, count)
    after = _stats(new, count)
    protected = int((g & ~h).sum())
    broken = int((a.all((1, 2)) & ~b.all((1, 2))).sum())
    lost = int((a & ~b).sum())
    gain = int((b & ~a).sum())
    delta = gain - lost
    reasons = []
    if protected:
        reasons.append("lost_guard")
    if gate == "invariant":
        if broken:
            reasons.append("broken_family")
        if after["worst"] < before["worst"]:
            reasons.append("weaker_floor")
        if delta < 0:
            reasons.append("lower_accuracy")
        # A gain in a previously weak view cannot pay for a lost guard or a broken family.
        delta += sum(
            w * (after[k] - before[k])
            for k, w in (("pairs", 2), ("complete", 4), ("worst", 2))
        )
    if delta <= 0:
        reasons.append("no_gain")
    return dict(
        score=delta,
        lost=lost,
        fixed=gain,
        broken=broken,
        guard_lost=protected,
        reasons=reasons,
    )


def _diagnose(measure, count):
    bits = measure["bits"]
    a, extra = _layout(bits, count)
    margins = np.asarray(measure["margin"], float)
    gaps = np.asarray(measure["gaps"], float)
    if (
        len(extra)
        or margins.shape != (count * WIDTH, 2)
        or gaps.shape != (len(bits),)
        or not np.isfinite(margins).all()
        or not np.isfinite(gaps).all()
    ):
        raise ValueError("Invalid decision margins")
    m = margins.reshape(a.shape)
    s = m.mean(2)
    bias = np.abs(m[:, :, 0] - m[:, :, 1]) * 0.5
    weak = np.minimum(s - bias, gaps.reshape(a.shape).min(2))
    scores = _stats(bits, count)
    for i, k in enumerate(VIEWS):
        scores["by_view"][k].update(
            direction=int((s[:, i] > 0).sum()),
            accessible=int((s[:, i] > bias[:, i]).sum()),
            floor=float(np.clip(weak[:, i], -8, 8).mean()),
        )

    # Do not train a mistake across the wrong split. Only the transformation name crosses.
    def rank(k):
        v = scores["by_view"][k]
        return (v["both"], min(v["left"], v["right"]), v["correct"], v["floor"])

    scores["weakest"] = min(VIEWS, key=rank)
    return scores


def _schedule(cfg, round_index, size, guards, weakest):
    rng = random.Random(cfg.seed + round_index * 7919)
    out = []
    for step in range(cfg.steps):
        a, b = rng.sample(range(size), 2)
        ids = [x * WIDTH + i for x in (a, b) for i in range(WIDTH)]
        # Consume identical draws in every arm, including the uniform ablation.
        for _ in range(2):
            x = rng.randrange(size)
            v = rng.randrange(WIDTH)
            ids.append(
                x * WIDTH + (VIEWS.index(weakest) if cfg.focus == "weakest" else v)
            )
        ids.extend(size * WIDTH + rng.randrange(guards) for _ in range(2))
        out.append(ids)
    return out


def _shortlist(before, candidates, cfg, count):
    options = []
    for key in ("half", "full"):
        item = candidates[key]
        v = _compare(before["bits"], item["dev"]["bits"], count, cfg.gate)
        if not math.isfinite(item["norm"]) or item["norm"] < 0:
            raise ValueError("Invalid norm")
        if item["norm"] <= cfg.max_norm and not v["reasons"]:
            options.append((key, v["score"]))
    return max(options, key=lambda x: x[1])[0] if options else "keep"


def _live(n, rows):
    return n.greedy([r["prompt"] for r in rows], tokens=12)


def _hits(expected, outputs):
    if not isinstance(outputs, list) or any(
        v is not None and not isinstance(v, str) for v in outputs
    ):
        raise ValueError("Malformed live responses")
    return [x == s for x, s in zip(expected, outputs, strict=True)]


def _decision(cfg, expected, before, after, count, shortlist):
    v = _compare(_hits(expected, before), _hits(expected, after), count, cfg.gate)
    return dict(
        **v, choice="keep" if shortlist == "keep" or v["reasons"] else shortlist
    )


def _info(root):
    meta = root / "run.json"
    if root.is_symlink() or meta.is_symlink():
        raise ValueError("Invalid run record")
    run = _read(meta)
    if (
        run["schema"] != "origami.consolidation/1"
        or run["binding"] != digest(run["spec"])
        or run["research_only"] is not True
    ):
        raise ValueError("Invalid binding")
    return run


def _fold_check(path, run, stamp):
    """Bind safetensors bytes to the Evolve identifier, even on a NumPy-only install."""
    import hashlib, json

    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 2 <= size <= 1024**2:
            raise ValueError("Invalid header")
        header = json.loads(f.read(size))
        payload = f.read()
    meta = header.pop("__metadata__")
    if (
        meta.pop("identifier") != stamp
        or meta.pop("audit_digest") != run["binding"]
        or meta["base"] != run["spec"]["base"]
        or not header
    ):
        raise ValueError("Unbound working fold")
    code = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    spans = []
    for k, v in sorted(header.items()):
        lo, hi = v["data_offsets"]
        if (
            v["dtype"] != "F32"
            or not 0 <= lo < hi <= len(payload)
            or 4 * math.prod(v["shape"]) != hi - lo
        ):
            raise ValueError("Invalid fold entry")
        spans.append((lo, hi))
        code.update(k.encode())
        code.update(memoryview(payload)[lo:hi])
    offset = 0
    for lo, hi in sorted(spans):
        if lo != offset:
            raise ValueError("Noncontiguous fold")
        offset = hi
    if (
        offset != len(payload)
        or code.hexdigest() != stamp
        or not np.isfinite(np.frombuffer(payload, dtype="<f4")).all()
    ):
        raise ValueError("Changed working fold")


def verify_consolidation(folder):
    """Independently replay the recorded batch schedule, both gates and checkpoint chain on CPU."""
    root = Path(folder)
    run = _info(root)
    spec = run["spec"]
    cfg = ConsolidationConfig(**spec["config"])
    if len(run["events"]) > cfg.rounds:
        raise ValueError("Too many rounds")
    answers = spec["expected"]
    before = spec["initial"]
    if len(answers) != 2 * WIDTH * spec["confirm"] + spec["guards"]:
        raise ValueError("Wrong support")
    _hits(answers, before)
    steps = 0
    history = []
    prev = None
    last = spec["zero"]
    for i, mark in enumerate(run["events"]):
        path = root / f"round-{i+1:03d}"
        event = _read(path / "decision.json")
        file = path / "selected.safetensors"
        if (
            path.is_symlink()
            or file.is_symlink()
            or event["index"] != i
            or file.stat().st_size > 150_000_000
            or digest(event) != mark
            or event["binding"] != run["binding"]
            or _file(file) != event["weights"]
        ):
            raise ValueError("Changed checkpoint or decision")
        _fold_check(file, run, event["tensor_digest"])
        if set(event["options"]) != {"half", "full"}:
            raise ValueError("Incomplete proposals")
        if prev is not None and event["before"] != prev:
            raise ValueError("Changed previous state")
        weak = _diagnose(event["before"], spec["dev"])["weakest"]
        if weak != event["weakest"] or event["batches"] != _schedule(
            cfg, i, spec["teach"], spec["rehearsal"] // 2, weak
        ):
            raise ValueError("Changed training focus")
        if (
            len(event["losses"]) != cfg.steps
            or event["work"]["updates"] != cfg.steps
            or not np.isfinite(event["losses"]).all()
        ):
            raise ValueError("Wrong training cost")
        steps += cfg.steps
        for proposal in event["options"].values():
            _diagnose(proposal["dev"], spec["dev"])
        k = _shortlist(event["before"], event["options"], cfg, spec["dev"])
        if k != event["shortlist"] or (k == "keep" and before != event["live"]):
            raise ValueError("Invalid proposal")
        decision = _decision(cfg, answers, before, event["live"], spec["confirm"], k)
        if decision != event["decision"]:
            raise ValueError("Invalid acceptance")
        history.append(dict(focus=weak, **decision))
        prev = event["before"]
        if decision["choice"] != "keep":
            before = event["live"]
            prev = event["options"][k]["dev"]
        elif last is not None and last != event["tensor_digest"]:
            raise ValueError("Changed retained fold")
        last = event["tensor_digest"]
    return dict(
        complete=len(history) == cfg.rounds,
        rounds=len(history),
        updates=steps,
        history=history,
        confirmation=_stats(_hits(answers, before), spec["confirm"]),
        base=spec["base"],
        research_only=True,
    )


class InvariantLearner:
    """Train one shared Evolve adapter. All saved states remain provisional."""

    def __init__(self, model, *, config=None):
        from .homeostasis_mlx import Receiver

        c = config if config is not None else ConsolidationConfig()
        if not isinstance(c, ConsolidationConfig):
            raise TypeError("Expected ConsolidationConfig")
        self._shape = c.depth, c.rank, c.seed
        self.config = c
        self.n = Receiver(model, *self._shape)
        self._banks = None
        self._bound = None
        self._seen = None

    def _check(self):
        if self.n is None:
            raise RuntimeError("Learner is closed")
        if self._shape != (self.config.depth, self.config.rank, self.config.seed):
            raise ValueError("Reopen for a different model shape or seed")

    def close(self):
        self._banks = self._bound = self._seen = self.n = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

    def generate(self, prompts, *, tokens=12):
        """Use the current working state on raw prompts."""
        self._check()
        return self.n.greedy(prompts, tokens)

    def load(self, folder, *, round_number=None):
        """Reload an earlier verified working state. Zero restores the starting weights."""
        self._check()
        root = Path(folder)
        report = verify_consolidation(root)
        rec = _info(root)
        if rec["spec"]["base"] != self.n.profile or rec["spec"]["config"] != asdict(
            self.config
        ):
            raise ValueError("Model or configuration mismatch")
        j = report["rounds"] if round_number is None else round_number
        if type(j) != int or not 0 <= j <= report["rounds"]:
            raise ValueError("Invalid round")
        if j:
            slot = root / f"round-{j:03d}"
            self.n.fold.load(slot / "selected.safetensors", audit_digest=rec["binding"])
        else:
            self.n.fold.assign(self.n.zero)
        self._bound = rec["binding"]
        self._seen = rec["spec"]["exclusions"]
        return self

    @classmethod
    def open_run(cls, model, folder, *, round_number=None):
        cfg = ConsolidationConfig(**_info(Path(folder))["spec"]["config"])
        return cls(model, config=cfg).load(folder, round_number=round_number)

    def audit(self, families, *, guards=None):
        """Generate on separate inputs. Never use the result to select working weights."""
        self._check()
        keys = set()
        texts = set()
        rows = _flatten(families, seen_keys=keys, seen_text=texts)
        if guards is not None:
            rows += _check_rows(guards, texts)
        if self._seen is not None and set(self._seen).intersection(
            _exclusions(keys, texts)
        ):
            raise ValueError("Audit overlaps a training or selection panel")
        outputs = _live(self.n, rows)
        bits = _hits([r["answer"] for r in rows], outputs)
        return dict(
            report=_stats(bits, len(families)),
            answers=outputs,
            bits=bits,
            model=self.n.profile,
            weights=self.n.fold.identifier(),
            binding=self._bound,
        )

    def fit(self, teach, dev, confirm, *, rehearsal, guards, folder, seconds=3600):
        """Practice weak views and gate updates on separate confirmation generations."""
        from .job import _writer
        from .homeostasis_mlx import Bank, metrics
        from .consolidation_mlx import update

        self._check()
        if type(seconds) not in (int, float) or not 0 < seconds <= 86400:
            raise ValueError("Invalid deadline")
        clock = time.monotonic()
        root = Path(folder)
        cfg = self.config
        n = self.n

        def check():
            if (root / "STOP").exists() or time.monotonic() - clock >= seconds:
                raise TimeoutError("Resume at the previous completed round")
            if shutil.disk_usage(root).free < 5 * 1024**3:
                raise OSError("Less than 5 GiB free")
            if n.mx.get_active_memory() > 26 * 1024**3:
                raise MemoryError("Active MLX memory exceeded 26 GiB")

        with _writer(root):
            check()
            train, cal, live, keys, texts = _inputs(
                teach, dev, confirm, rehearsal, guards
            )
            panel = digest([teach, dev, confirm, rehearsal, guards])
            summary = dict(
                base=n.profile,
                config=asdict(cfg),
                panel=panel,
                teach=len(teach),
                dev=len(dev),
                confirm=len(confirm),
                rehearsal=len(rehearsal),
                guards=len(guards),
                expected=[r["answer"] for r in live],
                exclusions=_exclusions(keys, texts),
            )
            meta = root / "run.json"
            if meta.is_symlink():
                raise ValueError("Unsafe run file")
            if meta.exists():
                run = _info(root)
                if any(run["spec"][k] != v for k, v in summary.items()):
                    raise ValueError("Changed panels or settings")
                self.load(root)
            else:
                if any(root.glob("round-*")):
                    raise ValueError("Run metadata missing")
                n.fold.assign(n.zero)
                spec = dict(**summary, initial=_live(n, live), zero=n.fold.identifier())
                run = dict(
                    schema="origami.consolidation/1",
                    spec=spec,
                    binding=digest(spec),
                    events=[],
                    research_only=True,
                )
                _atomic(meta, run)
            self._bound = run["binding"]
            self._seen = summary["exclusions"]
            if len(run["events"]) == cfg.rounds:
                return verify_consolidation(root)
            if self._banks is None or self._banks[0] != panel:
                self._banks = None
                self._banks = panel, Bank(n, train), Bank(n, cal)
            _, bank, development = self._banks
            obs = list(range(len(cal) // 2))
            params = n.fold.params
            prev = metrics(n, development, params, obs)
            agreed = run["spec"]["initial"]
            for j in range(len(run["events"])):
                ev = _read(root / f"round-{j+1:03d}" / "decision.json")
                if ev["decision"]["choice"] != "keep":
                    agreed = ev["live"]
            for i in range(len(run["events"]), cfg.rounds):
                check()
                started = time.monotonic()
                counter = n.work.copy()
                weak = _diagnose(prev, len(dev))["weakest"]
                batches = _schedule(cfg, i, len(teach), len(rehearsal) // 2, weak)
                state = {"step": 0, "moments": {}}
                work = params
                options = {}
                candidates = {}
                losses = []
                try:
                    for step, ids in enumerate(batches, 1):
                        if (step - 1) % 4 == 0:
                            check()
                        lr = (
                            cfg.lr
                            / math.sqrt(i + 1)
                            * (0.6 + 0.4 * math.cos(math.pi * (step - 1) / cfg.steps))
                        )
                        work, value = update(n, bank.batch(ids), work, state, lr, cfg)
                        losses.append(value)
                        if step in (cfg.steps // 2, cfg.steps):
                            k = "half" if step == cfg.steps // 2 else "full"
                            measure = metrics(n, development, work, obs)
                            options[k] = dict(dev=measure, norm=n.fold.relative())
                            candidates[k] = work
                    check()
                    short = _shortlist(prev, options, cfg, len(dev))
                    trial = agreed
                    if short != "keep":
                        n.fold.assign(candidates[short])
                        trial = _live(n, live)
                    decision = _decision(
                        cfg, summary["expected"], agreed, trial, len(confirm), short
                    )
                    chosen = decision["choice"]
                    result = params if chosen == "keep" else candidates[chosen]
                    check()
                    slot = root / f"round-{i+1:03d}"
                    if slot.is_symlink():
                        raise ValueError("Unsafe checkpoint")
                    if slot.exists():
                        slot.rename(root / f"interrupted-{i+1:03d}-{time.time_ns()}")
                    slot.mkdir(mode=0o700)
                    f = slot / "selected.safetensors"
                    n.fold.assign(result)
                    stamp = n.fold.identifier()
                    n.fold.export(f, audit_digest=run["binding"])
                    n.fold.load(f, audit_digest=run["binding"])
                    if n.fold.identifier() != stamp:
                        raise ArithmeticError("Fold round trip failed")
                    ev = dict(
                        index=i,
                        binding=run["binding"],
                        weights=_file(f),
                        tensor_digest=stamp,
                        before=prev,
                        weakest=weak,
                        batches=batches,
                        losses=losses,
                        options=options,
                        shortlist=short,
                        live=trial,
                        decision=decision,
                        work=dict(n.work - counter),
                        seconds=time.monotonic() - started,
                    )
                    _atomic(slot / "decision.json", ev)
                    run["events"].append(digest(ev))
                    _atomic(meta, run)
                    if chosen != "keep":
                        agreed = trial
                        prev = options[chosen]["dev"]
                        params = result
                finally:
                    n.fold.assign(params)
            return verify_consolidation(root)


def _exclusions(keys, texts):
    return sorted(
        [digest(["key", x]) for x in keys] + [digest(["text", x]) for x in texts]
    )
