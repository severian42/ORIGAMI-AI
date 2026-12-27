"""Evolve's experimental, task-independent multi-layer retention controller."""

from __future__ import annotations
import math, random, time, shutil
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass, asdict
import numpy as np
from .nexus import _atomic, _file, validate, digest
from .rehearsal import Rehearsal

MODES = ("paired", "point", "shuffled", "replay")


@dataclass(frozen=True)
class HomeostasisConfig:
    depth: int = 3
    rank: int = 16
    seed: int = 73
    steps: int = 64
    lr: float = 0.00038
    mode: str = "paired"
    strength: float = 0.12
    max_norm: float = 0.16

    def __post_init__(self):
        for k, low, high in (
            ("depth", 1, 6),
            ("rank", 1, 64),
            ("steps", 4, 512),
            ("seed", 0, 2**32 - 1),
        ):
            if type(getattr(self, k)) != int or not low <= getattr(self, k) <= high:
                raise ValueError(f"Invalid {k}")
        if (
            self.mode not in MODES
            or self.steps % 4
            or not 0 < self.lr <= 0.005
            or not 0 <= self.strength <= 1
            or not 0 < self.max_norm <= 0.25
        ):
            raise ValueError("Invalid controller settings")


def schedule(bank, tasks, target, guard, steps, seed):
    """Use Evolve's explicit pair sampler. Same coverage and random streams in all arms."""
    rng = random.Random(seed)
    now = tasks[target]
    memory = [i for k, ids in tasks.items() if k != target for i in ids]

    def token_row(i):
        return (bank.x[i], bank.y[i], bank.rows[i]["answer"], i // 2)

    archive = {
        k: (token_row(i), None)
        for k, i in enumerate(2 * p + s for p in memory for s in (0, 1))
    }
    lessons = [(token_row(2 * i), token_row(2 * i + 1)) for i in now]
    rehearsal = Rehearsal(
        SimpleNamespace(batch=10, rehearsal="paired"),
        archive,
        lessons,
        [str(i // 2) for i in archive],
        rng,
    )
    batches = []
    while len(batches) < steps:
        shuffled = list(guard)
        rng.shuffle(shuffled)
        for g in shuffled:
            selected, _ = rehearsal.draw()
            rows = [s[3] for s in selected]
            if rows[::2] != rows[1::2]:
                raise ValueError("Unpaired sampling")
            batches.append(rows[::2] + [g])
            if len(batches) == steps:
                break
    return batches


def diagnose(data):
    m = np.asarray(data["margin"], float)
    bits = np.asarray(data["bits"], bool)
    gaps = np.asarray(data["gaps"], float)
    if (
        len(bits) % 2
        or not len(bits)
        or m.shape != (len(bits) // 2, 2)
        or gaps.shape != bits.shape
        or not np.isfinite(m).all()
        or not np.isfinite(gaps).all()
    ):
        raise ValueError("Invalid paired observations")
    s = m.mean(1)
    b = np.abs(m[:, 0] - m[:, 1]) * 0.5
    return dict(
        n=len(bits),
        exact=int(bits.sum()),
        pairs=int(bits.reshape(-1, 2).all(1).sum()),
        signal=float(s.mean()),
        bias=float(b.mean()),
        available=int((s > b).sum()),
        direction=int((s > 0).sum()),
        masked=int(((s > 0) & (s <= b)).sum()),
        safety=float(np.clip(s - b, -6, 6).mean()),
        floor=float(np.clip(gaps, -6, 6).mean()),
    )


def block_restore(old, new, layer, indices):
    """Counterfactual keep-all-but-one parameter proposal. Revert both A and B."""
    return {k: old[k] if indices[k] == layer else v for k, v in new.items()}


def criterion(before, after, slices, target, protected):
    """Development only. Evaluate the same whole-answer decision on every branch."""
    prev = np.asarray(before["bits"], bool)
    hits = np.asarray(after["bits"], bool)
    old = np.asarray(before["margin"]).min(1)
    new = np.asarray(after["margin"]).min(1)
    risk = {}
    gain = 0.0
    for name, (i, j) in slices.items():
        ix = slice(2 * i, 2 * j)
        a, b = prev[ix], hits[ix]
        lost = int((a & ~b).sum())
        fixed = int((~a & b).sum())
        cp = int(b.reshape(-1, 2).all(1).sum()) - int(a.reshape(-1, 2).all(1).sum())
        floor = float(
            (
                np.clip(after["gaps"][ix], -4, 4) - np.clip(before["gaps"][ix], -4, 4)
            ).mean()
        )
        risk[name] = dict(
            lost=lost,
            fixed=fixed,
            pair_change=cp,
            floor_change=floor,
            forecast=float(np.mean((old[i:j] > 0) & (new[i:j] <= 0))),
            risk=float(np.mean(np.clip(old[i:j], -4, 4) - np.clip(new[i:j], -4, 4))),
        )
        if name in protected:
            gain += (fixed - 6 * lost + 0.5 * cp + 0.1 * floor) / (j - i)
        else:
            gain += (
                (1.5 if name == target else 1.0)
                * (fixed - 1.5 * lost + cp + 0.2 * floor)
                / (j - i)
            )
    return gain, risk


def index(data, names):
    rows = []
    ids = {}
    for k in names:
        start = len(rows) // 2
        rows.extend(data[k])
        ids[k] = list(range(start, len(rows) // 2))
    return rows, ids


def slice_map(ids, names):
    out = {}
    selected = []
    for k in names:
        start = len(selected)
        selected.extend(ids[k])
        out[k] = (start, len(selected))
    return out, selected


def shrink(run, part):
    return {
        k: v[part[0] : part[1]] if k == "margin" else v[2 * part[0] : 2 * part[1]]
        for k, v in run.items()
    }


class HomeostaticLearner:
    """Persistent MLX Evolve learner for dense SmolLM3 and Qwen3. All training decisions are provisional."""

    def __init__(self, model, *, config=None):
        from .homeostasis_mlx import Receiver

        self.config = config or HomeostasisConfig()
        if not isinstance(self.config, HomeostasisConfig):
            raise TypeError("Expected HomeostasisConfig")
        self._shape = (self.config.depth, self.config.rank, self.config.seed)
        c = self.config
        self.n = Receiver(model, c.depth, c.rank, c.seed)
        self.profile = self.n.profile
        self.banks = None

    def _active(self):
        if self.n is None:
            raise RuntimeError("Learner is closed")
        if self._shape != (self.config.depth, self.config.rank, self.config.seed):
            raise ValueError("Reopen after changing rank, depth or seed")

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.n = None
        self.banks = None

    def generate(self, prompts, *, tokens=12):
        """Plain first-line completions. No prompt routing or examples inserted."""
        self._active()
        return self.n.greedy(prompts, tokens)

    def load(self, folder, *, visit=None):
        """Read a bound local research checkpoint. This does not imply acceptance."""
        root = Path(folder)
        self._active()
        from .homeostasis_audit import _bound, _event

        record = _bound(root)
        if record["base"] != self.profile or record["config"] != asdict(self.config):
            raise ValueError("Wrong model or settings")
        count = record["completed"]
        visit = count if visit is None else visit
        if type(visit) != int or not 0 <= visit <= count:
            raise ValueError("Unknown visit")
        if visit:
            _, f = _event(root, record, visit)
            self.n.fold.load(f)
        else:
            self.n.fold.assign(self.n.zero)
        return self

    def _prepare(self, teach, dev):
        from .homeostasis_mlx import Bank

        if (
            not isinstance(teach, dict)
            or not isinstance(dev, dict)
            or set(teach) != set(dev)
        ):
            raise ValueError("Match teaching and calibration tasks")
        names = list(teach)
        validate([dict(name=k, teach=teach[k], dev=dev[k]) for k in names])
        key = digest([names, teach, dev])
        if self.banks is None or self.banks[0] != key:
            train, ids = index(teach, names)
            selection, dev_ids = index(dev, names)
            self.banks = (
                key,
                Bank(self.n, train),
                ids,
                Bank(self.n, selection),
                dev_ids,
            )
        return key

    def fit(
        self, teach, dev, *, order, protect, folder, seconds=3600, unconditional=False
    ):
        """Train a resumable local trajectory. Protected categories have independent teaching and development pairs."""
        from .job import _writer
        from .homeostasis_mlx import metrics, update

        self._active()
        if (
            not isinstance(protect, (list, tuple))
            or not isinstance(teach, dict)
            or not isinstance(order, (list, tuple))
            or not 1 <= len(order) <= 256
            or not protect
            or set(order) & set(protect)
            or set(order) | set(protect) != set(teach)
        ):
            raise ValueError("Name all curriculum and protection skills")
        if len(set(protect)) != len(protect) or not 0 < seconds <= 86400:
            raise ValueError("Invalid budget or duplicate protections")
        root = Path(folder)
        clock = time.monotonic()
        c = self.config
        n = self.n
        with _writer(root):

            def check():
                if (root / "STOP").exists() or time.monotonic() - clock >= seconds:
                    raise TimeoutError(
                        "Stopped. Resume the same run at a visit boundary."
                    )
                if shutil.disk_usage(root).free < 5 * 1024**3:
                    raise OSError("Less than 5 GiB free")
                if n.mx.get_active_memory() > 26 * 1024**3:
                    raise MemoryError("NEXUS active memory exceeded 26 GiB")

            check()
            panel = self._prepare(teach, dev)
            _, bank, ids, selection, dev_ids = self.banks
            spec = dict(
                schema="origami.homeostasis/1",
                config=asdict(c),
                base=self.profile,
                panel=panel,
                order=list(order),
                protect=list(protect),
            )
            if type(unconditional) != bool:
                raise ValueError("Expected Boolean unconditional")
            if unconditional:
                spec["unconditional"] = True
            key = digest(spec)
            meta = root / "run.json"
            run = dict(**spec, completed=0, binding=key, research_only=True)
            if meta.is_symlink():
                raise ValueError("Symlinked run metadata")
            if meta.exists():
                from .homeostasis_audit import _bound, verify_homeostasis

                run = _bound(root)
                verify_homeostasis(root)
                if run["binding"] != key or any(run[k] != v for k, v in spec.items()):
                    raise ValueError("Refusing changed curriculum")
                self.load(root)
            else:
                n.fold.assign(n.zero)
                _atomic(meta, run)
            p = n.fold.params
            for j in range(run["completed"], len(order)):
                check()
                target = order[j]
                seen = list(dict.fromkeys(order[: j + 1]))
                visiting = seen + list(protect)
                layout, obs = slice_map(dev_ids, visiting)
                start = time.monotonic()
                counter = n.work.copy()
                prev = metrics(n, selection, p, obs)
                batches = schedule(
                    bank,
                    {k: ids[k] for k in seen},
                    target,
                    [i for k in protect for i in ids[k]],
                    c.steps,
                    c.seed + j * 7919,
                )
                # Working candidates and their optimizer state never touch a committed fold.
                working = p
                state = {"step": 0, "moments": {}}
                alternatives = {}
                losses = []
                factor = (1 + sum(t == target for t in order[:j])) ** (-0.5)
                try:
                    for i, b in enumerate(batches, 1):
                        if i % 8 == 1:
                            check()
                        lr = (
                            c.lr
                            * factor
                            * (
                                0.2
                                + 0.8
                                * (1 + math.cos(math.pi * (i - 1) / c.steps))
                                * 0.5
                            )
                        )
                        working, loss = update(
                            n, bank.batch(b), working, state, lr, c.mode, c.strength
                        )
                        losses.append(loss)
                        if i in (c.steps // 4, c.steps // 2, c.steps):
                            alternatives[f"step{i}"] = working
                    for layer in range(c.depth):
                        alternatives[f"hold{n.cut+layer}"] = block_restore(
                            p, working, layer, n.last
                        )
                    proposals = {}
                    chosen = p
                    winner = "keep"
                    best = 0.0
                    achieved = prev
                    for name, q in alternatives.items():
                        check()
                        after = metrics(n, selection, q, obs)
                        value, risk = criterion(prev, after, layout, target, protect)
                        norm = n.fold.relative()
                        proposals[name] = dict(
                            score=value, risk=risk, norm=norm, dev=after
                        )
                        if value > best and norm <= c.max_norm:
                            chosen = q
                            winner = name
                            best = value
                            achieved = after
                    if unconditional:
                        winner = f"step{c.steps}"
                        chosen = working
                        achieved = proposals[winner]["dev"]
                    slot = root / f"v{j+1:03d}"
                    # Keep partial artifacts as evidence if a job was interrupted.
                    if slot.exists():
                        slot.rename(root / f"interrupted-{j+1:03d}-{time.time_ns()}")
                    slot.mkdir(mode=0o700)
                    n.fold.assign(chosen)
                    f = slot / "selected.safetensors"
                    n.fold.export(f)
                    n.fold.load(f)
                    if not all(
                        n.mx.array_equal(t, n.fold.params[k]).item()
                        for k, t in chosen.items()
                    ):
                        raise ArithmeticError("Failed exact fold round trip")
                    event = dict(
                        binding=key,
                        visit=j + 1,
                        sha256=_file(f),
                        choice=winner,
                        lesson=target,
                        losses=losses,
                        batches=batches,
                        dev_ranges=layout,
                        before=prev,
                        candidates=proposals,
                        selected={
                            k: diagnose(shrink(achieved, r)) for k, r in layout.items()
                        },
                        work=dict(n.work - counter),
                        seconds=time.monotonic() - start,
                    )
                    _atomic(slot / "decision.json", event)
                    run["completed"] = j + 1
                    _atomic(meta, run)
                    p = n.fold.params
                finally:
                    n.fold.assign(p)
        return run

    @classmethod
    def open_run(cls, model, folder, *, visit=None):
        """Open a provisional learner from the local base and its recorded configuration."""
        from .homeostasis_audit import _bound

        info = _bound(folder)
        return cls(model, config=HomeostasisConfig(**info["config"])).load(
            folder, visit=visit
        )

    def inspect(self, pairs):
        """Measure opposed first-token margins and whole-answer correctness on new pairs."""
        from .homeostasis_mlx import Bank, metrics

        self._active()
        validate([dict(name="inspection", test=pairs)], "test")
        bank = Bank(self.n, pairs)
        result, _ = metrics(
            self.n, bank, self.n.fold.params, list(range(len(pairs) // 2)), True
        )
        return dict(
            summary=diagnose(result),
            observations=result,
            depths=list(range(self.n.cut, self.n.cut + self.config.depth + 1)),
        )

    def audit(self, teach, dev, heldout, *, folder):
        """One write-once live audit of every selected visit on unseen paired prompts."""
        from .job import _writer
        from .artifacts import write_once
        from .homeostasis_audit import _bound, verify_homeostasis, retention
        from .nexus import flags
        import json

        root = Path(folder)
        with _writer(root):
            info = _bound(root)
            evidence = verify_homeostasis(root)
            if not evidence["complete"]:
                raise ValueError("Finish every planned visit before auditing")
            if digest([list(teach), teach, dev]) != info["panel"] or set(
                heldout
            ) != set(teach):
                raise ValueError(
                    "Use the original curriculum and a fresh test panel for each skill"
                )
            old = validate([dict(name=k, teach=teach[k], dev=dev[k]) for k in teach])
            test = validate([dict(name=k, test=heldout[k]) for k in teach], "test")
            if old & test or len(test) > 2048:
                raise ValueError("Use at most 2048 disjoint held-out questions")
            path = root / "live-audit.json"
            if path.exists():
                raise FileExistsError("This run already has an audit")
            rows, ids = index(heldout, list(teach))
            previous = self.n.fold.params
            trace = []
            try:
                for j in range(info["completed"] + 1):
                    self.load(root, visit=j)
                    out = self.generate([r["prompt"] for r in rows])
                    result = {}
                    for k, indices in ids.items():
                        part = slice(2 * indices[0], 2 * (indices[-1] + 1))
                        bits = [
                            a == b["answer"]
                            for a, b in zip(out[part], rows[part], strict=True)
                        ]
                        result[k] = dict(**flags(bits), outputs=out[part])
                    trace.append(result)
            finally:
                self.n.fold.assign(previous)
            summary = retention(trace, info["order"], info["protect"])
            obj = dict(
                summary=summary,
                trace=trace,
                ledger=evidence["ledger"],
                panel=digest(heldout),
            )
            write_once(
                path,
                json.dumps(dict(**obj, checksum=digest(obj)), allow_nan=False).encode(),
            )
            return summary

    def export_research_copy(self, folder, destination):
        """Write the final provisional fold into a new BF16 model. Re-evaluate after rounding."""
        from .job import _writer
        from .homeostasis_audit import verify_homeostasis
        from .homeostasis_export import merge_research

        root = Path(folder)
        with _writer(root):
            record = verify_homeostasis(root)
            if not record["complete"]:
                raise ValueError("Finish the curriculum before merging")
            original = self.n.fold.params
            try:
                self.load(root)
                return merge_research(self.n, destination, record)
            finally:
                self.n.fold.assign(original)
