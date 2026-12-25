"""Fixed-budget strategy discovery on paired observations, independent of the training backend."""

from __future__ import annotations
from dataclasses import dataclass, field
from types import MappingProxyType
import hashlib
import json
import numpy as np

RULES = ("persistent", "accuracy", "joint", "shifted")


def _name(x):
    return type(x) is str and 0 < len(x) <= 256 and x == x.strip()


def _seal(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True, eq=False)
class DiscoveryFrame:
    """One measurement. Pair IDs, targets and the order of named protected cases must stay fixed."""

    checkpoint: str
    keys: tuple
    targets: np.ndarray
    scores: np.ndarray
    protected: dict = field(default_factory=dict)
    parent: str | None = None
    block: int = 0
    work: int = 0

    def __post_init__(self):
        if (
            not _name(self.checkpoint)
            or type(self.block) != int
            or not 0 <= self.block <= 256
            or type(self.work) != int
            or not 0 <= self.work <= 10**12
            or (self.block == 0) != (self.work == 0)
            or (self.block == 0 and self.parent is not None)
            or (self.block and not _name(self.parent))
        ):
            raise ValueError(
                "Require an initial checkpoint or a positive, linked block"
            )
        if (
            not isinstance(self.keys, (tuple, list))
            or not 2 <= len(self.keys) <= 4096
            or not all(map(_name, self.keys))
            or len(set(self.keys)) != len(self.keys)
        ):
            raise ValueError("Use distinct paired development keys")
        if (
            not isinstance(self.protected, (dict, MappingProxyType))
            or len(self.protected) > 4096
            or any(not _name(k) or type(v) != bool for k, v in self.protected.items())
        ):
            raise ValueError("Require named protected Boolean outcomes")
        if set(self.keys).intersection(self.protected):
            raise ValueError("Separate development and protection")
        z = np.asarray(self.scores)
        y = np.asarray(self.targets)
        if (
            z.ndim != 3
            or z.shape[:2] != (len(self.keys), 2)
            or not 2 <= z.shape[2] <= 128
            or z.dtype.kind not in "iuf"
            or not np.isfinite(z).all()
            or z.max() > 1e12
            or z.min() < -1e12
            or y.shape != z.shape[:2]
            or y.dtype.kind not in "iu"
            or y.min() < 0
            or y.max() >= z.shape[-1]
        ):
            raise ValueError(
                "Need finite scores [pair,2,class] and aligned integer targets [pair,2]"
            )
        object.__setattr__(self, "keys", tuple(self.keys))
        object.__setattr__(self, "protected", MappingProxyType(dict(self.protected)))
        for k, a in (("scores", z.astype(np.float64)), ("targets", y.astype(np.int64))):
            a = np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)
            object.__setattr__(self, k, a)

    def record(self):
        """Return the paired evidence for an offline decision replay. Keep private."""
        return dict(
            checkpoint=self.checkpoint,
            keys=list(self.keys),
            targets=self.targets.tolist(),
            scores=self.scores.tolist(),
            protected=dict(self.protected),
            parent=self.parent,
            block=self.block,
            work=self.work,
        )

    def values(self):
        z = self.scores
        y = self.targets[:, :, None]
        delta = z - np.take_along_axis(z, y, axis=2)
        ce = np.logaddexp.reduce(delta, axis=2)
        margin = -np.where(np.arange(z.shape[-1]) == y, -np.inf, delta).max(2)
        return margin, ce

    def fingerprint(self):
        return _seal(
            [
                self.keys,
                self.scores.shape,
                self.checkpoint,
                self.parent,
                self.block,
                self.work,
                dict(self.protected),
                hashlib.sha256(
                    self.scores.astype("<f8").tobytes()
                    + self.targets.astype("<i8").tobytes()
                ).hexdigest(),
            ]
        )


def _priority(previous, current, rule):
    """The shifted control preserves individual margins and breaks only their linkage."""
    if rule == "shifted":
        previous, current = [
            np.stack([x[:, 0], np.roll(x[:, 1], 1)], 1) for x in (previous, current)
        ]
    now = current > 0
    both = now.all(1)
    if rule == "accuracy":
        return float(now.mean())
    if rule == "joint":
        return float(both.mean())
    floor = np.minimum(previous, current).min(1)
    confidence = 1 / (1 + np.exp(-np.clip(floor, -50, 50)))
    return float(
        (0.5 * (floor > 0) + 0.25 * both + 0.15 * now.mean(1) + 0.1 * confidence).mean()
    )


@dataclass(frozen=True)
class StrategyDiscovery:
    """Bounded pilots followed by continuation of one branch. No implicit refit or deployment."""

    blocks: int = 12
    pilot: int = 2
    rule: str = "persistent"

    def __post_init__(self):
        if (
            type(self.blocks) != int
            or not 2 <= self.blocks <= 256
            or type(self.pilot) != int
            or not 2 <= self.pilot <= self.blocks
            or self.rule not in RULES
        ):
            raise ValueError(
                "Use 2–256 blocks, at least two observations per pilot and a supported rule"
            )

    def run(self, reference, streams):
        """Consume lazy, independently resumable streams in declared priority order.

        Each yield must cover one equally priced block with its monitoring costs included.
        Discarded streams are closed. On any exception the caller must restore the reference.
        A recommendation carries no permission to serve an unchecked checkpoint.
        """
        if (
            not isinstance(reference, DiscoveryFrame)
            or reference.block != 0
            or not isinstance(streams, dict)
            or not 1 <= len(streams) <= 16
            or any(not _name(k) or k == "preserve" for k in streams)
            or self.pilot * len(streams) > self.blocks
        ):
            raise ValueError(
                "Supply a baseline and up to 16 strategies that fit the budget"
            )
        if reference.protected and not any(reference.protected.values()):
            raise ValueError("Need at least one protected success")
        names = tuple(streams)
        base = reference.values()[0]
        base_pairs = int((base > 0).all(1).sum())
        history = {k: [] for k in names}
        last = {k: reference.checkpoint for k in names}
        recent = {}
        pilots = {}
        units = None
        it = {}

        def step(name):
            nonlocal units
            try:
                f = next(it[name])
            except StopIteration as exc:
                raise ValueError("Strategy ended before its budget") from exc
            if (
                not isinstance(f, DiscoveryFrame)
                or f.parent != last[name]
                or f.block != len(history[name]) + 1
                or f.keys != reference.keys
                or f.scores.shape != reference.scores.shape
                or not np.array_equal(f.targets, reference.targets)
                or f.protected.keys() != reference.protected.keys()
            ):
                raise ValueError("Mismatched branch, checkpoint or evaluation panel")
            if units is None:
                units = f.work
            if f.work != units:
                raise ValueError("Unequal block work")
            last[name] = f.checkpoint
            m, ce = f.values()
            lost = sum(v and not f.protected[k] for k, v in reference.protected.items())
            record = dict(
                checkpoint=f.checkpoint,
                block=f.block,
                digest=f.fingerprint(),
                pairs=int((m > 0).all(1).sum()),
                items=int((m > 0).sum()),
                weak=float(ce.max(1).mean()),
                lost=lost,
            )
            history[name].append(record)
            if f.block == self.pilot:
                pilots[name] = None if lost else _priority(recent[name], m, self.rule)
            recent[name] = m

        try:
            for name in names:
                it[name] = iter(streams[name])
                if any(it[k] is it[name] for k in it if k != name):
                    raise ValueError("Each strategy needs its own iterator")
                for _ in range(self.pilot):
                    step(name)
            options = [k for k in names if pilots[k] is not None]
            winner = max(options, key=pilots.get) if options else None
            if winner:
                for _ in range(self.blocks - self.pilot * len(names)):
                    step(winner)
        finally:
            for source in it.values():
                close = getattr(source, "close", None)
                if close is not None:
                    close()
        valid = [
            q
            for q in history.get(winner, [])
            if not q["lost"] and q["pairs"] > base_pairs
        ]
        chosen = (
            max(valid, key=lambda x: (x["pairs"], x["items"], -x["weak"]))
            if valid
            else None
        )
        spent = sum(map(len, history.values()))
        result = dict(
            schema="origami.discovery/1",
            rule=self.rule,
            blocks=self.blocks,
            pilot=self.pilot,
            strategies=list(names),
            work_per_block=units,
            charged=spent * units,
            unused=self.blocks - spent,
            discarded=spent - len(history.get(winner, [])),
            winner=winner,
            protected_cases=len(reference.protected),
            protected_successes=sum(reference.protected.values()),
            baseline=base_pairs,
            reference=reference.fingerprint(),
            pilots=pilots,
            history=history,
            action="audit" if chosen else "preserve",
            block=chosen["block"] if chosen else 0,
            checkpoint=chosen["checkpoint"] if chosen else reference.checkpoint,
        )
        return dict(**result, digest=_seal(result))

    def verify(self, reference, streams, receipt):
        """Recompute a decision from fresh iterators over the original evidence, without fitting."""
        replay = self.run(reference, streams)
        if _seal(replay) != _seal(receipt):
            raise ValueError("Decision did not reproduce")
        return True

    @classmethod
    def verify_decision(cls, report):
        """Recount only the decision from the raw evidence saved by Evolve.discover."""
        try:
            receipt = report["receipt"]
            log = report["evidence"]
            plan = cls(receipt["blocks"], receipt["pilot"], receipt["rule"])
            sizes = {name: len(frames) for name, frames in log["branches"].items()}
            if (
                sizes
                != {name: len(branch) for name, branch in receipt["history"].items()}
                or sum(sizes.values()) > plan.blocks
            ):
                raise ValueError("Wrong number of frames")

            def frames(name):
                for row in log["branches"][name]:
                    yield DiscoveryFrame(**row)

            return plan.verify(
                DiscoveryFrame(**log["reference"]),
                {k: frames(k) for k in receipt["strategies"]},
                receipt,
            )
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError(
                "Need a complete report saved with keep_evidence=True"
            ) from exc
