"""Incremental Evolve training with bounded, verified opposing examples."""

from __future__ import annotations
from copy import deepcopy
from contextlib import contextmanager
import json, os
from pathlib import Path
from time import perf_counter
import numpy as np
from .engram import DynamicEngram, _rows
from .consolidation_backend import Reader, combine
from .consequence import Consequence, ConsequenceVerifier
from .invariant_update import choose, take, fit, decide
from .job import _key

MODES = (
    "invariant",
    "uniform",
    "full",
    "distill",
    "central",
    "boundary",
    "boundary_distill",
    "relational",
    "shuffle",
    "random_pair",
    "sequential",
)


def boundary_pair(snapshot, axis, render):
    """Render the observed pass/fail pair in first-label, second-label order."""
    if (
        type(snapshot) is not dict
        or type(snapshot.get("history")) is not list
        or not callable(render)
    ):
        raise ValueError("Expected a trusted boundary snapshot and renderer")
    data = deepcopy(snapshot)
    if not 1 <= len(data.get("axes", [])) <= 12 or len(data["history"]) > 1200:
        raise ValueError("Malformed boundary snapshot")
    questions = [Consequence(**q) for q in data["axes"]]
    seen = iter(data["history"])

    def read(reference, q, x):
        entry = next(seen, None)
        if type(entry) is not list or len(entry) != 3 or entry[:2] != [q.key, x]:
            raise ValueError("Invalid boundary trace")
        return entry[-1]

    check = ConsequenceVerifier.capture_boundaries(
        data["reference"],
        questions,
        read,
        budget=data["budget"],
        low=data["low"],
        high=data["high"],
    )
    if _key(check) != _key(data) or axis not in check["limits"]:
        raise ValueError("Snapshot or axis mismatch")
    hi = check["limits"][axis]
    pair = render(hi), render(hi - 1)
    _rows([pair])
    if not all(type(x) is str and x.strip() for x in pair) or pair[0] == pair[1]:
        raise ValueError("Ambiguous rendering")
    return pair


class InvariantMemory:
    """One persistent rank-eight adapter, with bounded experience replay and veto checks."""

    def __init__(
        self,
        model,
        *,
        labels=("A", "B"),
        backend="auto",
        device="auto",
        max_weight_gb=6,
        mode="invariant",
        slots=4,
        steps=24,
        lr=0.001,
        strength=0.25,
        seed=67,
        gate=True,
    ):
        if (
            mode not in MODES
            or type(slots) is not int
            or not 4 <= slots <= 16
            or type(steps) is not int
            or not 3 <= steps <= 256
            or type(seed) is not int
            or not 0 <= seed < 2**31
            or type(gate) is not bool
        ):
            raise ValueError("Invalid strategy, replay slots, step count, seed or gate")
        if (
            type(lr) not in (int, float)
            or not 0 < lr <= 0.02
            or type(strength) not in (int, float)
            or not 0 <= strength <= 2
        ):
            raise ValueError("Invalid learning rate or loss weight")
        self._r = DynamicEngram(
            model,
            labels=labels,
            backend=backend,
            device=device,
            max_weight_gb=max_weight_gb,
        )
        try:
            self._reader = Reader(self._r)
            self._binding = dict(
                self._r._binding,
                schema="origami.invariant_memory/1",
                mode=mode,
                slots=slots,
                steps=steps,
                lr=lr,
                strength=strength,
                seed=seed,
                gate=gate,
            )
            self._initial = self._reader.state()
            self._states = []
            self._events = []
            self._standalone = None
        except BaseException:
            self._r.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._states.clear()
        self._events.clear()
        self._reader = self._initial = self._standalone = None
        self._r.close()

    def _open(self):
        if self._reader is None:
            raise RuntimeError("Closed session")

    @property
    def version(self):
        return len(self._events)

    @property
    def labels(self):
        return self._r.labels

    def _weights(self, version):
        self._open()
        if version is None:
            if self._standalone is not None:
                return self._standalone
            version = self.version
        if type(version) is not int or not 0 <= version <= self.version:
            raise ValueError("Unknown version")
        return self._states[version - 1]["weights"] if version else self._initial

    def predict(self, prompts, *, version=None, trace=False):
        """Use only the requested adapter and original two-row output head."""
        weights = self._weights(version)
        z = self._reader.predict(self._reader.encode(prompts), weights)
        result = [self.labels[int(v < 0)] if v != 0 else None for v in z]
        if trace:
            return dict(answers=result, margins=z.tolist())
        return result

    def teach(self, pairs, *, checks, verify, edges=()):
        """Verify a lesson and offer a shared update. Indices in edges mark trusted adjacent pairs."""
        self._open()
        self._trainable()
        cfg = self._binding
        if self.version >= 8 or not callable(verify):
            raise ValueError("Need an independent checker and at most eight lessons")
        x = _rows(pairs)
        c = _rows(checks)
        if not max(8, cfg["slots"]) <= len(pairs) <= 32 or not 2 <= len(checks) <= 12:
            raise ValueError("Use 8..32 teaching pairs and 2..12 check pairs")
        if (
            type(edges) not in (tuple, list)
            or any(type(i) is not int or not 0 <= i < len(pairs) for i in edges)
            or len(set(edges)) != len(edges)
        ):
            raise ValueError("Use unique teaching-pair indices")
        t = perf_counter()
        lesson = json.loads(json.dumps(dict(pairs=pairs, checks=checks, edges=edges)))
        seen = set(self._states[-1]["seen"]) if self.version else set()
        reader = self._reader
        self._r._tokens(x + c, seen)
        for i, p in enumerate(x + c):
            if (
                verify(p, self.labels[i % 2]) is not True
                or verify(p, self.labels[1 - i % 2]) is not False
            ):
                raise ValueError("Unverified or ambiguous decision")
        verified = perf_counter()
        train = reader.encode(x)
        guard = reader.encode(c)
        prior = self._weights(None)
        stack = train
        labels = []
        sizes = []
        allchecks = None
        for state in self._states:
            stack = combine(stack, state["cache"])
            labels.extend(state["teacher"])
            sizes.append(len(state["teacher"]) // 2)
            allchecks = combine(allchecks, state["guard"])
        allchecks = combine(allchecks, guard)
        old = len(allchecks.view) - len(c)
        if reader.mlx:
            # Historical maximum width is independent of which replay pairs survived.
            import mlx.core as mx

            width = max([stack.prefix.shape[1]] + [s["width"] for s in self._states])
            if stack.prefix.shape[1] < width:
                stack.prefix = mx.pad(
                    stack.prefix, [(0, 0), (0, width - stack.prefix.shape[1]), (0, 0)]
                )
            mx.eval(stack.prefix)
        else:
            width = max(map(len, stack.view.tokens))
        seed = cfg["seed"] + 1009 * self.version
        selection = choose(train.view, edges, cfg["mode"], cfg["slots"], seed)
        keep = [i for pair in selection for i in pair]
        before = reader.predict(allchecks, prior)
        ready = perf_counter()
        attempts = []
        chosen = None
        best = None
        current = prior
        for p, event in fit(
            reader,
            stack,
            len(pairs),
            sizes,
            np.array(labels, dtype=np.float32),
            prior,
            cfg["steps"],
            cfg["lr"],
            seed,
            cfg["mode"],
            cfg["strength"],
        ):
            z = reader.predict(allchecks, p)
            decision = decide(before, z, old, cfg["gate"])
            attempts.append(dict(**event, **decision, margins=z.tolist()))
            rank = (
                decision["overall"][0],
                decision["overall"][1],
                decision["new"][0],
                decision["overall"][2],
            )
            if decision["eligible"] and (best is None or rank > best):
                best = rank
                chosen = len(attempts) - 1
                current = p
        trained = perf_counter()
        # Measure only the accepted receiver, including when the proposal was vetoed.
        learned = reader.predict(train, current)
        state = dict(
            cache=take(train, keep),
            teacher=learned[keep].copy(),
            weights=current,
            guard=guard,
            width=width,
            seen=seen,
        )
        report = dict(
            version=self.version + 1,
            action="learn" if chosen is not None else "preserve",
            chosen=chosen,
            attempts=attempts,
            before=before.tolist(),
            new_checks=len(c),
            selected=[list(pair) for pair in selection],
            teacher=state["teacher"].tolist(),
            replay_pairs=sum(sizes) + len(selection),
            steps=cfg["steps"],
            examples=cfg["steps"] * 16,
            train_width=width,
            updates_positions=cfg["steps"] * 16 * width if reader.mlx else None,
            verification_calls=2 * (len(x) + len(c)),
            guard_reads=(1 + len(attempts)) * len(allchecks.view),
            encoded=len(x) + len(c),
            teacher_reads=len(x),
        )
        self._events.append(dict(lesson=lesson, digest=_key(report)))
        self._states.append(state)
        return dict(
            **report,
            seconds=dict(
                verify=verified - t,
                prepare=ready - verified,
                fit_and_checks=trained - ready,
                remember=perf_counter() - trained,
            ),
        )

    @staticmethod
    def diagnose(reports):
        """Explain the latest decision using consecutive teach reports. No model reads."""
        if not isinstance(reports, (tuple, list)) or not 1 <= len(reports) <= 8:
            raise ValueError("Pass all teach reports through the lesson of interest")
        sizes = []
        for i, r in enumerate(reports, 1):
            if not isinstance(r, dict) or r.get("version") != i:
                raise ValueError("Expected consecutive teach reports beginning at one")
            count = r.get("new_checks")
            if type(count) is not int or not 4 <= count <= 24 or count % 2:
                raise ValueError("Invalid guard size")
            sizes.append(count)
        old = sum(sizes[:-1])
        sign = np.tile([1, -1], sum(sizes) // 2)

        def correct(margins):
            data = np.asarray(margins, dtype=float)
            if data.shape != sign.shape or not np.isfinite(data).all():
                raise ValueError("Invalid guard margins")
            return data * sign > 0

        latest = reports[-1]
        before = correct(latest["before"])
        start = int(before[old:].sum())
        attempts = []
        for a in latest["attempts"]:
            after = correct(a["margins"])
            lost = before[:old] & ~after[:old]
            if int(lost.sum()) != a["lost"]:
                raise ValueError("Inconsistent guard loss")
            by_lesson = []
            offset = 0
            for count in sizes[:-1]:
                by_lesson.append(int(lost[offset : offset + count].sum()))
                offset += count
            attempts.append(
                dict(
                    step=a["step"],
                    gain=int(after[old:].sum()) - start,
                    old_losses=by_lesson,
                )
            )
        gains = [a for a in attempts if a["gain"] > 0]
        safe = [a for a in gains if not any(a["old_losses"])]
        if latest["action"] == "learn":
            reason = "accepted"
        elif start == sizes[-1]:
            reason = "already_correct_on_checks"
        elif not gains:
            reason = "no_new_gain"
        elif not safe:
            reason = "interference"
        else:
            raise ValueError("Preserved despite an eligible proposal")
        return dict(
            reason=reason,
            initial_correct=start,
            improving=len(gains),
            improving_without_guard_loss=len(safe),
            attempts=attempts,
        )

    def rollback(self):
        """Remove the newest lesson and its rehearsal data."""
        self._open()
        if not self.version:
            raise ValueError("No prior lesson")
        self._states.pop()
        self._events.pop()
        return self.version

    def save(self, path):
        """Write an exclusive, private replay log with the original lesson texts."""
        self._open()
        self._trainable()
        data = dict(binding=self._binding, events=self._events)
        blob = json.dumps(
            dict(data=data, digest=_key(data)), ensure_ascii=False
        ).encode()
        if len(blob) > 16 * 1024**2:
            raise ValueError("Oversized replay")
        with os.fdopen(
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
        ) as f:
            f.write(blob)
        return Path(path)

    def restore(self, path, *, verify):
        """Reverify and retrain from an identical trusted log. Fail atomically."""
        self._open()
        self._trainable()
        if self.version:
            raise ValueError("Use a fresh session")
        with Path(path).open("rb") as f:
            blob = f.read(16 * 1024**2 + 1)
        if len(blob) > 16 * 1024**2:
            raise ValueError("Oversized replay")
        obj = json.loads(blob)
        data = obj["data"]
        if (
            _key(data) != obj["digest"]
            or data["binding"] != self._binding
            or type(data["events"]) is not list
            or len(data["events"]) > 8
        ):
            raise ValueError("Incompatible replay")
        try:
            for event in data["events"]:
                self.teach(**event["lesson"], verify=verify)
                if self._events[-1] != event:
                    raise ValueError("Replay mismatch")
        except BaseException:
            self._events.clear()
            self._states.clear()
            raise
        return self.version

    def _trainable(self):
        if self._standalone is not None:
            raise RuntimeError("Standalone receiver is inference-only")

    @contextmanager
    def _format(self):
        fold = self._reader.n.fold
        meta = fold.meta
        try:
            fold.meta = dict(
                meta,
                receiver="origami.invariant.binary.research/1",
                labels=_key(list(self.labels)),
            )
            yield fold
        finally:
            fold.meta = meta

    def save_receiver(self, path):
        """Write a local research checkpoint with weights only. Does not certify generalization."""
        self._open()
        if not self.version or not any(
            s["weights"] is not self._initial for s in self._states
        ):
            raise ValueError("No retained update")
        with self._reader.mounted(self._weights(None)), self._format() as fold:
            return fold.export(path)

    def load_receiver(self, path):
        """Mount a trusted, same-backend weights-only checkpoint on a fresh session."""
        self._open()
        self._trainable()
        if self.version:
            raise ValueError("Use a fresh session")
        with self._reader.mounted(self._initial), self._format() as fold:
            stamp = fold.load(path)
            self._standalone = self._reader.state()
        return stamp

    def audit(self, lessons, *, verify):
        """Compare every stage on separate verified pairs per lesson. No training or selection."""
        self._open()
        if (
            not self.version
            or type(lessons) not in (list, tuple)
            or len(lessons) != self.version
            or not callable(verify)
        ):
            raise ValueError("Supply a verified audit set for each attempted lesson")
        groups = [_rows(pairs) for pairs in lessons]
        prompts = [s for group in groups for s in group]
        if len(prompts) > 512:
            raise ValueError("Use at most 256 audit pairs in total")
        seen = set(self._states[-1]["seen"])
        self._r._tokens(prompts, seen)
        for i, p in enumerate(prompts):
            if (
                verify(p, self.labels[i % 2]) is not True
                or verify(p, self.labels[1 - i % 2]) is not False
            ):
                raise ValueError("Ambiguous audit answer")
        data = self._reader.encode(prompts)
        margins = np.stack(
            [
                self._reader.predict(data, self._weights(i))
                for i in range(self.version + 1)
            ]
        )
        right = (margins * np.tile([1.0, -1.0], len(prompts) // 2)) > 0
        details = []
        start = 0
        for j, group in enumerate(groups, 1):
            correct = right[:, start : start + len(group)]
            first = correct[j]
            lost = first & ~correct[j:].all(axis=0)
            end = correct[-1]
            details.append(
                dict(
                    lesson=j,
                    items=len(group),
                    baseline=int(correct[0].sum()),
                    before=int(correct[j - 1].sum()),
                    immediate=int(first.sum()),
                    final=int(end.sum()),
                    final_pairs=int(end.reshape(-1, 2).all(axis=1).sum()),
                    fixed_at_lesson=int((first & ~correct[j - 1]).sum()),
                    lost_later=np.flatnonzero(lost).tolist(),
                    lost_at_end=np.flatnonzero(first & ~end).tolist(),
                    harm_vs_base=np.flatnonzero(correct[0] & ~end).tolist(),
                )
            )
            start += len(group)
        return dict(
            lessons=details,
            inputs=_key(prompts),
            margins=margins.tolist(),
            correct=right.sum(axis=1).tolist(),
            any_old_loss=any(x["lost_later"] for x in details),
        )
