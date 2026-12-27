"""NEXUS. One changing native model. No task switch at serving time."""

from __future__ import annotations
import hashlib, json, math, re, tempfile, time
from pathlib import Path
import numpy as np

MODES = (
    "nexus",
    "adaptive",
    "ablated",
    "inherit",
    "current",
    "shuffled",
    "unpaired",
    "fixed",
    "reset",
    "sequential",
    "replay",
    "projected",
    "joint",
)
STYLES = ((0.018, 7.0, 1.0), (0.05, 11.0, 1.5), (0.012, 5.0, 0.5))
LR = (0.00012, 0.00026, 0.00006)


def validate(lessons, role="train"):
    seen = set()
    names = set()
    if not isinstance(lessons, list) or not 1 <= len(lessons) <= (
        25 if role == "test" else 24
    ):
        raise ValueError("Supply 1 to 24 lessons and a separate audit guard")
    roles = ["teach", "dev"] if role == "train" else ["test"]
    for s in lessons:
        if (
            not isinstance(s, dict)
            or not isinstance(s.get("name"), str)
            or (role == "train" and s["name"] == "__protected__")
            or set(s) != {"name", *roles}
            or not re.fullmatch(r"[\w-]{1,48}", s["name"])
            or s["name"] in names
        ):
            raise ValueError(
                "Use distinct names and separate training and audit panels"
            )
        names.add(s["name"])
        for part in roles:
            rows = s[part]
            if not isinstance(rows, list) or not 2 <= len(rows) <= 256 or len(rows) % 2:
                raise ValueError("Supply 1 to 128 complete pairs per split")
            for j, r in enumerate(rows):
                if (
                    not isinstance(r, dict)
                    or set(r) != {"prompt", "answer"}
                    or not all(
                        isinstance(x, str) and x.strip() and len(x) <= 4096
                        for x in r.values()
                    )
                    or "\n" in r["answer"]
                    or r["answer"] != r["answer"].strip()
                ):
                    raise ValueError("Use a text prompt and a one-line response")
                key = " ".join(r["prompt"].split()).casefold()
                if key in seen:
                    raise ValueError("Overlapping prompts")
                seen.add(key)
                if j % 2 and r["answer"] == rows[j - 1]["answer"]:
                    raise ValueError("Pair needs two distinct outcomes")
    return seen


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    ).hexdigest()


def flags(bits):
    bits = np.asarray(bits, dtype=bool)
    return dict(
        n=len(bits),
        correct=int(bits.sum()),
        both=int(bits.reshape((-1, 2)).all(1).sum()),
        flags=bits.tolist(),
    )


def change(before, after):
    left = np.asarray(before, dtype=bool)
    right = np.asarray(after, dtype=bool)
    if left.shape != right.shape:
        raise ValueError("Incompatible panels")
    return dict(
        gain=int((right & ~left).sum()),
        lost=int((left & ~right).sum()),
        after=int(right.sum()),
        before=int(left.sum()),
    )


def gate(now, prior, protect, norm, *, max_norm=0.18, tolerance=0):
    """No net substitution for damage. Count losses among previously correct rows."""
    failures = []
    if now["after"] <= now["before"]:
        failures.append("no new-skill gain")
    if protect["lost"]:
        failures.append("lost protection")
    if prior["lost"] > tolerance:
        failures.append("lost earlier example")
    if not math.isfinite(norm) or norm > max_norm:
        failures.append("norm limit")
    return failures


def _choices(history, mode):
    # Earlier candidate outcomes alone determine the two recipes to test next.
    score = np.array([0.15, 0.10, 0.05])
    times = np.ones(3)
    for event in history:
        for results in event["strategies"]:
            k = results["recipe"]
            if k >= 3:
                continue
            score[k] += max(r["reward"] for r in results["trials"])
            times[k] += 1
    value = score / times + 0.18 / np.sqrt(times)
    if mode in ("sequential", "replay", "projected", "joint", "reset"):
        return [0, 1, 2], value.tolist()
    if mode == "fixed":
        return [0, 1, 3], value.tolist()
    order = sorted(range(len(value)), key=lambda k: -value[k])
    if mode == "nexus":
        return order[:2] + [3] + [k + 4 for k in order[:2]], value.tolist()
    if mode in ("adaptive", "ablated", "shuffled", "unpaired"):
        order = order[:2] + [3]
    return order, value.tolist()


def _pairs(ids):
    return [(a, b) for a, b in zip(ids[::2], ids[1::2], strict=True)]


def _atomic(path, body):
    from .job import _save

    _save(path, dict(body, checksum=digest(body)))


def _read(path):
    body = json.loads(path.read_bytes())
    if body.pop("checksum") != digest(body):
        raise ValueError("Changed NEXUS record")
    return body


def _file(path):
    from ..integrated.runtime import digest as file_digest

    return file_digest(path)


class Panels:
    """Immutable, labelled fits and diagnostic pairs. No test split."""

    def __init__(self, native, lessons, protection):
        from .nexus_mlx import Bank

        seen = validate(lessons)
        _guards(protection, seen)
        self.ids = {}
        self.rows = []
        for s in lessons:
            for role in ["teach", "dev"]:
                start = len(self.rows)
                self.rows.extend(s[role])
                self.ids[s["name"], role] = list(range(start, len(self.rows)))
        if len(self.rows) > 4096:
            raise ValueError("Training row limit")
        self.n = native
        self.bank = Bank(native, self.rows)
        self.protected = Bank(native, protection)
        self.anchor = list(range(len(protection)))


class Pathway:
    def __init__(self, panels, mode, seed, tolerance=0, deadline=None):
        if mode not in MODES:
            raise ValueError("Invalid policy")
        self.p = panels
        self.n = panels.n
        self.mode = mode
        self.seed = seed
        self.tolerance = tolerance
        self.deadline = deadline
        self.w = self.n.initial
        self.states = []
        self.history = []

    def check(self):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise TimeoutError("NEXUS time budget exceeded")

    def past(self):
        return [x["name"] for x in self.history]

    def prior(self):
        mx = self.n.mx
        base = self.n.initial
        deltas = []
        for event, w in zip(self.history, self.states, strict=True):
            if event["accepted"]:
                deltas.append(w.astype(mx.float32) - base.astype(mx.float32))
            base = w
        return deltas[-5:]

    def step(self, name):
        from .nexus_mlx import solve, adam, ridge

        self.check()
        t = time.monotonic()
        work = self.n.work.copy()
        mx = self.n.mx
        if name in self.past():
            raise ValueError("Repeated lesson")
        seed = self.seed + len(self.history) * 65537
        p = self.p
        bank = p.bank
        old_dev = [i for k in self.past() for i in p.ids[k, "dev"]]
        target = p.ids[name, "dev"]
        dev = target + old_dev
        train = p.ids[name, "teach"]
        past = [i for k in self.past() for i in p.ids[k, "teach"]]
        shadow = p.protected
        incumbent = self.w
        before, raw = bank.evaluate(incumbent, dev)
        prior_safe, _ = shadow.evaluate(incumbent, p.anchor)
        origin_safe, _ = shadow.evaluate(self.n.initial, p.anchor)
        protect = origin_safe | prior_safe
        policy, scores = _choices(self.history, self.mode)
        steps = []
        selected = None
        high = None
        past_shifts = self.prior()
        now_flags, now_gap = bank.evaluate(incumbent, train)
        old_f, old_m = (
            bank.evaluate(incumbent, past) if past else (np.array([]), np.array([]))
        )
        past_risk = {k: float(v) for k, v in zip(past, old_m)}
        # Rehearse a mix of fragile and representative relations, balanced by past task.
        old = []
        conventional = self.mode in ("replay", "projected", "sequential")
        for j, k in enumerate(self.past()):
            groups = _pairs(p.ids[k, "teach"])
            rng = np.random.default_rng(seed + j)
            rng.shuffle(groups)
            keep = min(8, len(groups))
            if not conventional:
                groups.sort(key=lambda g: min(abs(past_risk[i]) for i in g))
                pool = groups[keep // 2 :]
                rng.shuffle(pool)
                groups = groups[: keep // 2] + pool
            old.extend(i for g in groups[:keep] for i in g)
        if self.mode == "sequential":
            old = []
        if self.mode == "joint":
            train = train + past
            old = []
        for recipe in policy:
            self.check()
            rng = np.random.default_rng(seed)
            current = self.n.initial if self.mode in ("joint", "reset") else incumbent
            state = {"step": 0, "moments": {}}
            use_adam = conventional or recipe == 3
            rate = LR[recipe % 3]
            style = STYLES[(recipe - 4) if recipe >= 4 else recipe % 3]
            if self.mode == "unpaired":
                style = (*style[:2], 0.0)
            results = []
            for r in range(3):
                self.check()
                # Every candidate is trained only on trusted rows. Re-evaluate the frontier after each update.
                correct, dist = bank.evaluate(current, train)
                ids = _pairs(train)
                if self.mode not in ("joint", "reset") and len(ids) > 8:
                    need = {i: float(x) for i, x in zip(train, dist)}
                    ids.sort(key=lambda g: min(need[g[0]], need[g[1]]))
                    part = ids[len(ids) // 2 :]
                    rng.shuffle(part)
                    ids = ids[: len(ids) // 2] + part
                    ids = ids[: max(8, math.ceil(len(ids) * 0.84))]
                focus = [i for group in ids for i in group]
                if use_adam:
                    for tstep in range(6):
                        sample = rng.choice(len(ids), min(len(ids), 8), replace=False)
                        batch = [i for index in sample for i in ids[index]]
                        if old:
                            pairs = _pairs(old)
                            batch.extend(
                                i
                                for k in rng.choice(
                                    len(pairs), min(4, len(pairs)), replace=False
                                )
                                for i in pairs[k]
                            )
                        current = adam(bank, incumbent, batch, state, rate)
                    if self.mode == "projected" or recipe == 3:
                        basis = (
                            mx.concatenate(
                                [shadow.unit, bank.unit[mx.array(bank.tokens(old))]]
                            )
                            if old
                            else shadow.unit
                        )
                        delta = state["delta"]
                        step = delta - ridge(basis, basis @ delta.T, 0.02)
                        state["delta"] = step
                        current = (incumbent.astype(mx.float32) + step).astype(
                            incumbent.dtype
                        )
                    note = {"lr": rate}
                else:
                    off = recipe >= 4 or self.mode in (
                        "current",
                        "joint",
                        "reset",
                        "ablated",
                    )
                    current, note = solve(
                        bank,
                        current,
                        focus,
                        old if self.mode != "reset" else [],
                        shadow,
                        past_shifts if self.mode not in ("joint", "reset") else [],
                        "current" if off else self.mode,
                        seed + r,
                        style,
                        r,
                    )
                after, confidence = bank.evaluate(current, dev)
                guard, _ = shadow.evaluate(current, p.anchor)
                # Lost earlier calibration answers can be stabilized by constraining
                # the proposal on the exact activations that carried those answers.
                b = len(target)
                proposed = current
                repaired = []
                if self.mode not in ("reset", "joint", "sequential", "replay"):
                    repair_rows = set()
                    repair_safe = set()
                    for attempt in range(2):
                        dropped = np.flatnonzero(before[b:] & ~after[b:])
                        unsafe = np.flatnonzero(protect & ~guard)
                        if not len(dropped) and not len(unsafe):
                            break
                        repair_rows.update(old_dev[i] for i in dropped)
                        repair_safe.update(int(j) for j in unsafe)
                        X = mx.concatenate(
                            [
                                bank.unit[mx.array(bank.tokens(sorted(repair_rows)))],
                                shadow.unit[
                                    mx.array(shadow.tokens(sorted(repair_safe)))
                                ],
                            ]
                        )
                        delta = proposed.astype(mx.float32) - incumbent.astype(
                            mx.float32
                        )
                        adjusted = proposed.astype(mx.float32) - ridge(
                            X, X @ delta.T, 0.00025
                        )
                        current = adjusted.astype(incumbent.dtype)
                        repaired.append(
                            dict(rows=sorted(repair_rows), guard=sorted(repair_safe))
                        )
                        after, confidence = bank.evaluate(current, dev)
                        guard, _ = shadow.evaluate(current, p.anchor)
                        self.n.work["repairs"] += 1
                now = change(before[:b], after[:b])
                prior = change(before[b:], after[b:])
                safe = change(protect, guard)
                norm = self.n.relative(current)
                reasons = gate(now, prior, safe, norm, tolerance=self.tolerance)
                score = flags(after[:b])
                delta_pairs = score["both"] - flags(before[:b])["both"]
                if delta_pairs < 0:
                    reasons.append("paired regression")
                utility = (
                    now["after"]
                    - now["before"]
                    + delta_pairs
                    - 2 * prior["lost"]
                    - 2 * safe["lost"]
                ) / b
                rank = (
                    utility,
                    -now["lost"],
                    prior["gain"],
                    float(np.clip(confidence[:b], -6, 6).mean()),
                    -norm,
                )
                results.append(
                    dict(
                        round=r + 1,
                        now=now,
                        old=prior,
                        protected=safe,
                        norm=norm,
                        train_ok=int(correct.sum()),
                        repair=repaired,
                        focus=focus,
                        flags=after.tolist(),
                        guard=guard.tolist(),
                        reward=utility,
                        errors=reasons,
                        **note,
                    )
                )
                if not reasons and (high is None or rank > high):
                    high = rank
                    selected = (current, recipe, r + 1)
                current = proposed
            steps.append(dict(recipe=recipe, trials=results))
        self.check()
        if selected:
            self.w = selected[0]
        event = dict(
            name=name,
            accepted=bool(selected),
            selection=list(selected[1:]) if selected else None,
            before=before.tolist(),
            candidate_history=scores,
            strategies=steps,
            reference=old,
            initial_training=flags(now_flags),
            protected=protect.tolist(),
            norm=self.n.relative(self.w),
            seconds=time.monotonic() - t,
            work=dict(self.n.work - work),
        )
        self.history.append(event)
        self.states.append(self.w)
        return event


def write_projection(native, w, path):
    from .artifacts import write_once

    # Bind only the native projection. The rest of the model stays byte-for-byte frozen.
    mx = native.mx
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        f = Path(tmp) / "projection.safetensors"
        mx.save_safetensors(
            str(f), {native.key: w}, metadata={"base": native.profile, "format": "mlx"}
        )
        write_once(path, f.read_bytes())
    return _file(path)


def read_projection(native, path, expected):
    if (
        not isinstance(expected, str)
        or not re.fullmatch("[a-f0-9]{64}", expected)
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 100_000_000
        or _file(path) != expected
    ):
        raise ValueError("Bad native projection hash")
    tensors, meta = native.mx.load(str(path), return_metadata=True)
    if set(tensors) != {native.key} or meta.get("base") != native.profile:
        raise ValueError("Wrong native projection or model")
    w = tensors[native.key]
    if (
        w.shape != native.initial.shape
        or w.dtype != native.dtype
        or not native.mx.isfinite(w).all().item()
    ):
        raise ValueError("Invalid weights")
    return w


def save_stage(n, c, path):
    event = c.history[-1]
    if event["accepted"]:
        f = path / f"stage-{len(c.history):02d}.safetensors"
        if f.is_symlink():
            raise ValueError("Unexpected symlink")
        # Recover a crash between a complete checkpoint write and the journal commit
        # only if the newly computed tensor matches the orphan byte for byte.
        if f.exists():
            if not f.is_file() or f.stat().st_size > 100_000_000:
                raise ValueError("Invalid prior checkpoint")
            event["sha256"] = _file(f)
        else:
            event["sha256"] = write_projection(n, c.w, f)
        check = read_projection(n, f, event["sha256"])
        if not n.mx.array_equal(check, c.w).item():
            raise ArithmeticError(
                "Checkpoint round-trip mismatch. Preserve the old run and use a new directory."
            )
    return event


def _guards(protection, seen):
    if not isinstance(protection, list) or not 1 <= len(protection) <= 256:
        raise ValueError("Supply 1 to 256 separate multiple-choice protections")
    for r in protection:
        if (
            not isinstance(r, dict)
            or not {"prompt", "answer", "options"} <= set(r)
            or not all(
                isinstance(r[k], str) and r[k].strip()
                for k in ("prompt", "answer", "options")
            )
        ):
            raise ValueError("Expected prompt, options and answer strings")
        key = " ".join(r["prompt"].split()).casefold()
        options = r["options"]
        if (
            key in seen
            or len(r["prompt"]) > 4096
            or not 2 <= len(options) <= 4
            or not options.isalpha()
            or len(r["answer"]) != 1
            or r["answer"] not in options
            or len(set(options)) != len(options)
        ):
            raise ValueError("Invalid or duplicate protected question")
        seen.add(key)


def _restore(n, root, j):
    if (
        j.get("schema") != "origami.nexus/1"
        or j["profile"] != n.profile
        or j["mode"] not in MODES
        or j["tolerance"] != 0
        or not isinstance(j["seed"], int)
        or len(j["history"]) != len(j["lessons"])
    ):
        raise ValueError("Incompatible or incomplete NEXUS history")
    _guards(j["protect"], validate(j["lessons"]))
    weights = [n.initial]
    for i, (ev, s) in enumerate(zip(j["history"], j["lessons"], strict=True), 1):
        if (
            ev["name"] != s["name"]
            or ev["accepted"] != bool(ev["selection"])
            or ev["accepted"] != ("sha256" in ev)
        ):
            raise ValueError("Inconsistent stage")
        w = weights[-1]
        if ev["accepted"]:
            k, epoch = ev["selection"]
            method = next(v for v in ev["strategies"] if v["recipe"] == k)
            if not 1 <= epoch <= 3 or method["trials"][epoch - 1]["errors"]:
                raise ValueError("Cannot load a rejected trial")
            w = read_projection(n, root / f"stage-{i:02d}.safetensors", ev["sha256"])
            if n.relative(w) > 0.18:
                raise ValueError("Invalid displacement")
        weights.append(w)
    return weights


def _live(n, w, rows):
    n.set(w)
    out = n.greedy([r["prompt"] for r in rows], tokens=16)
    return dict(
        **flags([s == r["answer"] for s, r in zip(out, rows, strict=True)]), outputs=out
    )


class ContinualLearner:
    """Local SmolLM3 learner with a single native projection and resumable history."""

    def __init__(self, model, memory, *, mode="nexus", seed=73):
        if mode not in MODES or type(seed) != int or not 0 <= seed < 2**32:
            raise ValueError("Invalid NEXUS strategy or seed")
        from .nexus_mlx import Native

        self.root = Path(memory).expanduser()
        self.path = self.root / "journal.json"
        if self.root.is_symlink() or self.path.is_symlink():
            raise ValueError("Use a private local directory")
        self._n = Native(model)
        self._weights = [self._n.initial]
        self._j = dict(
            schema="origami.nexus/1",
            profile=self._n.profile,
            mode=mode,
            seed=seed,
            lessons=[],
            protect=[],
            history=[],
            tolerance=0,
        )
        if self.path.exists():
            self._j = _read(self.path)
            self._weights = _restore(self._n, self.root, self._j)
            if self._j["mode"] != mode or self._j["seed"] != seed:
                raise ValueError("Resume using the original mode and seed")
        self._n.set(self._weights[-1])

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        """Release the shared model and training checkpoints."""
        self._weights = []
        self._n = None

    def _active(self):
        if self._n is None:
            raise RuntimeError("Learner is closed")

    def _check(self):
        self._active()
        if (
            self.path.is_symlink()
            or (self.path.exists() and _read(self.path) != self._j)
            or (self._j["history"] and not self.path.exists())
        ):
            raise RuntimeError("History changed. Reopen the learner.")

    @property
    def history(self):
        """Independent copy of trial results, diagnostics and decisions."""
        import copy

        return copy.deepcopy(self._j["history"])

    def learn(self, name, *, teach, dev, protect=None, seconds=180):
        """Try a lesson. Freeze protection prompts at the first call and persist the decision."""
        import copy
        from .job import _writer

        if type(seconds) not in (float, int) or not 0 < seconds <= 3600:
            raise ValueError("Invalid time limit")
        deadline = time.monotonic() + seconds
        self._active()
        with _writer(self.root):
            self._check()
            j = copy.deepcopy(self._j)
            if not j["lessons"]:
                j["protect"] = copy.deepcopy(protect)
            elif protect is not None and protect != j["protect"]:
                raise ValueError("Cannot replace existing protections")
            j["lessons"].append(copy.deepcopy(dict(name=name, teach=teach, dev=dev)))
            panels = Panels(self._n, j["lessons"], j["protect"])
            c = Pathway(panels, j["mode"], j["seed"], deadline=deadline)
            c.states = self._weights[1:]
            c.history = j["history"]
            c.w = self._weights[-1]
            event = c.step(name)
            save_stage(self._n, c, self.root)
            _atomic(self.path, j)
            self._j = j
            self._weights.append(c.w)
            self._n.set(c.w)
            return copy.deepcopy(event)

    def generate(self, prompt, *, stage=None, tokens=16):
        """Generate from a shared model. Stage zero restores the untouched base for this call."""
        self._active()
        if stage is None:
            stage = len(self._weights) - 1
        if type(stage) != int or not 0 <= stage < len(self._weights):
            raise ValueError("Unknown stage")
        try:
            self._n.set(self._weights[stage])
            return self._n.greedy([prompt], tokens=tokens)[0]
        finally:
            self._n.set(self._weights[-1])

    def audit(self, lessons, *, protected):
        """Check every stage by free generation. Use new pairs for all lessons and protected skills."""
        from .job import _writer
        from .artifacts import write_once

        self._active()
        with _writer(self.root):
            self._check()
            if not self._j["history"]:
                raise ValueError("No lessons")
            used = validate(self._j["lessons"])
            _guards(self._j["protect"], used)
            validate(lessons, "test")
            received = validate(
                lessons + [{"name": "__protected__", "test": protected}], "test"
            )
            order = [l["name"] for l in self._j["lessons"]]
            if used & received or [l["name"] for l in lessons] != order:
                raise ValueError(
                    "Use unseen prompts and evaluate every lesson in order"
                )
            path = self.root / f"audit-{len(order):02d}.json"
            if path.exists():
                raise FileExistsError("This history has already been audited")
            rows = [r for l in lessons for r in l["test"]]
            if len(rows) + len(protected) > 2048:
                raise ValueError("Audit limit exceeded")
            sizes = [len(l["test"]) for l in lessons]
            trials = []
            try:
                for w in self._weights:
                    trials.append(_live(self._n, w, rows + protected))
            finally:
                self._n.set(self._weights[-1])
            report = _retention(trials, sizes)
            record = dict(
                journal=digest(self._j),
                panel=digest([lessons, protected]),
                results=report,
                trials=trials,
            )
            write_once(
                path,
                json.dumps(
                    dict(**record, checksum=digest(record)), allow_nan=False
                ).encode(),
            )
            return report

    def export(self, destination, *, research=False):
        """Export an ordinary local model. Unverified or regressed stages require explicit research mode."""
        from .job import _writer
        from .nexus_export import materialize

        self._active()
        with _writer(self.root):
            self._check()
            j = self._j
            if len(self._weights) == 1 or not any(e["accepted"] for e in j["history"]):
                raise ValueError("No learned state")
            if research is not True:
                path = self.root / f"audit-{len(j['history']):02d}.json"
                if path.is_symlink() or not path.exists():
                    raise ValueError("Audit this exact history before export")
                audit = _read(path)
                check = _retention(audit["trials"], audit["results"]["sizes"])
                if (
                    len(j["history"]) != len(check["sizes"])
                    or audit["journal"] != digest(j)
                    or check != audit["results"]
                    or not check["passed"]
                ):
                    raise ValueError("Retention verification failed")
            return materialize(
                self._n, self._weights[-1], destination, digest(j), research is True
            )


def _retention(trials, sizes):
    """Track row losses from each acquisition and all intermediate regressions."""
    bits = np.array([x["flags"] for x in trials], dtype=bool)
    boundary = sum(sizes)
    if (
        len(sizes) + 1 != len(trials)
        or bits.ndim != 2
        or bits.shape[1] <= boundary
        or not sizes
        or any(type(n) != int or n < 2 or n % 2 for n in sizes)
    ):
        raise ValueError("Invalid retention matrix")
    known = bits[0].copy()
    gains = []
    pairs = []
    lost = []
    for i, n in enumerate(sizes, 1):
        # Preserve all previously correct answers on already taught and protected skills.
        k = sum(sizes[: i - 1])
        gains.append(change(bits[0, k : k + n], bits[-1, k : k + n]))
        before_pairs = bits[0, k : k + n].reshape(-1, 2).all(1)
        final_pairs = bits[-1, k : k + n].reshape(-1, 2).all(1)
        pairs.append(change(before_pairs, final_pairs))
        mask = np.arange(len(known))
        lost.append(
            int(np.sum(known & ~bits[i] & ((mask < k + n) | (mask >= boundary))))
        )
        known[: k + n] |= bits[i, : k + n]
        known[boundary:] |= bits[i, boundary:]
    protected = change(bits[0, boundary:], bits[-1, boundary:])
    endpoint = change(bits[0, :boundary], bits[-1, :boundary])
    return dict(
        sizes=sizes,
        loss_events=lost,
        final=endpoint,
        lessons=gains,
        complete_pairs=pairs,
        protected=protected,
        passed=not any(lost)
        and all(
            p["gain"] or p["after"] == n // 2 for p, n in zip(pairs, sizes, strict=True)
        )
        and not endpoint["lost"]
        and endpoint["gain"] > 0
        and not protected["lost"],
    )
