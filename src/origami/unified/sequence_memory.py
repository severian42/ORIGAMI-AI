"""Dynamic Engram for verified multi-token response strings. No task ID at read time."""

from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
from ..evolve.engram import native_view
from ..evolve.engram_memory import Memory, solve, join
from ..evolve.episodes import generate
from ..evolve.job import _open, _name
from ..evolve.job_io import check_prompts
from ..evolve.runtime import ledger


THRESHOLDS = (0.05, 0.1, 0.2, 0.4, 0.65)


def _view(net, texts, check):
    parts = []
    for i in range(0, len(texts), 8):
        check()
        prompts = texts[i : i + 8]
        rows = net._prompts(prompts, None)
        parts.append(native_view(net, prompts, [r[0] for r in rows]))
    return join(*parts)


class SequenceTable:
    """Joint paired kernel, fitting a full response codebook on labeled teaching rows."""

    def __init__(self, view, rows, targets):
        self.memory = Memory(view, "joint")
        labels = [r["answer"] for r in rows]
        self.classes, idx = np.unique(labels, return_inverse=True)
        y = np.eye(len(self.classes))[idx]
        self.count = Counter(labels)
        self.target = set(targets)
        self.indices = np.asarray(
            [i for i, r in enumerate(rows) if r["skill"] in self.target]
        )
        self.allowed = {labels[i] for i in self.indices}
        kernel = self.memory.kernel(view)[0]
        inv = solve(kernel, np.eye(len(y)))
        self.alpha = inv @ y
        # Block PRESS with fixed features. Leave each pair's labels out jointly.
        # This measures training support, never independent verification.
        self.support = []
        for i in range(0, len(y), 2):
            sub = slice(i, i + 2)
            score = y[sub] - np.linalg.solve(inv[sub, sub], self.alpha[sub])
            ix = idx[sub]
            gap = score[np.arange(2), ix] - score[np.arange(2), ix[::-1]]
            self.support.append(float(np.clip(min(gap), 0, 1)))
        if not np.isfinite(self.alpha).all() or not np.isfinite(self.support).all():
            raise ValueError("Unstable Engram solve")

    def suggestions(self, view):
        cross, local = self.memory.kernel(view)
        scores = cross @ self.alpha
        if not np.isfinite(scores).all():
            raise ValueError("Invalid Engram scores")
        eligible = set(self.indices.tolist())
        result = []
        for i, row in enumerate(scores):
            # Reject an unsupported or ambiguous response. A one-off string
            # containing a case-specific value cannot be copied by this reader.
            j = int(np.argmax(row))
            text = str(self.classes[j])
            gap = float(row[j] - np.max(np.delete(row, j)))
            nearest = int(np.argmax(cross[i]))
            if (
                text not in self.allowed
                or nearest not in eligible
                or self.count[text] < 2
                or local[i, nearest] < 0.08
                or gap <= 0
            ):
                result.append([None, 0.0])
            else:
                result.append([text, gap])
        return result


def combine(fallback, suggestions, threshold):
    return [
        s if threshold is not None and s is not None and g >= threshold else y
        for y, (s, g) in zip(fallback, suggestions, strict=True)
    ]


class FastMemory:
    def __init__(self, net, rows, targets, check):
        if not isinstance(rows, list) or not rows or len(rows) > 512 or len(rows) % 2:
            raise ValueError("Engram needs 1–256 complete teaching pairs")
        if any(
            not isinstance(row, dict)
            or set(row) != {"skill", "prompt", "answer"}
            or not all(isinstance(v, str) and v.strip() for v in row.values())
            or not _name(row["skill"])
            for row in rows
        ):
            raise ValueError("Malformed Engram examples")
        if any(
            a["skill"] != b["skill"] or a["answer"].strip() == b["answer"].strip()
            for a, b in zip(rows[::2], rows[1::2], strict=True)
        ):
            raise ValueError("Engram requires opposing pairs from one skill")
        skills = {r["skill"] for r in rows}
        if (
            not isinstance(targets, (list, set))
            or not targets
            or not all(isinstance(t, str) and t in skills for t in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError("Invalid Engram scope")
        self.rows = rows
        self.check = check
        self.targets = sorted(targets)
        self.net = net
        self.threshold = None
        view = _view(net, [r["prompt"] for r in rows], check)
        self.table = SequenceTable(view, rows, targets)

    def read(self, texts):
        return self.table.suggestions(_view(self.net, texts, self.check))

    def panel(self, panel):
        texts = [row["prompt"] for rows in panel.values() for row in rows]
        values = iter(self.read(texts))
        return {k: [next(values) for _ in v] for k, v in panel.items()}

    def payload(self, initial):
        return dict(
            schema="origami.sequence/1",
            initial=initial,
            base=self.net.profile,
            backend=self.net.backend,
            rows=self.rows,
            targets=self.targets,
            threshold=self.threshold,
        )


def mix(before, suggestions, threshold):
    return {
        k: combine(values, suggestions[k], threshold) for k, values in before.items()
    }


def calibrate(panel, prior, suggestions, checks):
    from .shared import _assess

    trials = []
    for threshold in THRESHOLDS:
        after = mix(prior, suggestions, threshold)
        report = _assess(panel, prior, after, checks)
        gain = sum(s["gained"] for s in report.values())
        lost = sum(s["lost"] for s in report.values())
        pairs = sum(s["pairs_after"] - s["pairs_before"] for s in report.values())
        trials.append((lost, gain, pairs, threshold))
    passing = [(p, g, t) for l, g, p, t in trials if l == 0 and g > 0]
    return max(passing)[-1] if passing else None


def assess_memory(
    record,
    audit,
    protected,
    transfer,
    checks,
    old,
    prior,
    routed,
    prior_guard,
    base_guard,
    extra,
):
    from .shared import _assess, _exact, _reasons
    from .qualification import transfer_outcomes

    t = record["threshold"]
    after = mix(prior, record["audit"], t)
    scores = _assess(audit, prior, after, checks)
    routes = _assess({k: audit[k] for k in routed}, routed, after, checks)
    guards = mix(prior_guard, record["protected"], t)
    cs = dict.fromkeys(protected, _exact)
    protection = _assess(protected, base_guard, guards, cs)
    previous = _assess(protected, prior_guard, guards, cs)
    veto = _reasons(old, scores, routes, protection, record["min_pairs"])
    veto.extend(f"{k}: prior protection" for k, v in previous.items() if v["lost"])
    if t is None:
        veto.append("memory abstained")
    if transfer is not None:
        check = transfer_outcomes(
            transfer,
            extra["before"],
            mix(extra["before"], record["transfer"], t),
            extra["routed"],
            checks,
            old,
        )
        veto.extend(check["reasons"])
    return dict(passed=not veto, reasons=veto, answers=after, controls=guards)


@contextmanager
def open_engram(model, path, *, sha256, parent):
    """Load a qualified fast memory paired with its exact shared parent."""
    from .shared import _manifest, _load

    file = Path(path)
    if file.is_symlink() or not file.is_file() or ledger.digest(file) != sha256:
        raise ValueError("Changed Engram artifact")
    data = json.loads(file.read_bytes())
    directory, key = parent
    meta = _manifest(directory, key)
    if (
        not isinstance(data, dict)
        or set(data)
        != {
            "schema",
            "passed",
            "initial",
            "base",
            "backend",
            "threshold",
            "rows",
            "targets",
        }
        or data.get("schema") != "origami.sequence/1"
        or data.get("passed") is not True
        or data["initial"] != meta["id"]
        or data["base"] != meta["base"]
        or data["backend"] != meta["backend"]
        or model.backend not in ("auto", meta["backend"])
        or data["threshold"] not in THRESHOLDS
    ):
        raise ValueError("Wrong Engram parent or unapproved memory")
    with _open(str(model.path), meta["backend"], meta["settings"]) as net:
        net._runtime_single = True
        _load(net, directory, meta)
        memory = FastMemory(net, data["rows"], data["targets"], lambda: None)
        skills = {r["skill"] for r in memory.rows}
        old = set(meta["skills"])
        if not old <= skills or set(memory.targets) != (skills - old or skills):
            raise ValueError("Unexpected memory scope for this parent")
        active = True

        def ask(prompts):
            if not active:
                raise RuntimeError("Closed Engram session")
            check_prompts(prompts)
            if len(prompts) > 512:
                raise ValueError("Use at most 512 Engram queries per call")
            return combine(
                generate(net, prompts), memory.read(prompts), data["threshold"]
            )

        try:
            yield ask
        finally:
            active = False
