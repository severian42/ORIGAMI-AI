"""Private, one-scope evidence journal. No pickle, imports or code execution."""

from __future__ import annotations
from collections import Counter
from contextlib import closing, contextmanager
import hashlib
import json
import math
from pathlib import Path
import sqlite3


def name(x):
    if type(x) is not str or not x.strip() or x != x.strip() or len(x) > 160:
        raise ValueError(
            "Use a short nonempty revision, operation or evidence identifier"
        )
    return x


def number(x):
    if type(x) not in (float, int) or not 0 <= x <= 1e15 or not math.isfinite(x):
        raise ValueError("Provide a bounded nonnegative cost")
    return x


def fingerprint(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


class Book:
    """Append-only decisions, scoped to one model, data contract and oracle revision."""

    def __init__(self, path, scope):
        self.path = Path(path).absolute()
        self.scope = name(scope)
        if self.path.is_symlink() or str(path) == ":memory:":
            raise ValueError("Use a private local file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch(mode=0o600, exist_ok=False)
        with closing(self._open()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS events(n INTEGER PRIMARY KEY, body TEXT NOT NULL, digest TEXT UNIQUE NOT NULL)"
            )
            if not db.execute("SELECT 1 FROM events LIMIT 1").fetchone():
                self.append(db, [], dict(kind="origin", scope=self.scope, schema=1))
            self.read(db)

    def _open(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=1)

    def read(self, db):
        history = []
        for n, body, digest in db.execute(
            "SELECT n,body,digest FROM events ORDER BY n"
        ):
            previous = history[-1]["digest"] if history else None
            row = json.loads(body)
            if (
                n != len(history) + 1
                or row.get("previous") != previous
                or row.get("sequence") != n
                or fingerprint(row) != digest
            ):
                raise ValueError("Broken experience history")
            history.append(dict(row, digest=digest))
        if not history or history[0] != dict(
            sequence=1,
            previous=None,
            kind="origin",
            scope=self.scope,
            schema=1,
            digest=history[0]["digest"],
        ):
            raise ValueError("Wrong experience scope or schema")
        return history

    @contextmanager
    def transaction(self, write=False):
        with closing(self._open()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db, self.read(db)

    @staticmethod
    def append(db, history, record):
        data = dict(
            record,
            sequence=len(history) + 1,
            previous=history[-1]["digest"] if history else None,
        )
        digest = fingerprint(data)
        db.execute(
            "INSERT INTO events VALUES (?,?,?)",
            (len(history) + 1, json.dumps(data, allow_nan=False), digest),
        )
        return dict(data, digest=digest)


def live(history):
    """A revoked dependency makes every derived program unavailable."""
    active = {}
    for row in history:
        if row["kind"] == "attempt" and row["status"] == "verified":
            active[row["key"]] = row
        if row["kind"] == "retire":
            for key in row["retired"]:
                active.pop(key, None)
    return active


def summary(history):
    trials = [e for e in history if e["kind"] == "attempt"]
    passed = [e for e in trials if e["status"] == "verified"]
    audited = [e for e in trials if e.get("audit", False)]
    audit_passed = sum(e["status"] == "passed" for e in audited)
    training_tokens = sum(
        e["cost"]["tokens"] for e in trials if not e.get("audit", False)
    )
    totals = {
        k: sum(e["cost"][k] for e in trials)
        for k in (
            "calls",
            "tokens",
            "reads",
            "units",
            "predictions",
            "checks",
            "model_seconds",
            "elapsed",
        )
    }
    # Older journals have logical charges only. Never infer cache use for them.
    totals["legacy_attempts"] = sum("cache_hits" not in e["cost"] for e in trials)
    for field in (
        "candidates",
        "host_reads",
        "host_units",
        "reported_model_calls",
        "prediction_batches",
        "cache_hits",
        "cached_tokens",
        "generated_tokens",
        "prompt_tokens",
        "generated_seconds",
        "unreported_calls",
    ):
        totals[field] = sum(e["cost"].get(field, 0) for e in trials)
    totals["unmetered_calls"] = sum(
        e["cost"].get("unmetered_calls", e["cost"]["calls"]) for e in trials
    )
    totals["model_calls"] = (
        None if totals["unmetered_calls"] else totals["reported_model_calls"]
    )
    totals["unmetered_attempts"] = sum("candidates" not in e["cost"] for e in trials)
    totals["fresh_calls"] = sum(
        e["cost"]["calls"] - e["cost"]["cache_hits"] - e["cost"]["unreported_calls"]
        for e in trials
        if "cache_hits" in e["cost"]
    )
    return dict(
        attempts=len(trials),
        passed=len(passed) + audit_passed,
        audits=len(audited),
        audit_passed=audit_passed,
        blind_attempts=sum(bool(e.get("blind")) for e in audited),
        proposed=sum(e["status"] == "proposed" for e in audited),
        diagnoses=dict(Counter(e["diagnosis"] for e in trials)),
        verified=len(passed),
        active=len(live(history)),
        tokens_per_success=training_tokens / len(passed) if passed else None,
        totals=totals,
        head=history[-1]["digest"] if history else None,
    )


def assess(before, after, *, required, setup, old_cost, new_cost, uses):
    """Advisory comparison on identical paired outcomes. Does not deploy artifacts."""
    if (
        not isinstance(before, dict)
        or not before
        or not isinstance(after, dict)
        or before.keys() != after.keys()
        or type(required) not in (list, tuple, set, frozenset)
        or not required
        or not set(required) <= before.keys()
        or type(uses) is not int
        or uses < 1
    ):
        raise ValueError(
            "Need paired outcomes, required checks and a positive use horizon"
        )
    for k, v in before.items():
        name(k)
        if type(v) is not bool or type(after[k]) is not bool:
            raise ValueError("Checks must return exact booleans")
    lost = sorted(k for k in before if before[k] and not after[k])
    gained = sorted(k for k in before if not before[k] and after[k])
    missing = sorted(k for k in required if not after[k])
    saving = number(uses) * (number(old_cost) - number(new_cost)) - number(setup)
    if lost or missing:
        action = "preserve"
    elif saving <= 0:
        action = "retain_memory"
    else:
        action = "consider_consolidation"
    return dict(
        action=action, lost=lost, gained=gained, missing=missing, net_saving=saving
    )
