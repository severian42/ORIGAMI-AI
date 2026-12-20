"""External task contracts for supplied-choice reflection. No labels in the model call."""

import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

from .result import AuditResult
from .verify import require
from .view import page

FORMAT = "origami.acceptance/1"
STAGES = ("first_read", "balanced", "calibrated", "edited_native", "proposal", "answer")
COUNTS = ("prefills", "prompt_tokens", "generated_tokens", "edits")
COMPARISONS = (
    ("first_read", "balanced"),
    ("balanced", "calibrated"),
    ("first_read", "edited_native"),
    ("calibrated", "proposal"),
    ("proposal", "answer"),
    ("first_read", "answer"),
    ("calibrated", "answer"),
)


def _text(x, n):
    return isinstance(x, str) and 0 < len(x) <= n and x.strip() == x and "\0" not in x


def _dump(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, ensure_ascii=True, separators=(",", ":")
    )


def _read(path, limit):
    path = Path(path)
    require(
        path.is_file() and path.stat().st_size <= limit,
        "Invalid or oversized JSON file",
    )

    def unique(pairs):
        d = dict(pairs)
        require(len(d) == len(pairs), "Duplicate JSON keys")
        return d

    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique)


def _write(path, obj):
    body = json.dumps(obj, indent=2, allow_nan=False)
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf8"
    ) as f:
        f.write(body + "\n")


def _validate(choices, cases, pairs):
    require(
        isinstance(choices, list)
        and 2 <= len(choices) <= 4
        and all(_text(x, 512) and len(x.splitlines()) == 1 for x in choices)
        and len({x.casefold() for x in choices}) == len(choices),
        "Use 2–4 distinct single-line choices",
    )
    require(isinstance(cases, list) and 2 <= len(cases) <= 256, "Supply 2–256 cases")
    known = {}
    for c in cases:
        require(
            type(c) is dict
            and set(c)
            in (
                {"id", "question", "expected"},
                {"id", "question", "expected", "protected"},
            ),
            "Expected id, question, expected and optional protected",
        )
        key = c["id"]
        require(
            _text(key, 80) and len(key.splitlines()) == 1 and key not in known,
            "Invalid or duplicate case ID",
        )
        require(
            _text(c["question"], 4096)
            and c["question"] not in [x["question"] for x in known.values()],
            "Invalid or duplicate question",
        )
        require(
            c["expected"] is None or c["expected"] in choices,
            "Expected a choice or null for abstention",
        )
        require(
            type(c.get("protected", False)) is bool
            and not (c.get("protected") and c["expected"] is None),
            "Protect a concrete answer",
        )
        known[key] = c
    require(
        isinstance(pairs, list) and 1 <= len(pairs) <= 512,
        "Supply 1–512 relation tests",
    )
    seen = set()
    for pair in pairs:
        require(
            isinstance(pair, list)
            and len(pair) == 3
            and all(isinstance(i, str) for i in pair),
            "Use [change or preserve, left ID, right ID]",
        )
        kind, a, b = pair
        ids = frozenset([a, b])
        require(
            kind in ("change", "preserve")
            and len(ids) == 2
            and ids <= known.keys()
            and ids not in seen,
            "Invalid or duplicate relation",
        )
        x, y = known[a]["expected"], known[b]["expected"]
        require(
            None not in (x, y) and (x == y) == (kind == "preserve"),
            "Relation conflicts with answer keys. Test abstention separately.",
        )
        seen.add(ids)


def _correct(row, stage):
    if row["expected"] is None:
        return stage == "answer" and row["action"] == "abstain"
    return row[stage] == row["expected"]


def _score(spec, results):
    choices = spec["choices"]
    rows = []
    grouped = {}
    k = len(choices)
    require(
        type(results) is list and len(results) == len(spec["cases"]) * k,
        "Incomplete run",
    )
    for case in spec["cases"]:
        group = grouped[case["id"]] = []
        for i in range(k):
            record = results[len(rows)]
            require(
                record["id"] == case["id"]
                and record["question"] == case["question"]
                and type(record["start"]) is int
                and record["start"] == i,
                "Missing, duplicated or reordered presentation",
            )
            r = AuditResult.wrap(AuditResult(**record["reflection"]))
            t = r.trace
            require(
                t["candidates"] == choices[i:] + choices[:i]
                and t["proposed"] is False
                and "scores" in t,
                "Wrong choice rotation",
            )
            require(
                not {"retry", "shuffled", "unfiltered"}.intersection(t),
                "unexpected comparison",
            )
            s = r.inspect()
            require(
                ("review" in t) == bool(s["proposal"] and s["proposal"] != r.draft),
                "Review coverage",
            )
            w = r.work
            require(
                all(type(w[n]) is int and w[n] >= 0 for n in COUNTS)
                and w["generated_tokens"] == 0
                and w["edits"] == int(t["edited"])
                and w["prefills"] == 2 * k + 1 + w["edits"] + 2 * int("review" in t)
                and w["prompt_tokens"] >= w["prefills"]
                and math.isfinite(w["seconds"])
                and w["seconds"] >= 0,
                "Inconsistent decision work",
            )
            row = dict(
                id=case["id"],
                start=i,
                expected=case["expected"],
                protected=case.get("protected", False),
                action=r.action,
                review=t.get("review", {}).get("accepted"),
                order_winners=s["order_winners"],
                work=w,
                **{key: s[key] for key in STAGES},
            )
            row["passed"] = _correct(row, "answer")
            row["harm"] = _correct(row, "first_read") and not row["passed"]
            group.append(row)
            rows.append(row)

    def good(g, stage):
        return all(_correct(x, stage) for x in g)

    def relation(kind, a, b, stage):
        return all(
            x[stage] and y[stage] and (x[stage] == y[stage]) == (kind == "preserve")
            for x, y in zip(grouped[a], grouped[b])
        )

    pairs = []
    for kind, a, b in spec["pairs"]:
        status = {
            s: good(grouped[a], s) and good(grouped[b], s) and relation(kind, a, b, s)
            for s in STAGES
        }
        pairs.append(
            dict(
                kind=kind,
                left=a,
                right=b,
                relation_holds=relation(kind, a, b, "answer"),
                passed=status["answer"],
                stages=status,
            )
        )
    stages = {}
    for stage in STAGES:
        available = [x for x in rows if x[stage] is not None]
        stages[stage] = dict(
            correct=sum(_correct(x, stage) for x in available),
            available=len(available),
            cases=sum(good(g, stage) for g in grouped.values()),
            pairs=sum(x["stages"][stage] for x in pairs),
        )
    changes = []
    for a, b in COMPARISONS:
        subset = [x for x in rows if x[a] is not None and x[b] is not None]
        changes.append(
            dict(
                before=a,
                after=b,
                compared=len(subset),
                changed=sum(x[a] != x[b] for x in subset),
                fixes=sum(not _correct(x, a) and _correct(x, b) for x in subset),
                harms=sum(_correct(x, a) and not _correct(x, b) for x in subset),
            )
        )

    def sensitive(g, s):
        return len({x[s] for x in g}) > 1

    return dict(
        passed=all(x["passed"] for x in rows) and all(x["passed"] for x in pairs),
        presentations=len(rows),
        cases=len(grouped),
        pairs=pairs,
        stages=stages,
        changes=changes,
        sensitive={
            s: [key for key, g in grouped.items() if sensitive(g, s)]
            for s in ("first_read", "answer")
        },
        stable_wrong=[
            key
            for key, g in grouped.items()
            if not sensitive(g, "answer") and g[0]["answer"] and not g[0]["passed"]
        ],
        protected_harms=sum(x["protected"] and x["harm"] for x in rows),
        protected_failures=sum(x["protected"] and not x["passed"] for x in rows),
        abstentions=sum(x["action"] == "abstain" for x in rows),
        expected_abstentions=sum(x["expected"] is None for x in rows),
        missed_abstentions=sum(x["expected"] is None and not x["passed"] for x in rows),
        work={n: sum(x["work"][n] for x in rows) for n in (*COUNTS, "seconds")},
        rows=rows,
    )


class AcceptanceReport:
    """An inspectable scorecard and all original decisions for offline re-scoring."""

    def __init__(self, contract, results, metadata):
        summary = _score(contract, results)
        elapsed = metadata["inference_seconds"]
        require(
            type(elapsed) in (float, int)
            and math.isfinite(elapsed)
            and elapsed >= summary["work"]["seconds"],
            "inference duration",
        )
        self._body = _dump(
            dict(
                format=FORMAT,
                contract=contract,
                results=results,
                metadata=metadata,
                summary=summary,
            )
        )

    def inspect(self):
        return json.loads(self._body)["summary"]

    @property
    def passed(self):
        return self.inspect()["passed"]

    def save(self, path):
        _write(path, json.loads(self._body))
        return Path(path)

    def visualize(self, path=None):
        data = json.loads(self._body)
        del data["results"]
        return page(dict(kind="acceptance", **data), path)


class AcceptanceSuite:
    """Freeze a task contract before any calls. Each case runs in every cyclic start."""

    def __init__(self, *, choices, cases, pairs):
        _validate(choices, cases, pairs)
        self._contract = _dump(dict(choices=choices, cases=cases, pairs=pairs))

    @classmethod
    def load(cls, path):
        spec = _read(path, 8 << 20)
        require(
            isinstance(spec, dict) and set(spec) == {"choices", "cases", "pairs"},
            "Expected choices, cases and pairs",
        )
        return cls(**spec)

    def save(self, path):
        _write(path, json.loads(self._contract))

    @property
    def digest(self):
        return hashlib.sha256(self._contract.encode()).hexdigest()

    def run(self, model):
        from origami import __version__

        start = time.perf_counter()
        spec = json.loads(self._contract)
        opts = spec["choices"]
        results = []
        for case in spec["cases"]:
            for i in range(len(opts)):
                question = case["question"]
                r = model.reflect(question, opts[i:] + opts[:i], review=True)
                results.append(
                    dict(
                        id=case["id"], question=question, start=i, reflection=asdict(r)
                    )
                )
        return AcceptanceReport(
            spec,
            results,
            dict(
                version=__version__,
                model=model.info,
                contract_sha256=self.digest,
                inference_seconds=time.perf_counter() - start,
            ),
        )

    def verify(self, path):
        """Re-score an exact ordered panel against an independently supplied contract."""
        data = _read(path, 128 << 20)
        require(
            data["format"] == FORMAT
            and _dump(data["contract"]) == self._contract
            and data["metadata"]["contract_sha256"] == self.digest,
            "Contract mismatch",
        )
        report = AcceptanceReport(
            json.loads(self._contract), data["results"], data["metadata"]
        )
        require(_dump(data) == report._body, "Acceptance summary mismatch")
        return report
