"""Private, journal-bound predictions and read-only delayed scoring."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable
import json

from .experience_book import fingerprint, name


@dataclass(frozen=True)
class _Blind:
    """Internal request to export without admission or a truth callback."""

    decode: Callable | None


def _counts(rows):
    n = len(rows)
    correct = sum(r["status"] == "correct" for r in rows)
    wrong = sum(r["status"] == "wrong" for r in rows)
    skipped = sum(r["status"] == "unattempted" for r in rows)
    initial = sum(r["initial_hit"] for r in rows)
    hits = sum(r["candidate_hit"] for r in rows)
    return dict(
        total=n,
        correct=correct,
        wrong=wrong,
        deferred=n - correct - wrong - skipped,
        unattempted=skipped,
        answered=correct + wrong,
        initial_hits=initial,
        candidate_hits=hits,
        recovered_candidates=hits - initial,
        missed_candidates=n - skipped - hits,
        selection_misses=hits - correct,
        accuracy=correct / n,
        answer_rate=(correct + wrong) / n,
        accuracy_when_answered=correct / (correct + wrong) if correct + wrong else None,
        initial_coverage=initial / (n - skipped) if n > skipped else None,
        candidate_coverage=hits / (n - skipped) if n > skipped else None,
    )


def _exact_keys(mapping, ids, description):
    if type(mapping) is not dict or mapping.keys() != ids:
        raise ValueError(f"Provide exactly one {description} per requested string ID")


class ProposalOps:
    """Keep the answer file separate from both the reference and active lessons."""

    def propose(self, rows, *, generate, **options):
        """Predict from unlabeled rows. Keep the returned JSON-compatible bundle private.

        Accepts run's request, policy, decode and budget options. Every attempt is
        audit-only. Store the bundle separately to grade it later in this journal.
        """
        if {"target", "verify", "audit"} & options.keys():
            raise ValueError(
                "Propose on unlabeled rows without target, verify or audit"
            )
        decode = options.get("decode")
        request = _Blind(decode if callable(decode) else None)
        report = self.run(
            rows, generate=generate, audit=True, verify=request, **options
        )
        items = []
        for row in report["results"]:
            candidates = row.pop("_answers")
            selection = row.get("selected")
            items.append(
                dict(
                    id=row["key"],
                    receipt=row["digest"],
                    candidates=candidates,
                    selected=selection,
                    answer=candidates.get(selection),
                    diagnosis=row["diagnosis"],
                    invalid_choices=row.get("invalid_choices", []),
                    expansion=row.get("expansion"),
                    observations=row["observations"],
                    cost=row["cost"],
                )
            )
        batch = dict(
            format="origami.task/1",
            scope=self._book.scope,
            items=items,
            decoder="custom" if callable(decode) else decode,
            unattempted=report["unattempted"],
            stop=report["stop"],
            limit_reached=report["limit_reached"],
            totals=report["totals"],
        )
        with self._book.transaction(True) as (db, history):
            seal = self._book.append(
                db,
                history,
                dict(
                    kind="proposals",
                    size=len(items),
                    batch_hash=fingerprint(batch),
                    reserved=report["reserved"],
                ),
            )
        return dict(batch, seal=seal["digest"])

    def grade(self, batch, targets, *, subgroups=None, verify=None, decode=None):
        """Score a complete sealed batch against {string_id: reference} without learning.

        Optional verify(reference, decoded_candidate) must be a pure checker
        returning 'pass' or a failure code. It grades every generated candidate.
        No model, measurements or database writes occur during scoring.
        """
        from .task_data import _json

        if type(batch) is not dict:
            raise ValueError("Expected a proposal bundle")
        payload = deepcopy(batch)
        seal = payload.pop("seal", None)
        with self._book.transaction() as (_, history):
            index = {event["digest"]: event for event in history}
        receipt = index.get(name(seal))
        if (
            not receipt
            or receipt["kind"] != "proposals"
            or receipt["batch_hash"] != fingerprint(_json(payload))
            or payload.get("scope") != self._book.scope
            or payload.get("format") != "origami.task/1"
        ):
            raise ValueError("Changed proposal bundle or wrong journal")
        if verify is not None and not callable(verify):
            raise ValueError("Supply a callable verifier")
        if payload["decoder"] == "custom":
            if not callable(decode):
                raise ValueError("Supply the original custom decoder")
            parse = decode
        else:
            if decode is not None:
                raise ValueError("Cannot override the sealed decoder")
            parse = json.loads if payload["decoder"] else str

        items = payload["items"]
        ids = {entry["id"] for entry in items} | set(payload["unattempted"])
        _exact_keys(targets, ids, "reference")
        if subgroups is not None:
            _exact_keys(subgroups, ids, "subgroup")
        groups = {
            k: name(subgroups[k]) if subgroups is not None else "all" for k in ids
        }
        if verify is None:
            expected = {k: fingerprint(_json(v)) for k, v in targets.items()}

        def accepted(key, source):
            value = parse(source)
            if verify is None:
                return fingerprint(_json(value)) == expected[key]
            return name(verify(deepcopy(targets[key]), deepcopy(value))) == "pass"

        rows = []
        for item in items:
            key = item["id"]
            record = index[item["receipt"]]
            expanded = record.get("expansion", {})
            initial = expanded.get("initial", record["choices"])
            hits = {
                label for label, src in item["candidates"].items() if accepted(key, src)
            }
            selected = item["selected"]
            status = (
                "deferred"
                if selected is None
                else ("correct" if selected in hits else "wrong")
            )
            rows.append(
                dict(
                    id=key,
                    subgroup=groups[key],
                    status=status,
                    initial_hit=bool(hits.intersection(initial)),
                    candidate_hit=bool(hits),
                    expansion=expanded.get("trigger"),
                    diagnosis=record["diagnosis"],
                )
            )
        for key in payload["unattempted"]:
            rows.append(
                dict(
                    id=key,
                    subgroup=groups[key],
                    status="unattempted",
                    initial_hit=False,
                    candidate_hit=False,
                    expansion=None,
                    diagnosis=payload["stop"],
                )
            )
        buckets = {}
        for row in rows:
            buckets.setdefault(row["subgroup"], []).append(row)
        by_group = {k: _counts(v) for k, v in buckets.items()}
        return dict(
            **_counts(rows),
            results=rows,
            by_group=by_group,
            blind_spots=[
                k for k, v in by_group.items() if v["candidate_coverage"] == 0
            ],
            initial_blind_spots=[
                k for k, v in by_group.items() if v["initial_coverage"] == 0
            ],
            zero_correct=[k for k, v in by_group.items() if v["correct"] == 0],
            totals=payload["totals"],
            seal=seal,
            stop=payload["stop"],
            limit_reached=payload["limit_reached"],
        )
