"""Record adapters for the same journal used by single-task decisions."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping
from copy import deepcopy
from itertools import islice
from os import PathLike
from pathlib import Path

from .experience_book import fingerprint, name, summary
from .task_generation import local_generator, _Ranked
from .task_proposals import ProposalOps, _Blind


def _records(source):
    if isinstance(source, (str, PathLike)):
        path = Path(source)
        if path.suffix.lower() not in (".csv", ".jsonl", ".ndjson"):
            raise ValueError("Use a local CSV, JSONL or an iterable of mappings")
        with path.open(encoding="utf-8-sig", newline="") as f:
            if path.suffix.lower() == ".csv":
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                if not fields or len(fields) != len(set(fields)) or not all(fields):
                    raise ValueError("CSV columns must be present and unique")
                for row in reader:
                    if None in row or None in row.values():
                        raise ValueError("Ragged CSV row")
                    yield row
            else:
                for line in f:
                    if line.strip():
                        yield json.loads(line, object_pairs_hook=_object)
    elif isinstance(source, Mapping):
        raise ValueError("Select a dataset split or pass a list of rows")
    else:
        yield from source


def _object(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return record


def _parse_json(text, *, fenced):
    """Accept only one entire JSON answer. Do not extract fragments from prose."""
    if fenced:
        match = re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text.strip(), re.DOTALL
        )
        if match:
            text = match.group(1)
    value = json.loads(text, object_pairs_hook=_object)
    fingerprint(value)  # Also reject infinities including overflowed exponents.
    return value


def _identifier(value):
    return name(str(value) if type(value) is int else value)


def _json(value):
    # Compare structured values exactly. Reject tuples, non-string keys and NaNs.
    if type(value) is list:
        for x in value:
            _json(x)
    elif type(value) is dict and all(type(k) is str for k in value):
        for x in value.values():
            _json(x)
    elif value is not None and type(value) not in (bool, int, float, str):
        raise ValueError("Use JSON target values or supply verify")
    return value


def _positive(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Use a nonnegative integer allowance or None")
    return value


def _batch(rows, limit, key, evidence, request, target, group, *, blind=False):
    fields = (request,) if isinstance(request, str) else request
    if (
        type(fields) not in (list, tuple)
        or not fields
        or not all(isinstance(x, str) for x in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("Select distinct input columns")
    columns = [key, *fields]
    for col in [*columns, target, evidence, group]:
        if col is not None:
            name(col)
    if (
        target is not None and target in (*columns, evidence, group)
    ) or evidence in fields:
        raise ValueError("Keep targets and evidence identities out of model inputs")
    ids = set()
    reviews = set()
    result = []
    for i, row in enumerate(islice(_records(rows), limit), 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"Expected a mapping at row {i}")
        try:
            rid = _identifier(row[key]) if key is not None else None
            x = (
                row[request]
                if isinstance(request, str)
                else {k: row[k] for k in fields}
            )
            if rid is None:
                rid = "input-" + fingerprint(_json(x))
            review = rid if evidence is None else _identifier(row[evidence])
            cohort = rid if group is None else _identifier(row[group])
            label = None if target is None else fingerprint(_json(row[target]))
        except KeyError as exc:
            raise ValueError(f"Missing column on row {i}: {exc}") from exc
        if rid in ids or review in reviews:
            raise ValueError(f"Repeated revision or evidence identity at row {i}")
        ids.add(rid)
        reviews.add(review)
        # Snapshot before advancing a potentially buffer-reusing iterator.
        # Only custom verification needs the full row. The request may alias
        # this private snapshot, so every callback gets its own working copy.
        try:
            request_data, reference = deepcopy(
                (x, dict(row) if target is None and not blind else None)
            )
        except Exception as exc:
            raise ValueError(
                f"Cannot copy task data at row {i}. Use plain data or immutable IDs."
            ) from exc
        result.append((rid, review, request_data, label, reference, cohort))
    if not result:
        raise ValueError("No records to process")
    return result


def check_split(history, key, group, audit):
    """Burn exposed IDs, including failed attempts and withdrawn parents."""
    for old in history:
        if old["kind"] == "proposals" and not audit:
            # The caller may already have obtained labels for a stopped batch.
            if key in old["reserved"] or group in old["reserved"].values():
                raise ValueError("Cannot practice on a reserved audit ID or group")
        if old["kind"] != "attempt":
            continue
        if key == old["key"] and (
            old.get("audit", False) or audit or old["status"] == "verified"
        ):
            raise ValueError("Use a new contract version")
        if old.get("audit", False) != audit and group == old.get("group", old["key"]):
            raise ValueError("A group cannot cross practice and audit")


def _options(values, *, allow_empty=False):
    if (
        type(values) not in (tuple, list)
        or len(values) > 8
        or (not allow_empty and not values)
        or any(len(name(v)) > 128 for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(
            "Supply distinct interpretation names of up to 128 characters, at most eight total"
        )
    return tuple(values)


class RecordOps(ProposalOps):
    """Dataset operations shared by generic and coding sessions."""

    generator = staticmethod(local_generator)

    @staticmethod
    def ranked(rank, *, split):
        """Adapt one rank(input, remaining) -> Draft per row to multiple candidates.

        split(text) returns a dictionary from choice names to candidate strings.
        No sharing across rows. The original generation receipt is charged once.
        """
        return _Ranked(rank, split)

    def run(
        self,
        rows,
        *,
        generate,
        target=None,
        verify=None,
        request="input",
        key="id",
        evidence=None,
        group=None,
        audit=False,
        decode=None,
        choices=("answer",),
        expand=None,
        known=None,
        family=None,
        probes=None,
        predict=None,
        observe=None,
        policy="learned",
        max_reads=1,
        budget=64,
        token_limit=2048,
        limit=128,
        total_tokens=None,
        total_units=None,
    ):
        """Process a bounded slice of CSV, JSONL or iterable records in order.

        generate(input, choice, remaining) returns Draft. Only the selected input
        fields go to generation, prediction or observation. Each invocation gets
        a fresh deep copy. A custom verifier gets the row as it was read, even
        if a candidate edits its inputs in place. Use either a trusted
        target column or verify(row, decoded_output) returning the literal 'pass'.
        expand supplies a finite set of rivals or expand(input, shortlist).
        Each attempted row commits separately. No prompts are silently retained.
        """
        if type(limit) is not int or not 1 <= limit <= 4096:
            raise ValueError("Choose a slice of 1 to 4096 records")
        if (
            (target is None) == (verify is None)
            or target is not None
            and type(target) is not str
        ):
            raise ValueError("Use exactly one of target column or verify callback")
        blind = isinstance(verify, _Blind)
        if blind and not audit:
            raise ValueError("Blind predictions require audit isolation")
        json_mode = decode if type(decode) is str else None
        if json_mode is not None:
            if json_mode not in ("json", "json_fenced"):
                raise ValueError("Choose json, json_fenced or a decoder function")

            decode = json.loads  # solve checks and canonicalizes before use

        if not callable(generate) or any(
            x is not None and not callable(x)
            for x in (None if blind else verify, decode, predict, observe, known)
        ):
            raise ValueError("Invalid task callback")
        if key is not None and type(key) is not str:
            raise ValueError("Select a key column")
        for value in (total_tokens, total_units, token_limit, budget):
            _positive(value)
        if token_limit is None or budget is None:
            raise ValueError("Per-decision limits are required")
        if type(audit) is not bool:
            raise ValueError("Use a boolean audit flag")
        batch = _batch(rows, limit, key, evidence, request, target, group, blind=blind)
        history = self.history()
        used = {row["evidence"] for row in history if "evidence" in row}
        admitted = {row["key"] for row in history if row.get("status") == "verified"}
        if any(k in admitted or rev in used for k, rev, *_ in batch):
            raise ValueError("Use new revision and evidence identities")
        plan = []
        for k, _, _, _, _, cohort in batch:
            check_split(history, k, cohort, audit)
        for k, rev, x, label, row, cohort in batch:
            options = choices(deepcopy(x)) if callable(choices) else choices
            shortlist = _options(options, allow_empty=expand is not None)
            hint = None if known is None else known(deepcopy(x))
            if hint is not None and hint not in shortlist:
                raise ValueError("Metadata selected an unknown interpretation")
            extra = ()
            if expand is not None:
                if hint is not None or policy == "first":
                    raise ValueError("Expansion needs evidence-based selection")
                rivals = expand(deepcopy(x), shortlist) if callable(expand) else expand
                extra = tuple(
                    v for v in _options(rivals, allow_empty=True) if v not in shortlist
                )
            combined = _options(shortlist + extra)
            if (
                len(combined) > 1
                and hint is None
                and policy != "first"
                and (predict is None or observe is None or not probes)
            ):
                raise ValueError(
                    "Competing interpretations need probes, predict and observe"
                )
            plan.append((k, rev, x, label, row, combined, hint, cohort, extra))
        tokens, units = total_tokens, total_units
        records = []
        stop = None
        parse = decode if decode is not None else str
        for k, rev, x, label, row, options, hint, cohort, extra in plan:
            if tokens == 0:
                stop = "total_tokens"
                break

            def check(answer):
                value = parse(answer)
                if verify is not None:
                    return verify(row, value)
                return (
                    "pass" if fingerprint(_json(value)) == label else "target_mismatch"
                )

            result = self.solve(
                k,
                options,
                draft=lambda choice, left: generate(deepcopy(x), choice, left),
                verify=verify if blind else check,
                rivals=extra,
                split=generate.split if isinstance(generate, _Ranked) else None,
                evidence=rev,
                audit=audit,
                json_mode=json_mode,
                group=cohort,
                known=hint,
                policy=policy,
                family=family,
                probes=probes,
                predict=lambda s, qs: predict(deepcopy(x), parse(s), qs),
                observe=lambda q: observe(deepcopy(x), q),
                token_limit=token_limit if tokens is None else min(tokens, token_limit),
                budget=budget if units is None else min(units, budget),
                max_reads=max_reads,
            )
            records.append(result)
            cost = result["cost"]
            if result["diagnosis"] == "host_overrun" or (
                units is not None and cost["unreported_calls"]
            ):
                stop = "unreliable_usage"
                break
            if units is not None:
                units -= cost["units"]
            if tokens is not None:
                tokens = max(0, tokens - cost["tokens"])
                if cost["unreported_calls"] or result["diagnosis"] == "token_overrun":
                    stop = "unreliable_usage"
                    break
        stats = summary(records)
        result = dict(
            results=records,
            attempts=len(records),
            verified=stats["verified"],
            passed=stats["passed"],
            diagnoses=stats["diagnoses"],
            audit=audit,
            totals=stats["totals"],
            unattempted=[r[0] for r in plan[len(records) :]],
            limit_reached=len(plan) == limit,
            stop=stop,
            ok=bool(records) and stop is None and stats["passed"] == len(plan),
        )

        if blind:
            result["reserved"] = {r[0]: r[7] for r in plan[len(records) :]}
        return result

    def training_rows(self, prompts, *, pairs=None, skill=None):
        """Explicit opt-in teaching rows. Never assign qualification or protected cases."""
        if skill is not None:
            from .job import _name

            if not _name(skill) or pairs is None:
                raise ValueError(
                    "EvolveJob needs a portable skill name and paired examples"
                )
        lessons = self.lessons(prompts)
        groups = {}
        if pairs is not None:
            if type(pairs) is not dict or pairs.keys() != prompts.keys():
                raise ValueError("Provide one pair identifier per teaching key")
            for k in prompts:
                v = pairs[k]
                if len(name(v)) > 100:
                    raise ValueError("Pair identifier too long")
                groups.setdefault(v, []).append(k)
            if any(len(keys) != 2 for keys in groups.values()):
                raise ValueError("Every teaching pair must have two rows")
            history = self.history()
            taken = {e.get("group", e["key"]) for e in history if e.get("audit")}
            for entry in history:
                if entry["kind"] == "proposals":
                    taken.update(entry["reserved"].values())
            if taken.intersection(groups):
                raise ValueError("Teaching group already used for audit")
        if any(len(r["response"]) > 32768 for r in lessons):
            raise ValueError("Answer exceeds the training row size limit")
        by_key = {r["id"]: r["response"].strip() for r in lessons}
        if any(by_key[a] == by_key[b] for a, b in groups.values()):
            raise ValueError("Paired answers must differ")
        out = []
        if skill is not None:
            # EvolveJob.from_rows expects adjacent pairs. Preserve the first
            # requested occurrence of each group even with shuffled records.
            lookup = {item["id"]: item for item in lessons}
            for pair, keys in groups.items():
                for key in keys:
                    item = lookup[key]
                    out.append(
                        dict(
                            skill=skill,
                            role="teach",
                            group=pair,
                            prompt=item["prompt"],
                            answer=item["response"],
                        )
                    )
            return out
        for item in lessons:
            row = dict(prompt=item["prompt"], answer=item["response"])
            if pairs is not None:
                row["pair"] = pairs[item["id"]]
            out.append(row)
        return out
