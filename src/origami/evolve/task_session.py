"""Bounded learning from independently verified outputs. The application owns generation, execution and truth."""

from __future__ import annotations
from dataclasses import dataclass
import json
from time import perf_counter
from .experience_book import Book, assess, fingerprint, live, name, number, summary
from .investigator import Investigator, _pack
from .task_data import RecordOps, check_split, _parse_json
from .task_proposals import _Blind


@dataclass(frozen=True)
class Draft:
    """One answer or ranking. Include costs even when text is empty.

    Declare model_calls for custom generators, zero for deterministic logic.
    host_reads and host_units are additional observations paid for by the host.
    """

    source: str
    tokens: int
    seconds: float = 0.0
    prompt_tokens: int = 0
    cached: bool = False
    truncated: bool = False
    model_calls: int | None = None
    host_reads: int = 0
    host_units: int = 0


def _source(text):
    if type(text) is not str or len(text.encode()) > 65536:
        raise ValueError("Expected at most 64 KiB of source")
    return text if text.strip() else ""


class TaskSession(RecordOps):
    """Observe a stream of contracts, store checked text and reuse verified evidence.

    A key is a unique immutable contract revision. The scope must distinguish model,
    task and verifier revisions. Supply only trusted, bounded host callbacks.
    """

    def __init__(self, path, *, scope):
        self._book = Book(path, scope)
        self._busy = False

    def recall(self, key):
        """Return inert verified text or None. Retired parents invalidate descendants."""
        with self._book.transaction() as (_, events):
            return live(events).get(name(key), {}).get("source")

    def history(self):
        """Local private records, including rejected attempts. Do not serve these."""
        with self._book.transaction() as (_, events):
            return events[1:]

    def progress(self):
        """Charge failed attempts too. These counts alone cannot prove transfer."""
        with self._book.transaction() as (_, events):
            return summary(events)

    @staticmethod
    def diagnose(expected, rival, observed):
        """Distinguish a rival rule from an error shared by both interpretations."""
        from .coding_review import diagnose

        return diagnose(expected, rival, observed)

    def workbench(self, path):
        """Write a local, source-free HTML view of the history to a fresh path."""
        from .coding_review import render

        with self._book.transaction() as (_, rows):
            return render(path, rows)

    def lessons(self, requests):
        """Join explicit training prompts to active revisions for a shadow trainer.

        Callers must keep the task IDs, prompts and equivalent groups off every
        independent exam. This does not grant automatic deployment.
        """
        if type(requests) is not dict or not requests:
            raise ValueError("Provide a mapping of training keys to requests")
        with self._book.transaction() as (_, events):
            active = live(events)
            rows = []
            seen = set()
            for k, prompt in requests.items():
                item = active.get(name(k))
                if item is None:
                    raise KeyError(k)
                if (
                    type(prompt) is not str
                    or not prompt.strip()
                    or len(prompt) > 16384
                    or prompt.strip() in seen
                ):
                    raise ValueError(
                        "Training requests must be distinct nonempty strings"
                    )
                seen.add(prompt.strip())
                rows.append(
                    dict(
                        id=k,
                        prompt=prompt,
                        response=item["source"],
                        receipt=item["digest"],
                    )
                )
            return rows

    def replay(self, check, *, required=None):
        """Read-only audit of all active versions. Caller supplies independent checks."""
        with self._book.transaction() as (_, events):
            data = live(events)
            head = events[-1]["digest"]
        expected = set(data)
        if required is not None:
            if not isinstance(required, (tuple, list, set, frozenset)) or not required:
                raise ValueError("Provide the complete nonempty set of expected keys")
            expected = {name(k) for k in required}
            if len(expected) != len(required):
                raise ValueError("Duplicate expected key")
        missing = sorted(expected - data.keys())
        unexpected = sorted(data.keys() - expected)
        results = {}
        for key, row in data.items():
            try:
                results[key] = name(check(key, row["source"]))
            except Exception:
                results[key] = "checker_error"
        if head != self.progress()["head"]:
            raise RuntimeError("History changed during replay")
        return dict(
            head=head,
            results=results,
            missing=missing,
            unexpected=unexpected,
            ok=bool(results)
            and not missing
            and not unexpected
            and all(s == "pass" for s in results.values()),
        )

    def retire(self, key, *, reason):
        """Withdraw this version, derived artifacts and their learned probe preferences."""
        if self._busy:
            raise RuntimeError("Operation in progress")
        with self._book.transaction(True) as (db, history):
            active = live(history)
            if name(key) not in active:
                raise KeyError(key)
            retired = {key}
            for child, entry in active.items():
                if retired.intersection(entry["parents"]):
                    retired.add(child)
            return self._book.append(
                db,
                history,
                dict(kind="retire", retired=sorted(retired), reason=name(reason)),
            )

    def assess(
        self, before, after, *, required, setup, old_cost, new_cost, uses, evidence
    ):
        """Record paired gains, regressions and break-even at a supplied horizon."""
        if self._busy:
            raise RuntimeError("Operation in progress")
        result = assess(
            before,
            after,
            required=required,
            setup=setup,
            old_cost=old_cost,
            new_cost=new_cost,
            uses=uses,
        )
        with self._book.transaction(True) as (db, history):
            return self._book.append(
                db,
                history,
                dict(
                    kind="assessment",
                    evidence=name(evidence),
                    checks=fingerprint([before, after]),
                    required=sorted(required),
                    uses=uses,
                    setup=setup,
                    old_cost=old_cost,
                    new_cost=new_cost,
                    **result,
                ),
            )

    def solve(
        self,
        key,
        choices,
        *,
        draft,
        verify,
        evidence,
        family=None,
        probes=None,
        predict=None,
        observe=None,
        parts=None,
        compose=None,
        policy="learned",
        known=None,
        equivalent=False,
        budget=64,
        token_limit=2048,
        max_reads=1,
        audit=False,
        group=None,
        json_mode=None,
        rivals=(),
        split=None,
    ):
        """One decision with bounded live observations and one independent review.

        draft(choice, remaining_tokens) returns Draft. compose(choice, sources) returns
        inert source. predict(source, keys) returns a list of predictions in key order.
        observe(probe) returns independent evidence. verify(source) must return the
        literal string 'pass' or a short failure code. Truth and timeouts are external.
        """
        if self._busy:
            raise RuntimeError("Reentrant attempt")
        key, evidence = name(key), name(evidence)
        group = key if group is None else name(group)
        if json_mode not in (None, "json", "json_fenced"):
            raise ValueError("Choose json or json_fenced")
        if type(audit) is not bool:
            raise ValueError("Use a boolean audit flag")
        if type(choices) not in (tuple, list) or not 1 <= len(choices) <= 8:
            raise ValueError("Supply one to eight distinct choices")
        labels = tuple(name(x) for x in choices)
        if len(set(labels)) != len(labels) or (
            known is not None and known not in labels
        ):
            raise ValueError("Duplicate or unknown choice")
        if type(equivalent) is not bool or policy not in (
            "learned",
            "adaptive",
            "fixed",
            "first",
        ):
            raise ValueError("Invalid policy or equivalence certificate")
        blind = isinstance(verify, _Blind)
        if blind and not audit:
            raise ValueError("Blind predictions require audit isolation")
        if split is not None and (not callable(split) or parts or compose is not None):
            raise ValueError("Use a callable ranked splitter without composition")
        if type(rivals) not in (list, tuple):
            raise ValueError("Supply rival labels as a sequence")
        rivals = tuple(name(v) for v in rivals)
        if rivals and (
            len(set(rivals)) != len(rivals)
            or not set(rivals) <= set(labels)
            or known is not None
            or policy == "first"
            or equivalent
        ):
            raise ValueError(
                "Rivals must be distinct choices for evidence-based selection"
            )
        family = name(family) if family is not None else key
        if (
            type(max_reads) is not int
            or not 0 <= max_reads <= 128
            or type(token_limit) is not int
            or not 0 <= token_limit <= 1000000
            or type(budget) is not int
            or not 0 <= budget <= 10**9
        ):
            raise ValueError("Invalid budget")
        pool = {} if probes is None else dict(probes)
        if len(pool) > 128:
            raise ValueError("Too many probes")
        for k, v in pool.items():
            name(k)
            if type(v) is not int or not 1 <= v <= 10**9:
                raise ValueError("Invalid probe cost")
        plans = {}
        for label, items in (parts or {}).items():
            if (
                label not in labels
                or type(items) not in (tuple, list)
                or not 1 <= len(items) <= 16
            ):
                raise ValueError("Invalid dependency plan")
            plans[label] = tuple(name(x) for x in items)
        if any(len(q) > 128 for q in pool) or any(len(label) > 128 for label in labels):
            raise ValueError(
                "Investigation labels and questions must fit 128 characters"
            )
        start = perf_counter()
        self._busy = True
        try:
            with self._book.transaction(True) as (db, history):
                active = live(history)
                check_split(history, key, group, audit)
                if any(r.get("evidence") == evidence for r in history):
                    raise ValueError("Evidence identity already used")
                cost = dict(
                    tokens=0,
                    calls=0,
                    model_seconds=0.0,
                    reads=0,
                    units=0,
                    predictions=0,
                    checks=0,
                    prediction_batches=0,
                    cache_hits=0,
                    cached_tokens=0,
                    generated_tokens=0,
                    prompt_tokens=0,
                    generated_seconds=0.0,
                    unreported_calls=0,
                    reported_model_calls=0,
                    unmetered_calls=0,
                    host_reads=0,
                    host_units=0,
                )
                record = dict(
                    kind="attempt",
                    group=group,
                    json_mode=json_mode,
                    audit=audit,
                    key=key,
                    choices=list(labels),
                    family=family,
                    policy=policy,
                    known=known,
                    equivalent=equivalent,
                    evidence=evidence,
                    parents=[],
                    budget=budget,
                    token_limit=token_limit,
                    cost=cost,
                    proposals=[],
                    observation=None,
                    observations=[],
                    max_reads=max_reads,
                )

                candidates = {}
                if rivals:
                    record["expansion"] = {
                        "initial": [k for k in labels if k not in rivals],
                        "rivals": list(rivals),
                        "trigger": "pending",
                    }

                def finish(status, reason):
                    cost["elapsed"] = perf_counter() - start
                    cost["candidates"] = len(candidates)
                    cost["unmetered_calls"] += cost["unreported_calls"]
                    cost["model_calls"] = (
                        None
                        if cost["unmetered_calls"]
                        else cost["reported_model_calls"]
                    )
                    if blind:
                        record["blind"] = True
                    entry = self._book.append(
                        db, history, dict(record, status=status, diagnosis=reason)
                    )
                    if blind:
                        # Only the caller's explicit export contains answer text.
                        entry["_answers"] = {
                            k: src for k, (src, _) in candidates.items()
                        }
                    return entry

                selected = (
                    [known]
                    if known is not None
                    else (labels[:1] if policy == "first" or equivalent else labels)
                )
                if len(selected) > 1:
                    record["survivors"] = list(selected)
                    if not max_reads:
                        record["investigation"] = "read_limit"
                        return finish("deferred", "read_limit")
                    if not any(price <= budget for price in pool.values()):
                        record["investigation"] = "no_affordable_evidence"
                        return finish("deferred", "no_affordable_evidence")
                phase = "generation"
                try:
                    ranked = None
                    for label in selected:
                        required = plans.get(label, ())
                        reused = bool(required and all(k in active for k in required))
                        if reused:
                            route = "composition"
                            phase = "composition"
                            src = _source(
                                compose(
                                    label, tuple(active[k]["source"] for k in required)
                                )
                            )
                        elif ranked is not None:
                            route = "ranked"
                            src = ranked[label]
                        else:
                            phase = "generation"
                            remaining = token_limit - cost["tokens"]
                            if not remaining:
                                return finish("deferred", "tokens_exhausted")
                            cost["calls"] += 1
                            cost["unreported_calls"] += 1
                            answer = draft(label, remaining)
                            if (
                                not isinstance(answer, Draft)
                                or type(answer.tokens) is not int
                                or answer.tokens < 0
                                or type(answer.prompt_tokens) is not int
                                or answer.prompt_tokens < 0
                                or type(answer.cached) is not bool
                                or type(answer.truncated) is not bool
                            ):
                                raise ValueError("Invalid generation receipt")
                            tokens = number(answer.tokens)
                            seconds = number(answer.seconds)
                            inputs = number(answer.prompt_tokens)
                            _charge_external(answer, cost)
                            cost["unreported_calls"] -= 1
                            cost["tokens"] += tokens
                            cost["model_seconds"] += seconds
                            if answer.cached:
                                cost["cache_hits"] += 1
                                cost["cached_tokens"] += tokens
                            else:
                                cost["generated_tokens"] += tokens
                                cost["generated_seconds"] += seconds
                                cost["prompt_tokens"] += inputs
                            if cost["reads"] > max_reads or cost["units"] > budget:
                                return finish("deferred", "host_overrun")
                            if answer.tokens > remaining:
                                return finish("deferred", "token_overrun")
                            if answer.truncated:
                                record["incomplete_choice"] = label
                                return finish("deferred", "truncated")
                            src = _source(answer.source)
                            route = "cache" if answer.cached else "generation"
                            if split is not None:
                                route = "ranked"
                                phase = "ranking"
                                record["ranking"] = dict(
                                    source_hash=fingerprint(src), cached=answer.cached
                                )
                                ranked = _split_rank(src, split, selected)
                                src = ranked[label]
                        record["proposals"].append(
                            dict(
                                choice=label,
                                source_hash=fingerprint(src),
                                route=route,
                                parts=list(required) if reused else [],
                            )
                        )
                        if src and blind and verify.decode is not None:
                            # Validate without retaining a mutable user object. A
                            # malformed draft must not poison later batch grading.
                            phase = "decoding"
                            try:
                                verify.decode(src)
                            except ValueError:
                                record.setdefault("invalid_choices", []).append(label)
                                if ranked is None:
                                    return finish("deferred", "invalid_output")
                                continue
                        if src and json_mode:
                            phase = "decoding"
                            try:
                                value = _parse_json(
                                    src, fenced=json_mode == "json_fenced"
                                )
                                canonical = _source(
                                    json.dumps(
                                        value,
                                        ensure_ascii=False,
                                        sort_keys=True,
                                        allow_nan=False,
                                        separators=(",", ":"),
                                    )
                                )
                            except (ValueError, RecursionError):
                                if ranked is None:
                                    return finish("deferred", "invalid_json")
                                # All ranked texts are already paid for. Measure
                                # coverage without selecting a partial ranking.
                                record.setdefault("invalid_choices", []).append(label)
                                continue
                            record["proposals"][-1]["normalized"] = src != canonical
                            src = canonical
                        if src:
                            candidates[label] = (src, required if reused else ())
                    if record.get("invalid_choices"):
                        reason = "invalid_json" if json_mode else "invalid_output"
                        return finish("deferred", reason)
                    if not candidates:
                        return finish("deferred", "no_program")
                    if rivals and len(candidates) != len(selected):
                        return finish("deferred", "incomplete_candidates")
                    if rivals and len(candidates) == 1:
                        record["expansion"]["trigger"] = "empty_shortlist"
                    winner = next(iter(candidates))
                    if len(candidates) > 1:
                        if cost["reads"] >= max_reads:
                            record["investigation"] = "read_limit"
                            return finish("deferred", "read_limit")
                        phase = "investigation"
                        answer = _resolve(
                            candidates,
                            active,
                            pool,
                            family,
                            policy,
                            budget,
                            predict,
                            observe,
                            record,
                        )
                        if answer is None:
                            return finish("deferred", record["investigation"])
                        winner = answer
                    src, parents = candidates[winner]
                    record.update(
                        selected=winner, parents=list(parents), survivors=[winner]
                    )
                    if blind:
                        return finish("proposed", "awaiting_reference")
                    phase = "verification"
                    cost["checks"] += 1
                    status = name(verify(src))
                    if status != "pass":
                        return finish("blocked", "verification/" + status)
                except Exception as exc:
                    record["error"] = type(exc).__name__
                    return finish("deferred", phase + "_error")
                if audit:
                    return finish("passed", "audit_only")
                record["source"] = src
                return finish("verified", "checked")
        finally:
            self._busy = False


def _charge_external(answer, cost):
    """Include declared out-of-band observations in the same spending limits."""
    calls = answer.model_calls
    reads, units = answer.host_reads, answer.host_units
    if (
        any(type(x) is not int or not 0 <= x <= 10**9 for x in (reads, units))
        or bool(reads) != bool(units)
        or units < reads
        or (calls is not None and (type(calls) is not int or not 0 <= calls <= 10**9))
        or (answer.cached and calls)
    ):
        raise ValueError("Invalid physical usage")
    cost["reported_model_calls"] += calls or 0
    cost["unmetered_calls"] += int(calls is None and not answer.cached)
    cost["host_reads"] += reads
    cost["host_units"] += units
    cost["reads"] += reads
    cost["units"] += units


def _split_rank(text, split, selected):
    if not text:
        raise ValueError("Empty ranking")
    result = split(text)
    if type(result) is not dict or not 1 <= len(result) <= 8:
        raise ValueError("Expected a small dictionary of ranked drafts")
    rows = {name(label): _source(value) for label, value in result.items()}
    if any(not rows.get(label) for label in selected):
        raise ValueError("Incomplete ranking")
    return rows


def _snapshot(value):
    """Freeze only supported evidence. Never ask a callback object to copy itself."""
    encoded = _pack(value)
    return json.loads(encoded) if type(value) is list else value


def _resolve(
    candidates, active, pool, family, policy, budget, predict, observe, record
):
    cost = record["cost"]
    available = budget - cost["units"]
    allowed = [k for k, v in pool.items() if v <= available]
    if not allowed:
        record["investigation"] = "no_affordable_evidence"
        return None
    tried = []
    if policy == "learned":
        for prior in reversed(list(active.values())):
            p = prior.get("observation")
            if (
                prior["family"] == family
                and p
                and p["key"] in allowed
                and p["key"] not in tried
            ):
                tried.append(p["key"])
                if len(tried) == 2:
                    break
    if policy == "fixed":
        batches = [allowed[:1]]
    else:
        # Do not spend an expensive remembered read before testing cheaper
        # alternatives. Equal-price history can still save prediction work.
        first = [k for k in tried if pool[k] == min(pool[q] for q in allowed)]
        batches = [first, [k for k in allowed if k not in first]]
    table = {k: {} for k in candidates}
    expansion = record.get("expansion")
    initial = expansion["initial"] if expansion else list(candidates)

    def forecast(labels, keys):
        for label in labels:
            missing = tuple(k for k in keys if k not in table[label])
            if not missing:
                continue
            cost["predictions"] += len(missing)
            cost["prediction_batches"] += 1
            values = predict(candidates[label][0], missing)
            if type(values) is not list or len(values) != len(missing):
                raise ValueError("Prediction length mismatch")
            # Validate and detach every cell before calling the next predictor.
            table[label].update((k, _snapshot(v)) for k, v in zip(missing, values))

    # A cheap question that separates the shortlist can still give a false
    # unique match. Test withheld rivals before spending an observation.
    if expansion:

        def replan():
            if len(initial) < 2:
                expansion["trigger"] = (
                    "empty_shortlist" if not initial else "single_candidate"
                )
                return True
            for keys in batches:
                forecast(initial, keys)
                prices = {k: pool[k] for k in table[initial[0]]}
                if not prices:
                    continue
                test = Investigator(
                    {k: table[k] for k in initial},
                    costs=prices,
                    budget=available,
                    max_queries=1,
                )
                proposed = test.ask()
                if proposed and proposed.worst_remaining == 1:
                    key = proposed.key
                    expansion["provisional_question"] = key
                    forecast(expansion["rivals"], [key])
                    groups = {}
                    for label in candidates:
                        groups.setdefault(_pack(table[label][key]), []).append(label)
                    collisions = [g for g in groups.values() if len(g) > 1]
                    expansion["collisions"] = collisions
                    expansion["trigger"] = "collision" if collisions else "covered"
                    return bool(collisions)
            expansion["trigger"] = "insufficient_split"
            return True

        if replan():
            # Reconsider every allowed measurement, including finer ones.
            batches = [allowed[:1] if policy == "fixed" else allowed]
        else:
            batches = [[expansion["provisional_question"]]]

    visible = []
    for keys in batches:
        if not keys:
            continue
        forecast(candidates, keys)
        visible.extend(keys)
        prices = {k: pool[k] for k in visible}
        profiles = {
            label: {k: values[k] for k in visible} for label, values in table.items()
        }
        test = Investigator(profiles, costs=prices, budget=10**12, max_queries=128)
        q = test.ask()
        if (
            not q
            or q.worst_remaining != 1
            and len(prices) < len(allowed)
            and policy != "fixed"
        ):
            continue
        while test.rule is None:
            record["survivors"] = list(test.survivors)
            if not test.survivors:
                record["investigation"] = "contradiction"
                return None
            q = test.ask()
            if q is None:
                record["investigation"] = "indistinguishable"
                return None
            available = budget - cost["units"]
            if q.cost > available:
                # The cheapest complete split may no longer fit. A smaller
                # question can still identify the actual branch.
                q = test.affordable(available)
            if q is None or cost["reads"] >= record["max_reads"]:
                candidate = q or test.ask()
                record["next_question"] = dict(key=candidate.key, cost=candidate.cost)
                record["investigation"] = (
                    "read_limit"
                    if cost["reads"] >= record["max_reads"]
                    else "budget_exhausted"
                )
                return None
            cost["reads"] += 1
            cost["units"] += q.cost
            item = dict(
                key=q.key,
                cost=q.cost,
                from_history=q.key in tried,
                predictions=test.predictions(q.key),
                separated=q.separated_pairs,
            )
            record["observation"] = item
            record["observations"].append(item)
            value = _snapshot(observe(q.key))
            item["value"] = value
            test = test.observe(q.key, value)
        record["investigation"] = "identified"
        return test.rule
    record["investigation"] = "indistinguishable"
    return None
