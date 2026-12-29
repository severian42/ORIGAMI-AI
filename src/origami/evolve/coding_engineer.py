"""A bounded coding session. The application owns generation, execution and truth."""

from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
from .experience_book import Book, assess, fingerprint, live, name, number, summary
from .investigator import Investigator, _pack


@dataclass(frozen=True)
class Draft:
    """One candidate, including incurred generation costs even when text is empty."""

    source: str
    tokens: int
    seconds: float = 0.0


def _source(text):
    if type(text) is not str or len(text.encode()) > 65536:
        raise ValueError("Expected at most 64 KiB of source")
    return text if text.strip() else ""


class CodingEngineer:
    """Observe a stream of contracts, store checked source and reuse verified evidence.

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

    def replay(self, check):
        """Read-only audit of all active versions. Caller supplies independent checks."""
        with self._book.transaction() as (_, events):
            data = live(events)
            head = events[-1]["digest"]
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
            ok=bool(results) and all(s == "pass" for s in results.values()),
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
    ):
        """One decision with at most one live observation and one independent review.

        draft(choice, remaining_tokens) returns Draft. compose(choice, sources) returns
        inert source. predict(source, keys) returns a list of predictions in key order.
        observe(probe) returns independent evidence. verify(source) must return the
        literal string 'pass' or a short failure code. Truth and timeouts are external.
        """
        if self._busy:
            raise RuntimeError("Reentrant coding attempt")
        key, evidence = name(key), name(evidence)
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
        family = name(family) if family is not None else key
        if (
            type(token_limit) is not int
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
        start = perf_counter()
        self._busy = True
        try:
            with self._book.transaction(True) as (db, history):
                active = live(history)
                if any(
                    r.get("key") == key and r["status"] == "verified" for r in history
                ):
                    raise ValueError("Use a new contract version")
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
                )
                record = dict(
                    kind="attempt",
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
                )

                def finish(status, reason):
                    cost["elapsed"] = perf_counter() - start
                    return self._book.append(
                        db, history, dict(record, status=status, diagnosis=reason)
                    )

                selected = (
                    [known]
                    if known is not None
                    else (labels[:1] if policy == "first" or equivalent else labels)
                )
                candidates = {}
                phase = "generation"
                try:
                    for label in selected:
                        required = plans.get(label, ())
                        reused = bool(required and all(k in active for k in required))
                        if reused:
                            phase = "composition"
                            src = _source(
                                compose(
                                    label, tuple(active[k]["source"] for k in required)
                                )
                            )
                        else:
                            phase = "generation"
                            remaining = token_limit - cost["tokens"]
                            if not remaining:
                                return finish("deferred", "tokens_exhausted")
                            cost["calls"] += 1
                            answer = draft(label, remaining)
                            if (
                                not isinstance(answer, Draft)
                                or type(answer.tokens) is not int
                                or answer.tokens < 0
                            ):
                                raise ValueError("Invalid generation receipt")
                            cost["tokens"] += number(answer.tokens)
                            cost["model_seconds"] += number(answer.seconds)
                            if answer.tokens > remaining:
                                return finish("deferred", "token_overrun")
                            src = _source(answer.source)
                        record["proposals"].append(
                            dict(
                                choice=label,
                                source_hash=fingerprint(src),
                                route="composition" if reused else "generation",
                                parts=list(required) if reused else [],
                            )
                        )
                        if src:
                            candidates[label] = (src, required if reused else ())
                    if not candidates:
                        return finish("deferred", "no_program")
                    winner = next(iter(candidates))
                    if len(candidates) > 1:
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
                    record.update(selected=winner, parents=list(parents))
                    phase = "verification"
                    cost["checks"] += 1
                    status = name(verify(src))
                    if status != "pass":
                        return finish("blocked", "verification/" + status)
                except Exception as exc:
                    record["error"] = type(exc).__name__
                    return finish("deferred", phase + "_error")
                record["source"] = src
                return finish("verified", "checked")
        finally:
            self._busy = False


def _resolve(
    candidates, active, pool, family, policy, budget, predict, observe, record
):
    cost = record["cost"]
    allowed = [k for k, v in pool.items() if v <= budget]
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
        batches = [tried, [k for k in allowed if k not in tried]]
    table = {k: {} for k in candidates}
    for keys in batches:
        if not keys:
            continue
        for label, (src, _) in candidates.items():
            cost["predictions"] += len(keys)
            values = predict(src, tuple(keys))
            if type(values) is not list or len(values) != len(keys):
                raise ValueError("Prediction length mismatch")
            table[label].update(zip(keys, values))
        test = Investigator(
            table,
            costs={k: pool[k] for k in next(iter(table.values()))},
            budget=budget,
            max_queries=1,
        )
        q = test.ask()
        if (
            not q
            or q.worst_remaining != 1
            and keys == tried
            and len(keys) < len(allowed)
        ):
            continue
        cost["reads"] += 1
        cost["units"] += q.cost
        record["observation"] = dict(
            key=q.key,
            from_history=q.key in tried,
            predictions=test.predictions(q.key),
            separated=q.separated_pairs,
        )
        value = observe(q.key)
        _pack(value)
        record["observation"]["value"] = value
        test = test.observe(q.key, value)
        record["investigation"] = test.status
        return test.rule
    record["investigation"] = "indistinguishable"
    return None
