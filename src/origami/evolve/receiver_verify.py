"""Public MLX interface. The decision module does not import model runtimes."""

from __future__ import annotations

import time
from pathlib import Path

from .correction import ReceiverCorrector, _lex, parse_record
from .intrinsic_verify import (
    _views,
    _fit_policy,
    _validate,
    _restriction,
    _observation_key,
    _core,
    _METHODS,
    _scores,
    _trace,
    _vote,
    _opposite,
    _BOUND,
)
from .nexus import _atomic, _read, digest


def _check_policy(path, stamp):
    path = Path(path)
    if path.stat().st_size > 256 * 1024:
        raise ValueError("Oversized verification policy")
    try:
        cfg = _read(path)
        _validate(cfg, stamp)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed verification policy") from exc
    return cfg


def _check_fresh(cfg, p, plan):
    if digest(p) in cfg["seen"] or _observation_key(plan) in cfg["views"]:
        raise ValueError("Prompt or equivalent calibration view already used")


def _auxiliary(n, plan):
    from .intrinsic_verify_mlx import measure

    gaps, ll, tokens, padded = measure(n, plan)
    return dict(gaps=gaps, likelihood=ll, tokens=tokens, padded=padded)


def _within(n, plan):
    return all(len(n.encode(p)) <= _BOUND for p in plan["probes"]) and all(
        len(n.encode(a)) + len(n.encode(b)) <= _BOUND for a, b in plan["reverse"]
    )


class RelationalVerifier:
    """Check a two-code answer using label, order and question counterfactuals.

    Requires a fitted threshold file or calibrate(). Inspection is the default.
    No model weights are trained. See docs/VERIFICATION16.md for limits.
    """

    def __init__(self, model, *, policy=None, checkpoint=None):
        self._reader = ReceiverCorrector(model, checkpoint=checkpoint)
        self._cfg = None
        try:
            if policy is not None:
                self._cfg = _check_policy(policy, self._reader._stamp)
        except Exception:
            self.close()
            raise

    def __enter__(self):
        self._reader._runner._check()
        return self

    def close(self):
        self._cfg = None
        self._reader.close()

    def __exit__(self, *args):
        self.close()

    def calibrate(self, examples, *, save_to=None, seconds=900):
        """Fit abstention thresholds from 16–1024 labeled development records."""
        if type(seconds) not in (float, int) or not 0 < seconds <= 3600:
            raise ValueError("Invalid time allowance")
        if not isinstance(examples, (tuple, list)) or not 16 <= len(examples) <= 1024:
            raise ValueError("Provide 16–1024 labeled development records")
        if save_to is not None and Path(save_to).exists():
            raise FileExistsError(save_to)
        self._reader._runner._check()
        n = self._reader._runner.n
        deadline = time.monotonic() + seconds
        seen = set()
        labels = {}
        prompts = []
        answers = []
        plans = []
        for data in examples:
            if not isinstance(data, dict) or not isinstance(data.get("prompt"), str):
                raise ValueError("Expected prompt and answer")
            p = data["prompt"]
            plan = _views(p)
            if (
                plan is None
                or len(p) > 4096
                or data.get("answer") not in plan["pair"]
                or p in seen
                or not _within(n, plan)
            ):
                raise ValueError("Unsupported, duplicate or incorrectly labeled record")
            seen.add(p)
            if not _restriction(p, plan, "records"):
                sign = plan["orientation"] * (
                    1 if plan["pair"][0] == data["answer"] else -1
                )
                if labels.setdefault(_observation_key(plan), sign) != sign:
                    raise ValueError("Conflicting labels for the same role")
            prompts.append(p)
            answers.append(data["answer"])
            plans.append(plan)
        from .intrinsic_verify_mlx import mx

        table = {}
        evidence = []
        for p, plan in zip(prompts, plans, strict=True):
            if time.monotonic() >= deadline or mx.get_active_memory() > 24 * 2**30:
                raise TimeoutError("Verification calibration limit reached")
            key = _observation_key(plan)
            if key not in table:
                table[key] = _auxiliary(n, plan)
            evidence.append(dict(**table[key], features=_lex(parse_record(p)[1])))
        if n.fold.identifier() != self._reader._stamp:
            raise ArithmeticError("Receiver changed during calibration")
        cfg = _fit_policy(self._reader._stamp, prompts, answers, evidence)
        _validate(cfg, self._reader._stamp)
        if time.monotonic() > deadline:
            raise TimeoutError("Verification calibration time exceeded")
        if save_to is not None:
            if Path(save_to).exists():
                raise FileExistsError(save_to)
            _atomic(Path(save_to), cfg)
        self._cfg = cfg
        return dict(
            rows=len(plans),
            views=len(table),
            receiver=cfg["state"],
            rule=dict(cfg["settings"]["intrinsic"]),
            research_only=True,
        )

    def answer(
        self,
        prompt,
        *,
        apply=False,
        method="intrinsic",
        restrict_invalid=False,
        scope="records",
    ):
        """Inspect one native decision, optionally committing a verified hidden edit.

        'records' excludes blank completion and option lists. 'transfer' lifts
        that syntax check for diagnostics. restrict_invalid requests an extra
        output-format rule. Its effect is reported separately from intervention.
        """
        if (
            type(apply) != bool
            or type(restrict_invalid) != bool
            or method not in _METHODS
        ):
            raise ValueError("Invalid application mode or verification method")
        self._reader._runner._check()
        cfg = self._cfg
        if cfg is None:
            raise ValueError("Calibrate or load a verification policy")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
            raise ValueError("Expected a short nonempty prompt")
        n = self._reader._runner.n
        plan = _views(prompt)
        reason = _restriction(prompt, plan, scope)
        if plan is not None:
            _check_fresh(cfg, prompt, plan)
        if len(n.encode(prompt)) > 506:
            raise ValueError("Prompt exceeds the short-answer context limit")
        meta = dict(
            action="preserve",
            method=method,
            scope=scope,
            probes=0,
            probe_tokens=0,
            padded_positions=0,
            continuations=1,
            proposed=None,
            attempted_relative=0.0,
            applied_relative=0.0,
            format_repaired=False,
        )
        if plan is None:
            text = self._reader._runner.generate([prompt], tokens=6)[0]
            return dict(**meta, native=text, base=text, answer=text, reason=reason)
        # Generate the unmodified answer before considering any intervention.
        from .correction_mlx import Tap, batches

        t = Tap(n, next(batches(n, [prompt])))
        original = t.finish(t.branch([0]))[0]
        old = original["text"]
        base = _opposite(plan, original) if restrict_invalid else old
        meta.update(
            answer=base,
            base=base,
            native=old,
            format_repaired=(base != old),
            receiver=cfg["state"],
            prefix=t.work,
            decode=t.decode_count,
        )
        if reason or base not in plan["pair"]:
            return dict(**meta, reason=reason or "malformed_native")
        short = _core(prompt)
        second = _views(short) if short else None
        if second:
            _check_fresh(cfg, short, second)
        if not _within(n, plan) or (second and not _within(n, second)):
            return dict(**meta, reason="probe_budget")
        record = _auxiliary(n, plan)
        record["features"] = t.x[0].tolist()
        scores = _scores(plan, record, cfg)
        meta.update(
            probes=22,
            probe_tokens=record["tokens"],
            padded_positions=record["padded"],
            trace=_trace(plan, record),
            score=scores[method],
            threshold=cfg["settings"][method]["threshold"],
        )
        shorter = None
        if second:
            aux = _auxiliary(n, second)
            aux["features"] = _lex(parse_record(short)[1])
            shorter = _scores(second, aux, cfg)
            meta.update(
                probes=44,
                probe_tokens=meta["probe_tokens"] + aux["tokens"],
                padded_positions=meta["padded_positions"] + aux["padded"],
                core_score=shorter[method],
            )
        sign, status = _vote(method, scores, shorter, cfg)
        if not sign:
            return dict(**meta, reason=status)
        choice = plan["pair"][int(sign < 0)]
        meta.update(proposed=choice)
        if choice == base:
            return dict(
                **meta,
                reason="supports_native" if base == old else "supports_restricted",
            )
        if not apply:
            return dict(**meta, reason="contradiction")
        alternative = t.finish(t.branch([18 * sign]))[0]
        meta.update(
            continuations=2,
            attempted_relative=alternative["relative"],
            candidate=alternative["text"],
            decode=t.decode_count,
        )
        if alternative["text"] != choice:
            return dict(**meta, reason="decoder_rejected")
        meta.update(
            action="correct", answer=choice, applied_relative=alternative["relative"]
        )
        return dict(**meta, reason="confirmed_decode")
