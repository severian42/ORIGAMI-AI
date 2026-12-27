"""Model-specific, selective verification for two-record decisions.

The fitter estimates which readouts identify the right record. Deployment
uses no labels, caches of neighboring examples or gradient updates.
"""

from __future__ import annotations
from collections import Counter
from pathlib import Path
import re
import time
import numpy as np

from .correction import ReceiverCorrector, _lex, parse_record
from .intrinsic_verify import (
    _views,
    _coordinates,
    _core,
    _restriction,
    _signals,
    _trace,
    _observation_key,
)
from .receiver_verify import _within, _auxiliary
from .nexus import _read
from .artifacts import write_once
from .nexus import digest
import json

_NAMES = (
    "pooled",
    "margin",
    "trajectory",
    "intrinsic",
    "question",
    "conditional",
    "likelihood",
    "overlap",
    "lexical",
    "similarity",
)
# Counterfactual activation, generative support and surface/embedding match.
_FAMILIES = (0, 0, 0, 0, 1, 1, 1, 2, 2, 2)
_SCALE = np.array([1.0, 0.75, 0.5, 0.25, 4.0, 4.0, 4.0, 0.3, 0.4, 0.15])
_N = len(_NAMES)
_SCHEMA = "origami.adaptive-verification.1"


def _keys(p):
    plan = _views(p)
    if not plan:
        return set()
    keys = {_observation_key(plan)}
    core = _core(p)
    if core:
        keys.add(_observation_key(_views(core)))
    return keys


def _new(cfg, p):
    if _keys(p).intersection(cfg["views"]):
        raise ValueError(
            "Calibration overlap, including an equivalent or shortened view"
        )


def _sample(p, r):
    """Express every channel in displayed-record coordinates, before scoring."""
    plan = _views(p)
    if not plan:
        raise ValueError("Unsupported measurement")
    z, _ = _signals(plan, r)
    t = _trace(plan, r)
    c = _coordinates(r["gaps"], plan["orientation"])
    x = np.asarray(r["features"], float)
    s = np.asarray(r["native"]["scores"], float)
    if x.shape != (40,) or s.shape != (2,) or not np.isfinite(np.r_[x, s]).all():
        raise ValueError("Need finite receiver features and two logits")
    native = r["native"]["text"]
    base = (1 if native == plan["pair"][0] else -1) if native in plan["pair"] else 0
    # Last available intermediate layer. Mean of best token matches to the query.
    raw = np.array(
        [
            z["pooled"],
            z["margin"],
            c["relation"][:, 1:].mean(),
            z["intrinsic"],
            t["question_given_fact"],
            t["fact_given_question"],
            z["likelihood"],
            x[0],
            x[1],
            x[26],
        ]
    )
    val = np.tanh(raw / _SCALE)
    short = _core(p)
    stable = np.ones(_N, dtype=bool)
    if short:
        u = r["short"]
        v, _ = _signals(_views(short), u)
        w = _trace(_views(short), u)
        other = np.array(
            [
                v["pooled"],
                v["margin"],
                np.mean(np.array(w["relation"])[:, 1:]),
                v["intrinsic"],
                w["question_given_fact"],
                w["fact_given_question"],
                v["likelihood"],
                u["features"][0],
                u["features"][1],
                0.0,
            ]
        )
        stable = other * raw > 0
        val = np.sign(val) * np.minimum(abs(val), abs(np.tanh(other / _SCALE))) * stable
    # The last feature compares the anonymous, prompt-conditional signal to
    # the part that changes when only display order changes.
    rel = c["relation"][:, -1]
    noise = c["order"][:, -1]
    context = np.tanh(
        np.array(
            [
                abs(s[0] - s[1]) / 2.0,
                abs(rel[0] - rel[1]),
                np.mean(abs(noise)),
                np.mean(abs(c["null"][:, :, -1])),
                np.mean(abs(c["choice_bias"][:, :, -1])),
                np.mean(abs(c["relation"][:, -1] - c["relation"][:, 1])),
                np.linalg.norm(rel) / (0.25 + np.linalg.norm(noise)),
                abs(t["question_given_fact"] - t["fact_given_question"]) / 6.0,
            ]
        )
    )
    signed = np.r_[
        np.tanh((s[0] - s[1]) / 2.0),
        base,
        np.tanh(rel),
        np.tanh(c["relation"][:, 1:3].mean(1)),
        np.tanh(c["active"][:, :, -1].mean(1)),
    ]
    if not np.isfinite(np.r_[val, context, signed]).all():
        raise ValueError("Nonfinite features")
    return dict(v=val, c=context, d=signed, base=base, raw=raw, stable=stable)


def _design(row):
    # Orient every indicator to the *proposing* readout, symmetrically in the
    # two records. Distinct readouts can learn different reliability functions.
    v = row["v"]
    sign = np.sign(v)[:, None]
    a = sign * v
    d = sign * row["d"]
    c = np.broadcast_to(row["c"], (_N, 8))
    strength = abs(v[:, None])
    return np.column_stack(
        [np.ones(_N), strength, a, d, c, strength * c, a.mean(1), (a > 0).mean(1)]
    )


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -32, 32)))


def _learn(x, y, w):
    """Small weighted ridge-logistic fit via damped Newton updates."""
    beta = np.zeros(x.shape[1])
    penalty = np.diag([0.6] + [3.0] * (len(beta) - 1))
    for _ in range(32):
        p = _sigmoid(x @ beta)
        g = x.T @ (w * (p - y)) + penalty @ beta
        h = x.T @ ((w * p * (1 - p))[:, None] * x) + penalty
        step = np.linalg.solve(h, g)
        beta -= step / max(1, float(np.linalg.norm(step)) / 2)
        if np.max(abs(step)) < 1e-8:
            break
    return beta


def _estimate(row, beta):
    return _sigmoid(np.sum(_design(row) * np.asarray(beta), axis=1))


def _choose(row, h, *, cross=True):
    v = row["v"]
    b = row["base"]
    if not b:
        return None, 0.0, "malformed_native"
    opp = np.flatnonzero(v * b < 0)
    if not len(opp):
        return None, 0.0, "no_challenger"
    if cross and len({_FAMILIES[i] for i in opp}) < 2:
        return None, 0.0, "single_source"
    j = int(opp[np.argmax(h[opp])])
    # A second confident channel backing the native answer is a reason to wait.
    back = max([0.5] + [float(h[i]) for i in np.flatnonzero(v * b > 0)])
    score = float(h[j]) - max(0.0, back - 0.65)
    return j, score, "challenge"


def _cutoff(records):
    # No interpolation of the decisive order statistic. A threshold of one
    # disables this rule. These are empirical screens, not statistical bounds.
    limit = max([0.80] + [s + 0.01 for s, y, g in records if not y])
    groups = {g for s, y, g in records if s > limit and y}
    return (limit if len(groups) >= 2 else 1.0), len(groups)


def _fit(samples, state, views):
    # Each tuple is (features, signed label, independent group, stage).
    fit = [t for t in samples if t[3] == "fit"]
    dev = [t for t in samples if t[3] == "guard"]
    groups = Counter(t[2] for t in fit)
    guard = {t[2] for t in dev}
    if len(groups) < 16 or len(guard) < 12 or guard.intersection(groups):
        raise ValueError("Need at least 16 fit and 12 disjoint guard groups")
    if any({r[1] for r in split} != {1, -1} for split in (fit, dev)):
        raise ValueError("Both displayed answer positions required in each split")
    if len({g for t, y, g, _ in dev if t["base"] == y}) < 8:
        raise ValueError("Need at least eight independent correct guard cases")
    design = np.stack([_design(t[0]) for t in fit])
    weights = np.array([1 / groups[t[2]] for t in fit])
    y = np.array([t[1] for t in fit])
    values = np.stack([t[0]["v"] for t in fit])
    beta = []
    for j in range(_N):
        ok = values[:, j] != 0
        beta.append(
            _learn(
                design[ok, j], (values[ok, j] * y[ok] > 0).astype(float), weights[ok]
            )
        )
    beta = np.array(beta)
    events = []
    for t, gold, group, _ in dev:
        j, s, _ = _choose(t, _estimate(t, beta))
        if j is not None:
            events.append((s, gold != t["base"], group))
    threshold, support = _cutoff(events)
    cfg = dict(
        schema=_SCHEMA,
        state=state,
        views=sorted(views),
        channels=list(_NAMES),
        beta=beta.tolist(),
        threshold=threshold,
        fit_groups=len(groups),
        guard_groups=len(guard),
        guard_support=support,
        guard_proposals=len(events),
        records=len(samples),
    )
    _validate(cfg, state)
    return cfg


def _formatted(plan, output):
    """Respect a complete valid code first. Otherwise use the visible logits."""
    pair = plan["pair"]
    if output["text"] in pair:
        return output
    scores = np.asarray(output["scores"], float)
    if scores.shape != (2,) or not np.isfinite(scores).all():
        raise ValueError("Missing or nonfinite visible logits")
    return dict(output, text=pair[int(scores[1] > scores[0])])


def _validate(cfg, state):
    if type(cfg.get("restrict_invalid", False)) != bool:
        raise ValueError("Invalid decision format")

    if (
        cfg["schema"] != _SCHEMA
        or cfg["state"] != state
        or cfg["channels"] != list(_NAMES)
    ):
        raise ValueError("Incompatible adaptive policy or checkpoint")
    b = np.asarray(cfg["beta"], float)
    if b.shape != (_N, 38) or not np.isfinite(b).all() or np.max(abs(b)) > 100:
        raise ValueError("Bad reliability model")
    if type(cfg["threshold"]) not in (float, int) or not 0.80 <= cfg["threshold"] <= 1:
        raise ValueError("Bad confidence threshold")
    if not all(
        type(cfg[k]) == int and 0 <= cfg[k] <= 4096
        for k in (
            "fit_groups",
            "guard_groups",
            "guard_support",
            "guard_proposals",
            "records",
        )
    ):
        raise ValueError("Invalid group counts")
    if (
        cfg["fit_groups"] < 16
        or cfg["guard_groups"] < 12
        or cfg["fit_groups"] + cfg["guard_groups"] > cfg["records"]
        or cfg["guard_support"] > cfg["guard_groups"]
        or cfg["guard_support"] < 2
        and cfg["threshold"] < 1
    ):
        raise ValueError("Unsupported correction policy")
    keys = cfg["views"]
    if (
        not isinstance(keys, list)
        or not 28 <= len(keys) <= 8192
        or keys != sorted(set(keys))
        or not all(re.fullmatch("[a-f0-9]{64}", k) for k in keys)
    ):
        raise ValueError("Missing view provenance")


def _load_route(path, state):
    path = Path(path)
    if path.stat().st_size > 1024**2:
        raise ValueError("Oversize policy")
    try:
        cfg = _read(path)
        _validate(cfg, state)
    except (TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError("Malformed adaptive policy") from exc
    return cfg


def _predict(cfg, row):
    trust = _estimate(row, cfg["beta"])
    i, s, reason = _choose(row, trust)
    enabled = i is not None and s > cfg["threshold"]
    if i is not None and not enabled:
        reason = "below_threshold"
    return dict(
        channel=_NAMES[i] if i is not None else None,
        score=s,
        threshold=cfg["threshold"],
        reason=reason,
        sign=-row["base"] if enabled else 0,
        readings={
            name: dict(
                evidence=float(row["v"][j]),
                trust=float(trust[j]) if row["v"][j] else None,
            )
            for j, name in enumerate(_NAMES)
        },
    )


def _prepare(fit, guard):
    if (
        not all(isinstance(x, (tuple, list)) for x in (fit, guard))
        or len(fit) + len(guard) > 4096
    ):
        raise ValueError("Supply two lists with at most 4096 labeled prompts combined")
    groups = {}
    keys = {}
    seen = set()
    out = []
    for split, rs in (("fit", fit), ("guard", guard)):
        for r in rs:
            if not isinstance(r, dict):
                raise ValueError("Expected prompt, answer and group")
            p = r.get("prompt")
            g = r.get("group")
            if not isinstance(g, str) or not g.strip() or len(g) > 128:
                raise ValueError("Missing case group")
            if not isinstance(p, str) or not p.strip() or len(p) > 4096 or p in seen:
                raise ValueError("Missing, long or repeated prompt")
            plan = _views(p)
            if plan is None or r.get("answer") not in plan["pair"]:
                raise ValueError("Unsupported record or wrong code")
            if groups.setdefault(g, split) != split:
                raise ValueError("Group crosses calibration splits")
            y = 1 if r["answer"] == plan["pair"][0] else -1
            full = _observation_key(plan)
            for key in _keys(p):
                sig = (
                    plan["orientation"] * y
                    if key == full and not plan["position"]
                    else None
                )
                old = keys.setdefault(key, (split, g, sig))
                if (
                    old[:2] != (split, g)
                    or old[2] is not None
                    and sig is not None
                    and old[2] != sig
                ):
                    raise ValueError("Conflicting labels or leaked counterfactual view")
                if sig is not None:
                    keys[key] = (split, g, sig)
            seen.add(p)
            if not _restriction(p, plan, "transfer"):
                out.append((p, y, g, split))
    if any(
        len({g for p, y, g, s in out if s == part}) < n
        for part, n in (("fit", 16), ("guard", 12))
    ):
        raise ValueError("Need 16 fit and 12 guard groups after scope checks")
    return out, set(keys)


def _measure(n, p, t, original):
    raw = _auxiliary(n, _views(p))
    raw.update(native=original, features=t.x[0].tolist(), short=None)
    core = _core(p)
    if core:
        raw["short"] = dict(
            **_auxiliary(n, _views(core)), features=_lex(parse_record(core)[1])
        )
    return raw


def _budget(n, p):
    candidate = _core(p)
    return (
        len(n.encode(p)) <= 506
        and _within(n, _views(p))
        and (not candidate or _within(n, _views(candidate)))
    )


class AdaptiveVerifier:
    """Learn when to challenge a two-code decision on a fixed MLX receiver.

    Use a verified model-specific policy or call calibrate(fit, guard).
    Inspection is the default. No state or labels accumulate during serving.
    """

    def __init__(self, model, *, policy=None, checkpoint=None, restrict_invalid=False):
        if type(restrict_invalid) != bool:
            raise ValueError("restrict_invalid must be boolean")
        self._restrict = restrict_invalid
        self._reader = ReceiverCorrector(model, checkpoint=checkpoint)
        self._cfg = None
        try:
            if policy is not None:
                self._cfg = _load_route(policy, self._reader._stamp)
                if self._cfg.get("restrict_invalid", False) != self._restrict:
                    raise ValueError("Policy uses a different restrict_invalid setting")
        except Exception:
            self.close()
            raise

    def __enter__(self):
        self._reader._runner._check()
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        """Release the local receiver and forget the in-memory policy."""
        self._cfg = None
        self._reader.close()

    def calibrate(self, fit, guard, *, save_to=None, seconds=900):
        """Learn competence on fit and set the abstention cutoff on guard.

        Both lists contain dicts with prompt, answer and group. Keep every
        variant of an underlying problem in the same group on one side.
        Provide separate test cases for the final deployment decision.
        """
        if type(seconds) not in (int, float) or not 0 < seconds <= 3600:
            raise ValueError("Invalid time allowance")
        if save_to is not None and Path(save_to).exists():
            raise FileExistsError(save_to)
        self._reader._runner._check()
        start = time.monotonic()
        rows, views = _prepare(fit, guard)
        n = self._reader._runner.n
        from .correction_mlx import Tap, batches, mx

        samples = []
        tokens = probes = prefix = decoded = padded = 0
        for p, y, g, s in rows:
            if (
                time.monotonic() - start >= seconds
                or mx.get_active_memory() > 24 * 2**30
            ):
                raise TimeoutError("Calibration limit reached")
            if not _budget(n, p):
                raise ValueError("Calibration prompt exceeds token limits")
            t = Tap(n, next(batches(n, [p])))
            original = t.finish(t.branch([0]))[0]
            if self._restrict:
                original = _formatted(_views(p), original)
            raw = _measure(n, p, t, original)
            prefix += t.work
            decoded += t.decode_count
            for table in (raw, raw["short"]):
                if table:
                    probes += 22
                    tokens += table["tokens"]
                    padded += table["padded"]
            samples.append((_sample(p, raw), y, g, s))
        if n.fold.identifier() != self._reader._stamp:
            raise ArithmeticError("Changed receiver")
        cfg = _fit(samples, self._reader._stamp, views)
        if self._restrict:
            cfg["restrict_invalid"] = True
        if time.monotonic() - start >= seconds:
            raise TimeoutError("Calibration time limit")
        if save_to is not None:
            if Path(save_to).exists():
                raise FileExistsError(save_to)
            write_once(
                Path(save_to),
                json.dumps(
                    dict(cfg, checksum=digest(cfg)),
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode(),
            )
        self._cfg = cfg
        return dict(
            **{
                k: cfg[k]
                for k in (
                    "state",
                    "records",
                    "fit_groups",
                    "guard_groups",
                    "threshold",
                    "guard_support",
                    "guard_proposals",
                )
            },
            enabled=cfg["threshold"] < 1,
            restrict_invalid=self._restrict,
            skipped=len(fit) + len(guard) - len(rows),
            seconds=time.monotonic() - start,
            probes=probes,
            probe_tokens=tokens,
            padded_positions=padded,
            prefix=prefix,
            decode=decoded,
        )

    def answer(self, prompt, *, apply=False):
        """Inspect a single prompt. Opt in to one bounded, decoder-checked edit."""
        if type(apply) != bool:
            raise ValueError("apply must be boolean")
        self._reader._runner._check()
        cfg = self._cfg
        if cfg is None:
            raise ValueError("Calibrate or load an adaptive policy")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
            raise ValueError("Expected a short prompt")
        n = self._reader._runner.n
        if len(n.encode(prompt)) > 506:
            raise ValueError("Exceeds short answer context")
        plan = _views(prompt)
        reason = _restriction(prompt, plan, "transfer")
        result = dict(
            action="preserve",
            receiver=cfg["state"],
            proposed=None,
            probes=0,
            probe_tokens=0,
            padded_positions=0,
            continuations=1,
            attempted_relative=0.0,
            applied_relative=0.0,
            channel=None,
        )
        if plan is None:
            text = self._reader._runner.generate([prompt], tokens=6)[0]
            return dict(
                **result,
                native=text,
                base=text,
                format_repaired=False,
                answer=text,
                reason=reason,
            )
        _new(cfg, prompt)
        from .correction_mlx import Tap, batches

        t = Tap(n, next(batches(n, [prompt])))
        original = t.finish(t.branch([0]))[0]
        native = original["text"]
        if self._restrict:
            original = _formatted(plan, original)
        old = original["text"]
        result.update(
            native=native,
            base=old,
            answer=old,
            format_repaired=native != old,
            prefix=t.work,
            decode=t.decode_count,
        )
        if reason or old not in plan["pair"]:
            return dict(**result, reason=reason or "malformed_native")
        if cfg["threshold"] >= 1:
            return dict(**result, reason="disabled")
        if not _budget(n, prompt):
            return dict(**result, reason="probe_budget")
        raw = _measure(n, prompt, t, original)
        short = raw["short"] or {}
        result.update(
            probes=44 if short else 22,
            probe_tokens=raw["tokens"] + short.get("tokens", 0),
            padded_positions=raw["padded"] + short.get("padded", 0),
            trace=_trace(plan, raw),
        )
        verdict = _predict(cfg, _sample(prompt, raw))
        sign = verdict.pop("sign")
        result.update(verdict)
        if not sign:
            return result
        choice = plan["pair"][int(sign < 0)]
        result.update(proposed=choice, reason="review")
        if not apply:
            return result
        trial = t.finish(t.branch([18 * sign]))[0]
        result["candidate_text"] = trial["text"]
        if self._restrict:
            trial = _formatted(plan, trial)
        result.update(
            continuations=2,
            candidate=trial["text"],
            attempted_relative=trial["relative"],
            decode=t.decode_count,
            reason="decoder_rejected",
        )
        if trial["text"] == choice:
            result.update(
                answer=choice,
                action="correct",
                reason="confirmed_decode",
                applied_relative=trial["relative"],
            )
        return result
