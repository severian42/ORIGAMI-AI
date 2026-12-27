"""Learn which verified repairs can supply new opposing teaching examples."""

from __future__ import annotations

from dataclasses import asdict
import numpy as np

from ..continual import groups
from ..job import _key
from ..credit79 import repair_credit
from ..diagnosis80 import DiagnosisPolicy
from ..episodes import assess, encode, features, generate, prefix
from ...learning.generative import divergence

# Indices correspond to intervention masks 01, 10, 11.
ACTIONS = ("example", "geometry", "joint")


def synthesize(x, answers):
    """Fit a small local receiver from signed pair differences and their center.

    The decoder supplies normalized features. A common translation cancels.
    A positive rescaling of all features cancels through the fit scale.
    """
    labels, idx = np.unique(answers, return_inverse=True)
    targets = np.eye(len(labels))[idx]
    delta = x[::2].astype(float) - x[1::2]
    effect = targets[::2] - targets[1::2]
    gram = delta @ delta.T
    scale = max(1e-10, float(gram.trace()) / len(delta))
    dual = np.linalg.solve(gram + 0.1 * scale * np.eye(len(delta)), effect)
    weights = delta.T @ dual
    bias = targets.mean(0) - x.mean(0, dtype=float) @ weights
    if len(labels) < 2 or not np.isfinite(weights).all() or not np.isfinite(bias).all():
        raise ValueError("Invalid synthesized receiver")
    return dict(labels=labels.tolist(), weights=weights, bias=bias)


def readout(net, head, prompts):
    if len(prompts) != len(set(prompts)):
        order = list(dict.fromkeys(prompts))
        table = dict(zip(order, readout(net, head, order), strict=True))
        return [table[p] for p in prompts]
    if getattr(net, "_runtime_single", False) and len(prompts) > 1:
        return [readout(net, head, [q])[0] for q in prompts]
    x = features(net, [dict(prompt=q) for q in prompts])
    logits = x @ head["weights"] + head["bias"]
    if not np.isfinite(logits).all():
        raise FloatingPointError("Invalid receiver scores")
    return [str(head["labels"][i]) for i in logits.argmax(1)]


def reconstruct(x, answers, query, scenarios=()):
    head = synthesize(x, answers)
    labels = np.asarray(head["labels"])
    logits = query @ head["weights"] + head["bias"]
    if not np.isfinite(logits).all():
        raise FloatingPointError("Nonfinite scores")
    # For a declared binary contrast the publisher tells us which requests
    # should agree, never which answer is right. Project the scores onto the
    # two admissible assignments. No qualification labels enter this fit.
    if scenarios and len(labels) == 2:
        for indexes in groups(scenarios).values():
            signs = np.array(
                [1 if scenarios[j]["change"] != "flip" else -1 for j in indexes]
            )
            margin = (logits[indexes, 1] - logits[indexes, 0]) @ signs / len(indexes)
            logits[indexes, 1] = signs * margin / 2
            logits[indexes, 0] = -signs * margin / 2
    gap = np.sort(logits, axis=1)[:, -2:]
    return labels[logits.argmax(1)].tolist(), (gap[:, 1] - gap[:, 0]).tolist()


def receivers(net, skill, rows):
    teacher = skill["teach"][:64]
    answers = [r["answer"] for r in teacher]

    # Feed the same four examples to the joint reader, including when
    # measuring its training directions. Never include a query answer.
    def fit_view(head):
        vectors = features(
            net, [{"prompt": head + r["prompt"]} for r in teacher + rows]
        )
        return reconstruct(
            vectors[: len(teacher)], answers, vectors[len(teacher) :], rows
        )

    single, margin = fit_view("")
    joint, _ = fit_view(prefix(skill))
    return single, joint, margin


def planner(history):
    evidence = [r for event in history[-16:] for r in event["profiles"]][-4096:]
    if not evidence:
        return None
    pol = DiagnosisPolicy(
        receiver="runtime-v1",
        probes={"strength": 1, "agreement": 1},
        repairs={"example": [], "geometry": [], "joint": []},
        budget=2,
    )
    pol.fit(
        [e["context"] for e in evidence],
        [e["signals"] for e in evidence],
        np.asarray([e["success"] for e in evidence], bool),
        groups=[_key(e["group"]) for e in evidence],
        min_groups=2,
    )
    return pol


def select(rows, original, options, margins, policy):
    """Make all choices before the outcome checker sees the trial answers."""
    decisions = []
    for j, row in enumerate(rows):
        evidence = {
            "strength": int(margins[j] > 0.35),
            "agreement": int(options[0][j] == options[1][j]),
        }
        ctx = "silent" if original[j] is None else "answered"
        result = (
            None
            if policy is None
            else policy.diagnose(ctx, observe=evidence.get, authorize=lambda *_: True)
        )
        # Fixed cold start. A learned refusal never defaults to an attempt.
        action = "geometry" if result is None else result.repair
        decisions.append(
            dict(
                context=ctx,
                signals=list(evidence.values()),
                action=action,
                path=asdict(result) if result else None,
            )
        )
    return decisions


def acquire(net, skill, history, cfg, checker):
    """Charge complete counterfactual lab panels, including unsuccessful probes."""
    budget = cfg["review_budget"]
    pool = skill["probe"]
    ids = groups(pool)
    indices = []
    for indexes in ids.values():
        cost = pool[indexes[0]]["cost"]
        if cost <= budget:
            budget -= cost
            indices.extend(indexes)
    rows = [pool[i] for i in indices]
    record = dict(
        spent=cfg["review_budget"] - budget, profiles=[], trials=[], admitted=[]
    )
    if not rows:
        return record
    prompts = [r["prompt"] for r in rows]
    draft = generate(net, prompts, original=True)
    examples = generate(net, [prefix(skill) + q for q in prompts], original=True)
    geometry, joint, margins = receivers(net, skill, rows)
    options = [examples, geometry, joint]
    choices = select(rows, draft, options, margins, planner(history))
    if checker and any(checker(r["prompt"], r["answer"]) is not True for r in rows):
        raise ValueError("Checker rejected a probe reference")
    flags = [assess(skill, rows, col, checker)["flags"] for col in [draft, *options]]
    verified = {}
    for j, (row, choice) in enumerate(zip(rows, choices, strict=True)):
        outcomes = [bool(col[j]) for col in flags]
        action = choice["action"]
        picked = 0 if outcomes[0] else ACTIONS.index(action) + 1 if action else None
        if not outcomes[0]:
            record["profiles"].append(
                dict(
                    group=row["group"],
                    context=choice["context"],
                    signals=choice["signals"],
                    success=outcomes[1:],
                )
            )
        if picked is not None and outcomes[picked]:
            verified[j] = dict(
                prompt=row["prompt"],
                answer=[draft, *options][picked][j],
                group=row["group"],
            )
        credit = repair_credit(("examples", "receiver"), outcomes)
        record["trials"].append(
            dict(
                index=indices[j],
                chosen=picked,
                answers=[col[j] for col in [draft, *options]],
                flags=outcomes,
                credit=credit.status,
                **choice,
            )
        )
    # Same-answer variations are guards. Admit one opposing pair per fully
    # verified group. A group with no true counterfactual cannot train.
    for indexes in groups(rows).values():
        opposite = next((j for j in indexes if rows[j]["change"] == "flip"), None)
        if opposite is None or not all(j in verified for j in indexes):
            continue
        pair = [verified[indexes[0]], verified[opposite]]
        try:
            divergence(encode(net, pair))
        except ValueError:
            continue
        record["admitted"].extend(pair)
    return record


def investigate(net, skill, prompt, history, original, *, verify, authorize):
    """Online one-shot repair. Never infer success from agreement among readers."""
    from functools import lru_cache
    from ..diagnosis80 import Diagnosis

    work = dict(net.work)
    asked = []

    def permit(stage, name):
        if authorize(stage, name) is not True:
            raise PermissionError("Investigation denied")

    @lru_cache(maxsize=1)
    def examples():
        permit("evidence", "examples")
        asked.append("examples")
        return generate(net, [prefix(skill) + prompt], original=True)[0]

    @lru_cache(maxsize=2)
    def projection(head):
        permit("evidence", "joint" if head else "geometry")
        asked.append("joint" if head else "geometry")
        teacher = skill["teach"][:64]
        xs = features(
            net,
            [{"prompt": head + r["prompt"]} for r in teacher]
            + [{"prompt": head + prompt}],
        )
        result, margin = reconstruct(xs[:-1], [r["answer"] for r in teacher], xs[-1:])
        return result[0], margin[0]

    def observe(key):
        if key == "strength":
            return int(projection("")[1] > 0.35)
        return int(examples() == projection("")[0])

    def attempt(key):
        return (
            examples()
            if key == "example"
            else projection("" if key == "geometry" else prefix(skill))[0]
        )

    def verdict(answer):
        return False if answer is None else verify(prompt, answer)

    pol = planner(history)
    if pol is None:
        # A policy-free cold start still requires the same independent checks.
        permit("request", None)
        status = verdict(original)
        result = dict(
            action="preserve" if status is True else "investigate",
            answer=original if status is True else None,
            diagnosis=None,
        )
        if status is False:
            permit("context", None)
            permit("repair", "geometry")
            candidate = attempt("geometry")
            result["diagnosis"] = Diagnosis("geometry", (), 0, 0, "cold start")
            if verdict(candidate) is True:
                permit("return", "geometry")
                result.update(action="repair", answer=candidate)
    else:
        result = pol.repair(
            original,
            context=lambda: "silent" if original is None else "answered",
            observe=observe,
            attempt=attempt,
            verify=verdict,
            authorize=authorize,
        )
    if result["diagnosis"] is not None:
        result["diagnosis"] = asdict(result["diagnosis"])
    return dict(
        result,
        evidence=asked,
        repair_work={k: int(v - work.get(k, 0)) for k, v in net.work.items()},
    )
