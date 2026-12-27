"""Learning strategies for a single skill. No final assessment rows enter this module."""

from __future__ import annotations
from dataclasses import replace
from time import perf_counter
import random
import numpy as np
from ..learning.generative import encode_rows, divergence
from .verification import equivalent

EXPERTS = ("supervised", "uncertainty", "recursive", "contrast")
TREATMENTS = (*EXPERTS, "static", "warm")


def encode(net, rows):
    return encode_rows(
        net.tok,
        [dict(prompt=r["prompt"], answer=r["answer"]) for r in rows],
        set(),
        net.cfg,
        len(rows),
    )


def pairs(rows):
    return [rows[i : i + 2] for i in range(0, len(rows), 2)]


def assess(skill, rows, output, custom=None):
    flags = []
    for r, y in zip(rows, output, strict=True):
        if custom is not None and y is not None:
            ok = custom(r["prompt"], y)
            if type(ok) is not bool:
                raise ValueError("Verifier must return a bool")
        else:
            ok = equivalent(skill["verifier"], r["answer"], y)
        flags.append(ok)
    return dict(
        n=len(rows),
        correct=sum(flags),
        both=sum(all(pair) for pair in pairs(flags)),
        unavailable=output.count(None),
        flags=flags,
        outputs=output,
    )


def value(result):
    return (result["correct"] + 2 * result["both"]) / (2 * result["n"])


def prefix(skill):
    return "".join(x["prompt"] + x["answer"] + "\n" for x in skill["teach"][:4])


def features(net, rows):
    prompts = [r["prompt"] for r in rows]
    block = (
        1
        if getattr(net, "_runtime_single", False)
        else max(1, min(64, 16384 // net.cfg.max_length))
    )
    views = np.vstack(
        [
            net.relation_states(prompts[i : i + block], original=True)
            for i in range(0, len(rows), block)
        ]
    )
    return views / np.maximum(np.linalg.norm(views, axis=1, keepdims=True), 1e-8)


def calibrate(net, skill, rows):
    # A frozen ridge receiver can only emit labels seen in teaching.
    ref = skill["teach"][:256]
    labels = sorted(set(r["answer"] for r in ref))
    x = features(net, ref)
    y = np.eye(len(labels))[[labels.index(r["answer"]) for r in ref]]
    w = np.linalg.solve(x @ x.T + np.eye(len(x)) * 0.01, y)
    indices = (features(net, rows) @ x.T @ w).argmax(1)
    return [labels[i] for i in indices]


def generate(net, prompts, original=False):
    # A change of batch shape can flip a near-tied token on the same device.
    width = 1 if getattr(net, "_runtime_single", False) else 512
    return [
        v
        for j in range(0, len(prompts), width)
        for v in net.generate(prompts[j : j + width], original=original)
    ]


def predict(net, skill, rows, method):
    if method == "calibrate":
        return calibrate(net, skill, rows)
    head = prefix(skill) if method == "prompt" else ""
    return generate(
        net,
        [head + r["prompt"] for r in rows],
        original=method in ("prompt", "preserve"),
    )


def delta(net, start):
    return {k: int(v - start.get(k, 0)) for k, v in net.work.items()}


def baseline(net, skill, rows, method, custom):
    t = perf_counter()
    work = dict(net.work)
    output = predict(net, skill, rows, method)
    return dict(
        dev=assess(skill, rows, output, custom),
        work=delta(net, work),
        seconds=perf_counter() - t,
    )


def entropy(net, batch):
    # Entropy at the first answer position, with no answer supplied.
    rows = [(q, [net.tok.eos_token_id], None, None) for q, *_ in batch]
    if net.backend == "mlx":
        import mlx.nn as nn
        import mlx.core as mx

        z = nn.log_softmax(net._forward(rows)[0][:, 0, :], axis=-1)
        return (-mx.sum(mx.exp(z) * z, axis=-1)).tolist()
    import torch

    with torch.no_grad():
        z = net._forward(rows)[0][:, 0, :].log_softmax(-1)
        return (-(z.exp() * z).sum(-1)).tolist()


def history_choice(history):
    """Prequential choice from earlier development curves only. No task or test labels."""
    totals = {x: 0.0 for x in EXPERTS}
    counts = dict.fromkeys(EXPERTS, 0)
    for event in history:
        for name in EXPERTS:
            if name in event["arms"]:
                arm = event["arms"][name]
                scores = [value(x["kept"]) for x in arm["rounds"]]
                totals[name] += sum(scores) / len(scores)
                counts[name] += 1
    estimates = {k: (totals[k] + 0.25) / (counts[k] + 1) for k in totals}
    return (
        max(("recursive", "supervised", "contrast", "uncertainty"), key=estimates.get),
        estimates,
    )


def fit(
    net, skill, method, settings, teacher, custom, check, source=None, *, observe=None, sampling=None
):
    """Checkpoints at each promoted round. A failed round restores all LoRA factors."""
    t = perf_counter()
    work = dict(net.work)
    seed = settings["seed"]
    rng = random.Random(seed)
    teach = pairs(encode(net, skill["teach"]))
    pool = skill["practice"]
    rounds = settings["rounds"]
    old = encode(net, teacher)
    reference = net._teacher([old])[0]
    methods = ("recursive", "contrast", "warm")
    dev = assess(skill, skill["dev"], predict(net, skill, skill["dev"], method), custom)
    initial_dev = dev
    best = net.fold.snapshot()
    trace = []
    archive = {}
    verified = {}
    if method == "static":
        for item in source["rounds"]:
            for i, y in item["new"]:
                verified[i] = y
    cfg = net.config
    net.config = replace(cfg, counterfactual=0.2 if method == "contrast" else 0.0)
    try:
        for r in range(rounds):
            check()
            new = []
            reviews = []
            if method in methods and pool:
                # A repair must actually be generated. Never substitute an answer key.
                prompts = [x["prompt"] for x in pool]
                drafts = generate(net, prompts)
                initial = drafts.copy()
                first = assess(skill, pool, drafts, custom)
                missed = [i for i, ok in enumerate(first["flags"]) if not ok]
                if missed:
                    retry = generate(net, [prefix(skill) + prompts[i] for i in missed])
                    for i, y in zip(missed, retry):
                        drafts[i] = y
                checked = assess(skill, pool, drafts, custom)
                for i, ok in enumerate(checked["flags"]):
                    if ok and i not in verified:
                        try:
                            encode(net, [dict(prompt=prompts[i], answer=drafts[i])])
                        except ValueError:
                            continue
                        verified[i] = drafts[i]
                        new.append([i, drafts[i]])
                reviews = dict(
                    first=first["correct"],
                    retries=len(missed),
                    verified=checked["correct"],
                    first_pass=first["flags"],
                    final_pass=checked["flags"],
                    initial=initial,
                    attempts=drafts,
                )
            if method == "uncertainty" and pool:
                scored = []
                for i in range(0, len(pool), cfg.batch):
                    scored += entropy(net, encode(net, pool[i : i + cfg.batch]))
                order = sorted(
                    range(0, len(pool), 2), key=lambda j: -(scored[j] + scored[j + 1])
                )
                for i in order[: max(1, len(pool) // 4)]:
                    for j in (i, i + 1):
                        verified[j] = pool[j]["answer"]
                reviews = dict(label_access=len(verified), entropy=scored)
            for i in range(0, len(pool), 2):
                if i in archive or i not in verified or i + 1 not in verified:
                    continue
                group = encode(
                    net,
                    [
                        dict(prompt=pool[j]["prompt"], answer=verified[j])
                        for j in (i, i + 1)
                    ],
                )
                try:
                    divergence(group)
                except ValueError:
                    continue
                archive[i] = group
            opt = net._optimizer()
            stats = []
            draws = []
            for _ in range(settings["steps"]):
                check()
                take = min(len(archive), cfg.batch // 4)
                ids = rng.sample(sorted(archive), take)
                draws.append(ids)
                groups = [archive[i] for i in ids] + rng.choices(
                    teach, weights=sampling, k=cfg.batch // 2 - take
                )
                rng.shuffle(groups)
                batch = [row for group in groups for row in group]
                stats.append(net._step(batch, old, reference, None, len(groups), opt))
                net.work["updates"] += 1
            check()
            current = assess(
                skill, skill["dev"], predict(net, skill, skill["dev"], method), custom
            )
            norm = net.fold.relative()
            promoted = (
                value(current) > value(dev)
                and current["both"] >= dev["both"]
                and current["correct"] >= dev["correct"]
                and norm <= settings["max_norm"]
            )
            if promoted:
                dev = current
                best = net.fold.snapshot()
            elif "review_budget" not in settings or norm > settings["max_norm"]:
                net.fold.restore(best)
            # A quarantined proposal may continue past a flat exact-match round.
            # Only the best qualifying state can leave this routine.
            if observe is not None:
                observe(r + 1, best, dev, perf_counter() - t, delta(net, work))
            trace.append(
                dict(
                    round=r + 1,
                    proposed=current,
                    kept=dev,
                    promoted=promoted,
                    relative_norm=norm,
                    new=new,
                    review=reviews,
                    draws=draws,
                    archive_pairs=len(archive),
                    mean_losses=np.mean(np.array(stats), axis=0).tolist(),
                )
            )
    finally:
        net.config = cfg
        if "review_budget" in settings:
            net.fold.restore(best)
    return dict(
        dev=dev,
        initial_dev=initial_dev,
        rounds=trace,
        work=delta(net, work),
        seconds=perf_counter() - t,
        effective_norm=net.fold.relative(),
    )
