"""Evolve 6. Keep evaluation out of acquisition, selection and inheritance."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from time import perf_counter

import numpy as np
from ..learning.trainer import normalize
from .episodes import (
    assess,
    baseline,
    delta,
    encode,
    features,
    fit,
    history_choice,
    predict,
    prefix,
    value,
)
from .job import (
    FROZEN,
    _eligible,
    _key,
    _validate,
    _mount,
    _load,
    _writer,
    _commit,
    _name,
)
from .job_io import compile_rows, check_file, check_prompts
from .verification import equivalent, transaction

DEFAULT = dict(review_budget=3, max_lost=0, max_harm=0, harm_weight=2.0)
TRACKS = (
    "full",
    "reset",
    "anchor",
    "shuffled",
    "weights",
    "replay",
    "recent",
    "sft",
    "sft_replay",
)
INHERITANCE = (
    "geometry",
    "recent",
    "anchor",
    "reset",
    "replay",
    "weights",
    "examples",
    "predictive",
    "pilot_ce",
)
POLICIES = ("active", "random", "uncertainty", "fixed", "none")


def compile_task(rows, kinds, settings):
    if isinstance(rows, (str, Path)):
        with Path(rows).open(encoding="utf8") as f:
            return compile_task((json.loads(line) for line in f), kinds, settings)
    if not isinstance(kinds, dict) or not 1 <= len(kinds) <= 64:
        raise ValueError("Supply a verifier for each skill")
    probes = {k: [] for k in kinds}

    def ordinary():
        for r in rows:
            if r["role"] != "probe":
                yield r
            else:
                if r["skill"] not in probes or len(probes[r["skill"]]) >= 1024:
                    raise ValueError("Invalid probe pool")
                probes[r["skill"]].append(
                    {k: v for k, v in r.items() if k not in ("skill", "role")}
                )

    spec = compile_rows(ordinary(), kinds, settings)
    spec["schema"] = "origami.job/2"
    for s in spec["skills"]:
        s["probe"] = probes[s["name"]]
    return spec


def groups(rows):
    d = {}
    for i, r in enumerate(rows):
        d.setdefault(r["group"], []).append(i)
    return d


def identifiers(spec):
    rows = spec["protected"] + [
        r
        for s in spec["skills"]
        for k in ("teach", "practice", "dev", "test", "probe")
        for r in s[k]
    ]
    return {
        _key([kind, normalize(r[kind])]) for r in rows for kind in ("prompt", "group")
    }


def validate(spec):
    s = deepcopy(spec)
    s["schema"] = "origami.job/1"
    cfg = s.setdefault("settings", {})
    if (
        not isinstance(cfg, dict)
        or not isinstance(s.get("skills"), list)
        or len(s["skills"]) > 64
    ):
        raise ValueError("Invalid task")
    mode = cfg.pop("mode", "adaptive")
    extra = {k: cfg.pop(k, v) for k, v in DEFAULT.items()}
    strategy = cfg.pop("inheritance", "geometry")
    if strategy not in INHERITANCE or (mode == "benchmark" and strategy != "geometry"):
        raise ValueError("Invalid inheritance strategy")
    extra["inheritance"] = strategy
    if mode not in ("adaptive", "benchmark") or any(
        type(extra[k]) is not int or not 0 <= extra[k] <= 8192
        for k in ("review_budget", "max_lost", "max_harm")
    ):
        raise ValueError("Invalid mode or budgets")
    if (
        type(extra["harm_weight"]) not in (int, float)
        or not 0 <= extra["harm_weight"] <= 100
    ):
        raise ValueError("Invalid harm weight")
    for skill in s["skills"]:
        if not isinstance(skill, dict):
            raise ValueError("Use named skill objects")
        skill.pop("probe", None)
        if "incumbent" in skill:
            outputs = skill.pop("incumbent")
            if (
                not isinstance(outputs, dict)
                or set(outputs) != {r["prompt"] for r in skill.get("test", [])}
                or any(
                    y is not None and (not isinstance(y, str) or len(y) > 32768)
                    for y in outputs.values()
                )
            ):
                raise ValueError("Pin incumbent predictions by qualification prompt")
    out = _validate(s)
    if strategy in ("predictive", "pilot_ce") and (
        out["steps"] < 10 or out["rounds"] < 2
    ):
        raise ValueError(
            "Pilot policies require at least 2 rounds and 10 steps per round"
        )
    prompts = set()
    names = set()
    for part in [s["protected"]] + [
        a[k] for a in s["skills"] for k in ("teach", "practice", "dev", "test")
    ]:
        for r in part:
            prompts.add(normalize(r["prompt"]))
            names.add(normalize(r["group"]))
    for skill in spec["skills"]:
        at = skill["name"] + " probe"
        pool = skill.get("probe")
        if (
            not isinstance(pool, list)
            or len(pool) > 1024
            or (not pool and extra["review_budget"])
        ):
            raise ValueError(f"{at}: Provide a probe pool or set review_budget=0")
        for j, r in enumerate(pool):
            group = str(r.get("group", "?"))[:80] if isinstance(r, dict) else "?"
            at = f"{skill['name']} probe row {j+1}, group {group!r}"
            if (
                not isinstance(r, dict)
                or set(r) != {"group", "prompt", "answer", "change", "cost"}
                or any(
                    not isinstance(r[k], str) or not r[k].strip() or len(r[k]) > 32768
                    for k in ("group", "prompt", "answer")
                )
            ):
                raise ValueError(
                    f"{at}: Probe requires group, prompt, answer, change and cost"
                )
            if (
                type(r["cost"]) is not int
                or not 1 <= r["cost"] <= 8192
                or normalize(r["prompt"]) in prompts
                or not equivalent(skill["verifier"], r["answer"], r["answer"])
            ):
                raise ValueError(f"{at}: Invalid probe or overlapping prompt")
            prompts.add(normalize(r["prompt"]))
        for g, ids in groups(pool).items():
            at = f"{skill['name']} probe group {g[:80]!r}"
            first = pool[ids[0]]
            if (
                normalize(g) in names
                or not 2 <= len(ids) <= 16
                or first["change"] != "base"
            ):
                raise ValueError(
                    f"{at}: Distinct scenario groups of 2–16 rows must start with base"
                )
            names.add(normalize(g))
            for i in ids[1:]:
                r = pool[i]
                expected = (
                    "same"
                    if equivalent(skill["verifier"], first["answer"], r["answer"])
                    else "flip"
                )
                if r["change"] != expected or r["cost"] != first["cost"]:
                    raise ValueError(f"{at}: Contradictory scenario or cost")
    return dict(out, mode=mode, **extra)


def probe_preflight(net, spec, seen):
    high = 0
    for s in spec["skills"]:
        pool = s["probe"]
        for j in range(0, len(pool), 128):
            block = pool[j : j + 128]
            net._prompts([prefix(s) + r["prompt"] for r in block], None)
            for q, y, *_ in encode(net, block):
                if tuple(q) in seen:
                    raise ValueError("Tokenized probe collision")
                seen.add(tuple(q))
                high = max(high, len(y))
    return high


def capabilities(net, job, model):
    cfg = job.settings
    path = Path(model) / "config.json"
    info = json.loads(path.read_text()) if path.is_file() else {}
    skills = job.spec["skills"]
    required = (
        len(skills)
        * cfg["rounds"]
        * cfg["steps"]
        * (len(TRACKS) if cfg["mode"] == "benchmark" else 1)
    )
    if required > cfg["max_updates"]:
        raise ValueError(
            f"Need {required} updates. Reduce rounds/skills or raise max_updates."
        )
    for s in skills:
        custom = job.verifiers.get(s["name"])
        if custom:
            # Do not spend the label budget on unacquired probes.
            for role in ("teach", "practice", "dev"):
                for r in s[role]:
                    if custom(r["prompt"], r["answer"]) is not True:
                        raise ValueError("Checker rejects a reference in " + role)
    probe = features(net, skills[0]["teach"][:2])
    return dict(
        architecture=info.get("model_type", "unknown"),
        quantization=info.get(
            "quantization_config", info.get("quantization", "unspecified")
        ),
        hidden_width=int(probe.shape[1]),
        stop=cfg["stop"],
        tokens=cfg["tokens"],
        adapter_parameters=net.fold.count,
        required_updates=required,
        inheritance=cfg["inheritance"],
        fallback="base or review",
        review_units_per_skill=cfg["review_budget"],
    )


def harm(skill, report):
    """Pickup errors count actual unintended writes. Other tasks count wrong assertions."""
    count = 0
    for ok, y in zip(report["flags"], report["outputs"], strict=True):
        if ok or y is None:
            continue
        if skill["verifier"] == "pickup":
            try:
                count += int(bool(transaction(y)[1]))
            except ValueError:
                pass
        else:
            count += 1
    return count


def guard(serve, validate):
    if not callable(validate):
        raise ValueError("Pass a trusted per-request checker")

    def checked(name, prompts):
        check_prompts(prompts)
        answers = serve(name, prompts)
        out = []
        for p, y in zip(prompts, answers, strict=True):
            ok = False
            reason = "no completion"
            if isinstance(y, str) and y.strip():
                try:
                    ok = validate(name, p, y) is True
                    reason = "verified" if ok else "unconfirmed"
                except Exception:
                    reason = "validator error"
            out.append(
                dict(
                    action="return" if ok else "review",
                    answer=y if ok else None,
                    reason=reason,
                )
            )
        return out

    return checked


def fingerprint(net, skill):
    # Compare unordered pair axes in the original last-block input space.
    x = features(net, skill["teach"][:24]).astype(float)
    axes = x[::2] - x[1::2]
    axes /= np.maximum(1.0e-12, np.linalg.norm(axes, axis=1, keepdims=True))
    return np.round(axes, 6).tolist()


def similarity(a, b):
    x = np.asarray(a)
    y = np.asarray(b)
    return float(
        np.sum((x @ y.T) ** 2)
        / max(1e-12, np.linalg.norm(x @ x.T) * np.linalg.norm(y @ y.T))
    )


def parent(history, axes, track, seed, cfg):
    selection = cfg.get("inheritance", "geometry") if track == "full" else track
    if selection in ("reset", "sft"):
        return None
    available = [
        h
        for h in history
        if track in h["arms"]
        and _eligible(h["arms"][track]["dev"], cfg)
        and h["arms"][track]["effective_norm"] > 0
    ]
    if not available:
        return None
    if selection == "anchor":
        return available[0]
    if selection in ("recent", "sft_replay", "predictive", "pilot_ce", "examples") or (
        track == "full" and selection == "weights"
    ):
        return available[-1]
    # Shuffle the map from geometry to a still-intact parent and its matching replay.
    index = max(
        range(len(available)),
        key=lambda i: (round(similarity(axes, available[i]["axes"]), 7), i),
    )
    if track == "shuffled" and len(available) > 1:
        index = (
            index + random.Random(seed + len(history)).randrange(1, len(available))
        ) % len(available)
    return available[index]


def choose(skill, arms, track, policy, cfg, custom):
    """Rank unlabelled groups first. Only purchased groups reach the verifier."""
    pool = skill["probe"]
    names = (*FROZEN, track)
    totals = {k: value(arms[k]["dev"]) * len(skill["dev"]) / 2 for k in names}
    purchase = []
    remaining = cfg["review_budget"]
    if policy == "none":
        remaining = 0
    left = groups(pool)
    gen = random.Random(cfg["seed"] + len(pool))
    separated = set()
    while left and remaining:
        feasible = [g for g, ids in left.items() if pool[ids[0]]["cost"] <= remaining]
        if not feasible:
            break

        def priority(g):
            ids = left[g]
            patterns = {k: tuple(arms[k]["probe"][i] for i in ids) for k in names}
            if policy == "random":
                return gen.random()
            if policy == "fixed":
                return 1
            if policy == "uncertainty":
                return (
                    -sum(
                        (n / len(names)) * math.log(n / len(names))
                        for n in Counter(patterns.values()).values()
                    )
                    / pool[ids[0]]["cost"]
                )
            gain = 0.0
            for j, k in enumerate(names):
                for m in names[:j]:
                    if patterns[k] == patterns[m]:
                        continue
                    # Equal observed scores and different response patterns are high value.
                    shape = lambda p: tuple(y == p[0] for y in p[1:])
                    gain += (1 + int(shape(patterns[k]) != shape(patterns[m]))) / (
                        (1 + abs(totals[k] - totals[m]))
                        * (1 + int((k, m) in separated))
                    )
            return gain / pool[ids[0]]["cost"]

        g = max(feasible, key=priority)
        ids = left.pop(g)
        if custom and any(
            custom(pool[i]["prompt"], pool[i]["answer"]) is not True for i in ids
        ):
            raise ValueError("Checker rejects a reviewed reference")
        charge = pool[ids[0]]["cost"]
        remaining -= charge
        grades = {}
        for k in names:
            vals = [arms[k]["probe"][i] for i in ids]
            graded = assess(skill, [pool[i] for i in ids], vals, custom)
            loss = harm(skill, graded)
            score = (graded["correct"] / len(ids) + int(all(graded["flags"]))) / 2
            totals[k] += score - cfg["harm_weight"] * loss / len(ids)
            grades[k] = dict(
                correct=graded["correct"], all=all(graded["flags"]), harm=loss
            )
        for j, k in enumerate(names):
            for m in names[:j]:
                if grades[k] != grades[m]:
                    separated.add((k, m))
        purchase.append(dict(group=g, cost=charge, grades=grades))
    eligible = [k for k in names if k == "preserve" or _eligible(arms[k]["dev"], cfg)]
    winner = max(eligible, key=totals.get)
    return dict(
        choice=winner,
        scores=totals,
        spent=sum(x["cost"] for x in purchase),
        reviews=purchase,
    )


def decisions(skill, arms, cfg, custom):
    results = {
        k: choose(skill, arms, k, "active", cfg, custom)
        for k in arms
        if k not in FROZEN
    }
    if cfg["mode"] == "benchmark":
        for policy in POLICIES[1:]:
            results[policy] = choose(skill, arms, "full", policy, cfg, custom)
    return results


def action_for(selection, p, pilot):
    if not p:
        return "neither"
    if pilot:
        return pilot["action"]
    if selection in ("examples", "replay", "sft_replay"):
        return "examples"
    return "weights" if selection == "weights" else "both"


def develop(net, base, skill, history, cfg, folder, custom, check):
    if "test" in skill or "incumbent" in skill:
        raise ValueError("Sealed panels cannot enter development")
    tracks = TRACKS if cfg["mode"] == "benchmark" else ("full",)
    origin = perf_counter()
    net.fold.restore(base)
    axes = fingerprint(net, skill)
    arms = {}
    parents = {}
    for k in (*FROZEN, *tracks):
        check()
        start = perf_counter()
        work = dict(net.work)
        net.fold.restore(base)
        if k in FROZEN:
            arm = baseline(net, skill, skill["dev"], k, custom)
        else:
            p = parent(history, axes, k, cfg["seed"], cfg)
            parents[k] = p["name"] if p else None
            from .inheritance import ACTIONS, forecast

            check(cfg["steps"] * cfg["rounds"])
            selected = cfg["inheritance"] if k == "full" else k
            pilot = None
            schedule = cfg
            if p and selected in ("predictive", "pilot_ce"):
                check_file(folder, p["arms"][k])
                _mount(net, folder, p, k)
                pilot = forecast(
                    net,
                    base,
                    net.fold.snapshot(),
                    skill["teach"],
                    p["replay"],
                    cfg,
                    check,
                )
                schedule = dict(cfg, rounds=cfg["rounds"] - 1)
            action = action_for(selected, p, pilot)
            weights, examples = ACTIONS[action]
            if weights:
                check_file(folder, p["arms"][k])
                _mount(net, folder, p, k)
            teacher = p["replay"] if examples else skill["teach"][:2]
            net._plain_sft = k in ("sft", "sft_replay")
            training = skill
            if k == "sft_replay" and p:
                training = dict(skill, teach=skill["teach"] + teacher)
            try:
                arm = fit(
                    net,
                    training,
                    "supervised" if net._plain_sft else "recursive",
                    schedule,
                    teacher,
                    custom,
                    check,
                )
            finally:
                net._plain_sft = False
            arm["carry"] = action
            if pilot:
                arm["forecast"] = pilot
            arm["id"] = net.fold.identifier()
            arm["binding"] = _key([net.profile, skill["name"], k, arm["id"]])
            path = folder / (arm["binding"] + ".safetensors")
            if not path.exists():
                net.fold.export(path, audit_digest=arm["binding"])
            if net.fold.load(path, audit_digest=arm["binding"]) != arm["id"]:
                raise ValueError("Adapter failed round trip")
            arm["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        arm["probe"] = predict(net, skill, skill["probe"], k) if skill["probe"] else []
        arm.update(seconds=perf_counter() - start, work=delta(net, work))
        arms[k] = arm
    tick = perf_counter()
    choices = decisions(skill, arms, cfg, custom)
    choice, estimates = history_choice(history)
    now = perf_counter()
    return dict(
        name=skill["name"],
        arms=arms,
        order=list(arms),
        selected=choices["full"]["choice"],
        decisions=choices,
        parents=parents,
        history_choice=choice,
        estimates=estimates,
        transfer=None,
        replay=skill["teach"][:2],
        axes=axes,
        selection_seconds=now - tick,
        total_seconds=now - origin,
    )


def verify_event(skill, event, history, cfg, custom):
    arms = event["arms"]
    expected = TRACKS if cfg["mode"] == "benchmark" else ("full",)
    if set(arms) != set((*FROZEN, *expected)) or event["replay"] != skill["teach"][:2]:
        raise ValueError("Wrong strategy or rehearsal set")
    for k in expected:
        p = parent(history, event["axes"], k, cfg["seed"], cfg)
        if (p["name"] if p else None) != event["parents"][k]:
            raise ValueError("Wrong parent")
        arm = arms[k]
        selection = cfg["inheritance"] if k == "full" else k
        pilot = arm.get("forecast")
        needs = bool(p) and selection in ("predictive", "pilot_ce")
        if ("forecast" in arm) != needs or (needs and not pilot):
            raise ValueError("Wrong pilot coverage")
        if pilot:
            from .inheritance import verify

            verify(pilot, len(skill["teach"]), cfg)
            if pilot["seconds"] > arm["seconds"] or any(
                n > arm["work"].get(key, -1) for key, n in pilot["work"].items()
            ):
                raise ValueError("Uncharged pilot work")
        expected_action = action_for(selection, p, pilot)
        # Older journals did not name the action. Require it for new policies.
        if (
            k == "full"
            and selection in ("predictive", "pilot_ce", "examples", "weights")
            and "carry" not in arm
        ) or arm.get("carry", expected_action) != expected_action:
            raise ValueError("Wrong inheritance action")
        if (
            not math.isfinite(arm["effective_norm"])
            or not 0 <= arm["effective_norm"] <= cfg["max_norm"]
        ):
            raise ValueError("Invalid retained norm")
        prev = arm["initial_dev"]
        if prev != assess(skill, skill["dev"], prev["outputs"], custom):
            raise ValueError("Invalid starting score")
        seen = set()
        for step in arm["rounds"]:
            if not math.isfinite(step["relative_norm"]) or step["relative_norm"] < 0:
                raise ValueError("Invalid proposal norm")
            if step["review"]:
                pool = skill["practice"]
                rev = step["review"]
                initial = assess(skill, pool, rev["initial"], custom)
                verified = assess(skill, pool, rev["attempts"], custom)
                if (
                    initial["flags"] != rev["first_pass"]
                    or verified["flags"] != rev["final_pass"]
                    or initial["correct"] != rev["first"]
                    or verified["correct"] != rev["verified"]
                    or rev["retries"] != len(pool) - initial["correct"]
                    or any(
                        ok and y != z
                        for ok, y, z in zip(
                            initial["flags"], rev["initial"], rev["attempts"]
                        )
                    )
                ):
                    raise ValueError("Inconsistent practice feedback")
            for i, _ in step["new"]:
                if (
                    type(i) is not int
                    or not 0 <= i < len(skill["practice"])
                    or i in seen
                ):
                    raise ValueError("Invalid practice ID")
                seen.add(i)
            if len(step["draws"]) != cfg["steps"] or any(
                len(ids) != len(set(ids))
                or len(ids) > cfg["batch"] // 4
                or any(i % 2 or i not in seen or i + 1 not in seen for i in ids)
                for ids in step["draws"]
            ):
                raise ValueError("Unverified rehearsal draw")
            r = step["proposed"]
            promote = (
                value(r) > value(prev)
                and r["correct"] >= prev["correct"]
                and r["both"] >= prev["both"]
                and step["relative_norm"] <= cfg["max_norm"]
            )
            if step["promoted"] != promote or step["kept"] != (r if promote else prev):
                raise ValueError("Unreproducible promotion")
            prev = step["kept"]
    if any(len(a["probe"]) != len(skill["probe"]) for a in arms.values()) or event[
        "decisions"
    ] != decisions(skill, arms, cfg, custom):
        raise ValueError("Cannot reproduce review choices")


def archive(job, out, dest):
    if "review_budget" not in job.settings:
        raise ValueError("Need a v6 manifest")
    with _writer(out):
        d = job.verify(out)
        j = _load(out / "journal.json")
        events = list(j["previous"])
        disabled = job.disabled(out)
        for e in j["events"]:
            if e["name"] in disabled or d["released"].get(e["name"]) != "full":
                continue
            arm = e["arms"]["full"]
            if arm["effective_norm"] <= 0:
                continue
            compact = {
                k: arm[k] for k in ("binding", "id", "sha256", "effective_norm", "dev")
            }
            spec = next(s for s in job.spec["skills"] if s["name"] == e["name"])
            practice = [
                dict(spec["practice"][i], answer=y)
                for step in arm["rounds"]
                for i, y in step["new"]
            ]
            events.append(
                dict(
                    name=e["name"],
                    axes=e["axes"],
                    replay=e["replay"],
                    arms={"full": compact},
                    verified_practice=practice,
                    verifier=job.versions.get(e["name"], spec["verifier"]),
                    forced_lost=next(
                        r["forced_lost"] for r in d["skills"] if r["name"] == e["name"]
                    ),
                    source=_key(d),
                    parent=e["parents"]["full"],
                    cost=e["total_seconds"],
                    scores=[value(r["kept"]) for r in arm["rounds"]],
                )
            )
        if not events:
            raise ValueError("No enabled accepted training history")
        if len(events) > 1024:
            raise ValueError("History exceeds 1024 parents. Start a separate branch.")
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        for e in events:
            arm = e["arms"]["full"]
            f = check_file(out / "branches", arm)
            shutil.copyfile(f, dest / f.name)
            check_file(dest, arm)
        _commit(
            dest / "history.json",
            dict(
                schema="origami.history/1",
                base=d["binding"]["base"],
                backend=d["binding"]["backend"],
                rank=job.settings["rank"],
                depth=job.settings["depth"],
                tokens=job.settings["tokens"],
                stop=job.settings["stop"],
                events=events,
                seen=sorted(identifiers(job.spec) | set(j["binding"].get("seen", []))),
            ),
        )
        return [e["name"] for e in events]


def inherit(path, job, binding, folder, preflight):
    h = _load(path / "history.json")
    if (
        h["schema"] != "origami.history/1"
        or any(binding[k] != h[k] for k in ("base", "backend"))
        or any(job.settings[k] != h.get(k) for k in ("rank", "depth", "tokens", "stop"))
    ):
        raise ValueError("Incompatible training history")
    if identifiers(job.spec).intersection(h["seen"]) or {
        e["name"] for e in h["events"]
    }.intersection(s["name"] for s in job.spec["skills"]):
        raise ValueError("Repeated skill, prompt or scenario across jobs")
    if (
        not 1 <= len(h["events"]) <= 1024
        or len({e["name"] for e in h["events"]}) != len(h["events"])
        or any(not _name(e["name"]) or set(e["arms"]) != {"full"} for e in h["events"])
    ):
        raise ValueError("Invalid parent set")
    for e in h["events"]:
        arm = e["arms"]["full"]
        f = check_file(path, arm)
        if not preflight:
            if not (folder / f.name).exists():
                shutil.copyfile(f, folder / f.name)
            check_file(folder, arm)
    binding.update(prior=_key(h), seen=h["seen"])
    return h["events"]


def from_feedback(items, probe=None):
    """Flatten verified failure/correction logs. The caller assigns independent splits.

    One record per paired case, with two prompts and their authoritative targets.
    An optional probe generator yields (prompt, answer, change) from probe rows.
    """
    if isinstance(items, (str, Path)):
        with Path(items).open(encoding="utf8") as f:
            yield from from_feedback((json.loads(line) for line in f), probe)
        return
    for item in items:
        role = item["role"]
        common = dict(skill=item.get("skill"), role=role, group=item["group"])
        if role == "probe":
            variants = probe(deepcopy(item)) if probe is not None else item["variants"]
            for j, variant in enumerate(variants):
                if j >= 16:
                    raise ValueError("At most 16 variants per group")
                yield dict(
                    common,
                    prompt=variant["prompt"],
                    answer=variant["answer"],
                    change=variant["change"],
                    cost=item.get("cost", 1),
                )
        else:
            for field in ("case", "counterfactual"):
                record = item[field]
                yield dict(
                    common, prompt=record["prompt"], answer=record["verified_answer"]
                )


def validate_replay(net, previous, checks):
    for event in previous:
        if len(event["replay"]) != 2:
            raise ValueError("Need one inherited contrast pair")
        from ..learning.generative import divergence

        divergence(encode(net, event["replay"]))
        a = np.asarray(event["axes"])
        if (
            a.ndim != 2
            or a.shape[1] != checks["hidden_width"]
            or not 1 <= len(a) <= 12
            or not np.isfinite(a).all()
        ):
            raise ValueError("Incompatible parent geometry")


def check_previous(path, journal):
    binding = journal["binding"]
    if bool(journal["previous"]) != ("prior" in binding):
        raise ValueError("Unexpected training history")
    for e in journal["previous"]:
        check_file(path / "branches", e["arms"]["full"])


def compare_incumbent(s, trial, cfg, custom=None):
    """A frozen local parser or existing production predictions can veto release."""
    base = assess(
        s, s["test"], [s["incumbent"][r["prompt"]] for r in s["test"]], custom
    )
    lost = sum(x and not y for x, y in zip(base["flags"], trial["flags"], strict=True))
    passed = (
        trial["correct"] > base["correct"]
        and trial["both"] >= base["both"]
        and lost <= cfg["max_lost"]
        and harm(s, trial) <= harm(s, base)
    )
    return dict(
        beats_incumbent=passed, incumbent_correct=base["correct"], incumbent_lost=lost
    )
