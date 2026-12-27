"""Reconstruct every decision without another model call."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np
from origami.evolve.nexus import _read, _atomic, digest
from origami.evolve.intrinsic_verify import (
    _views,
    _METHODS,
    _validate,
    _scores,
    _restriction,
    _vote,
    _core,
    _observation_key,
    _opposite,
)
from origami.evolve.correction import CorrectionPolicy
from freeze16 import fit

MODES = (
    *_METHODS,
    "native",
    "ungated",
    "direct",
    "rotate",
    "no_reread",
    "legacy",
    "ungated_direct",
    "any_task",
)
PARTS = ("role", "simple", "new", "decoy", "position", "ambiguous", "external")


def decisions(rows, observations, cfg, prev):
    legacy = prev.signals([r["features"] for r in observations])["checked"]
    if prev.state != cfg["state"] or prev.settings["checked"][0] != 18:
        raise ValueError("Incompatible 1.5 comparator")
    result = []
    for obj, r, l in zip(rows, observations, legacy, strict=True):
        p = obj["prompt"]
        plan = _views(p)
        pair = plan["pair"]
        if (
            r["prompt"] != digest(p)
            or r["view"] != _observation_key(plan)
            or digest(p) in cfg["seen"]
            or r["view"] in cfg["views"]
            or digest(p) in prev.seen
        ):
            raise ValueError("Equivalent, seen or wrong input")
        value = _scores(plan, r, cfg)
        short = None
        core = _core(p)
        if bool(core) != bool(r["short"]):
            raise ValueError("Lost reread")
        if core:
            alt = _views(core)
            if (
                _observation_key(alt) != r["short"]["view"]
                or r["short"]["view"] in cfg["views"]
            ):
                raise ValueError("Reread mismatch")
            short = _scores(alt, r["short"], cfg)
        base = _opposite(plan, r["native"])
        if r["base"] != base or r["dose"] != (18 if base == pair[1] else -18):
            raise ValueError("Recorded action does not oppose the base")
        if r["native"]["relative"] != 0 or not all(
            0 <= r[k]["relative"] <= 0.129 for k in ("edited", "rotation")
        ):
            raise ValueError("Displacement exceeded bound")
        # The operational API defaults to records. Use transfer on the external
        # stress test. This is always reported separately from record support.
        reason = _restriction(p, plan, "transfer")
        proposal = {}
        final = {}
        flags = {}
        for method in MODES:
            if method == "native":
                sign, why = 0, "original"
            elif method == "legacy":
                # Only the original valid-code branch of 1.5 is comparable.
                sign = int(np.sign(l)) if abs(l) > prev.settings["checked"][1] else 0
                why = "legacy"
            elif method == "any_task":
                sign, why = _vote("intrinsic", value, short, cfg)
            elif reason:
                sign, why = 0, reason
            elif method in ("ungated", "ungated_direct"):
                sign, why = int(np.sign(value["pooled"])), "pooled"
            else:
                key = method if method in _METHODS else "intrinsic"
                sign, why = _vote(
                    key, value, None if method == "no_reread" else short, cfg
                )
            choice = pair[int(sign < 0)] if sign else None
            proposal[method] = choice
            answer = base
            if choice and choice != base:
                action = r["rotation" if method == "rotate" else "edited"]["text"]
                if method in ("direct", "ungated_direct") or action == choice:
                    answer = choice
                    why = "correct"
                else:
                    why = "decoder_rejected"
            elif choice:
                why = "agree"
            flags[method] = why
            final[method] = answer
        result.append(
            dict(
                native=r["native"]["text"],
                base=base,
                valid=r["native"]["text"] in pair,
                proposal=proposal,
                answer=final,
                status=flags,
                score=value,
                short=short,
                default_skip=_restriction(p, plan, "records"),
            )
        )
    return result


def counts(rows, out, part, method, restricted):
    idx = [
        i
        for i, r in enumerate(rows)
        if r["task"] == part
        or (part == "role" and r["task"] in ("simple", "new", "decoy"))
    ]
    if not idx:
        raise ValueError("Empty group")
    families = sorted({rows[i]["family"] for i in idx})
    delta = Counter()
    c = Counter()
    actual = {}
    complete = {}
    for i in idx:
        item = rows[i]
        r = out[i]
        eligible = restricted or r["valid"]
        orig = r["base"] if restricted else r["native"]
        action = r["answer"][method] if eligible else orig
        target = item["answer"]
        known = target is not None
        proposed = r["proposal"][method] if eligible else None
        ask = bool(proposed and proposed != orig)
        pre = known and orig == target
        post = known and action == target
        c.update(
            dict(
                total=1,
                eligible=int(eligible),
                old=int(pre),
                new=int(post),
                errors=int(known and eligible and not pre),
                flags=int(ask),
                false_flags=int(ask and pre),
                repairs=int(post and not pre),
                losses=int(pre and not post),
                changed=int(action != orig),
                unsupported=int(bool(r["default_skip"])),
                accepted_correct=int(known and proposed == orig and pre),
                endorsed_wrong=int(known and eligible and proposed == orig and not pre),
                sign_right=int(known and proposed and proposed == target or False),
                sign_total=int(bool(proposed)),
            )
        )
        delta[item["family"]] += int(post) - int(pre)
        actual[i] = action
        complete.setdefault(item["case"], []).append((pre, post))
    c["perfect"] = sum(all(b for _, b in g) for g in complete.values())
    c["old_perfect"] = sum(all(a for a, _ in g) for g in complete.values())
    c["sets"] = len(complete)
    if part in ("role", "simple", "decoy", "new", "external"):
        rev = 1 if part == "external" else 4
        prior = []
        for i in idx:
            p = rows[i]["prompt"].splitlines()
            q = "\n".join([p[1], p[0], *p[2:]])
            prior.append(q)
        lookup = {rows[i]["prompt"]: i for i in idx}
        for i, swapped in zip(idx, prior, strict=True):
            j = lookup[swapped]
            if i >= j:
                continue
            if rows[i]["answer"] != rows[j]["answer"]:
                raise ValueError("Pair label mismatch")
            if not restricted and not (out[i]["valid"] and out[j]["valid"]):
                continue
            y = rows[i]["answer"]
            old = (out[i]["base"], out[j]["base"])
            new = (actual[i], actual[j])
            c.update(
                dict(
                    pairs=1,
                    before_switch=int(old[0] != old[1]),
                    switches=int(new[0] != new[1]),
                    fixed_pairs=int(old[0] != old[1] and new == (y, y)),
                    wrecked=int(old == (y, y) and new != (y, y)),
                )
            )
    return dict(**c, units=[delta[j] for j in families])


def interval(a, b=None):
    units = np.array(a["units"], float)
    if b:
        units -= np.asarray(b["units"])
    n = len(units)
    if n not in DRAWS:
        DRAWS[n] = np.random.default_rng(16071).integers(0, n, size=(20000, n))
    vals = units[DRAWS[n]].sum(1)
    return (
        np.r_[units.sum(), np.quantile(vals, [0.025, 0.975])] * 100 / a["total"]
    ).tolist()


DRAWS = {}


def score(root, prior, model):
    rows = _read(root / "challenge.json")["rows"]
    raw = _read(root / (model + "-evaluation.json"))
    cfg = _read(root / (model + "-policy.json"))
    _validate(cfg, raw["state"])
    if cfg != fit(root, model) or raw["inputs"] != digest(rows):
        raise ValueError("Policy or input mismatch")
    prev = CorrectionPolicy.load(
        prior / "calibrate" / (model + "-stock") / "control.json"
    )
    detail = decisions(rows, raw["rows"], cfg, prev)
    report = {}
    for lane in ("original", "restricted"):
        report[lane] = {}
        for part in PARTS:
            methods = {
                m: counts(rows, detail, part, m, lane == "restricted") for m in MODES
            }
            for m, v in methods.items():
                v["gain"] = interval(v)
                v["increment"] = interval(methods["intrinsic"], v)
            report[lane][part] = methods
    body = dict(
        inputs=digest(rows),
        state=cfg["state"],
        policy=digest(cfg),
        predictions=detail,
        report=report,
    )
    path = root / (model + "-results.json")
    if path.exists():
        if _read(path) != body:
            raise ValueError("Reanalysis disagrees")
    else:
        _atomic(path, body)
    for key in PARTS:
        t = report["original"][key]["intrinsic"]
        print(
            model,
            key,
            *[
                t[k]
                for k in (
                    "total",
                    "old",
                    "errors",
                    "flags",
                    "false_flags",
                    "repairs",
                    "losses",
                    "changed",
                )
            ],
            np.round(t["gain"], 2),
        )


if __name__ == "__main__":
    score(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
