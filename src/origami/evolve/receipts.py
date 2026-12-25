"""Compatibility, accounting and diagnostics for unified RSI runs."""

from collections import Counter
from contextlib import contextmanager
import json
from .artifacts import write_once
from hashlib import sha256
from pathlib import Path
import math
from .evidence import digest_report


@contextmanager
def record_failures(dest):
    """Reserve a private destination before opening weights. Do not persist exception text."""
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    state = {"stage": "open"}
    try:
        yield state
    except Exception as exc:
        problem = (
            "missing_baseline"
            if str(exc).startswith("Each protected skill needs")
            else "failed"
        )
        payload = dict(state, error=type(exc).__name__, problem=problem)
        try:
            write_once(
                dest / "failure.json", json.dumps(payload, allow_nan=False).encode()
            )
        except (OSError, ValueError, TypeError):
            pass
        raise


def _skill_digest(directory):
    path = Path(directory) / "skill.safetensors"
    if not path.exists():
        return None
    h = sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def manifest(folder, decision, report):
    return dict(
        schema="origami.rsi.receipt.1",
        identity=decision["identity"],
        decision_sha256=digest_report(decision),
        report_sha256=digest_report(report),
        skill_sha256=_skill_digest(folder),
    )


def check_metadata(task, d, r, cfg, check):
    from .rsi import MODES, PLANS

    mode = d["mode"]
    check(mode in MODES and bool(cfg.candidates) == (mode == "search"))
    strategy = "planned_" + PLANS[mode] if mode in PLANS else mode
    check(
        r.get("guidance", {}).get("strategy")
        == (None if mode in ("search", "supervised") else strategy)
    )
    check(("planning" in r) == (mode in PLANS))
    check(
        type(d["seconds"]) in (int, float)
        and math.isfinite(d["seconds"])
        and d["seconds"] >= 0
    )
    check(
        type(d["promoted_rounds"]) is int
        and d["promoted_rounds"] == sum(x["promoted"] for x in r["rounds"])
    )
    check(
        d["protection"]
        == ("example" if task._binary and task._binary["demo"] else "provided")
    )
    if "identity" in d:
        identity = d["identity"]
        check(
            identity["mode"] == mode
            and identity["seed"] == cfg.seed
            and identity["backend"] == r["backend"]
        )
        for field in ("seed", "steps", "rounds", "candidates"):
            check(
                type(identity[field]) is int and identity[field] == getattr(cfg, field)
            )
        check(identity["review_budget"] == r.get("guidance", {}).get("budget", 0))
        check(identity.get("inquiry") == r.get("guidance", {}).get("inquiry"))
        check(r["rsi_identity_sha256"] == digest_report(identity))
        check(
            all(
                "practice" in row["training"]
                for row in r["rounds"]
                if "training" in row
            )
        )
        if cfg.transfer_guard != "margin":
            check(all("emission" in panel for panel in r["transfer"].values()))
        check(d["learning"] == learning(r) and d["warnings"] == warnings(task, d, r))
    if mode in PLANS:
        check(d["alternatives"][PLANS[mode]] == d["forecast"])
        check(d["forecast_seconds"] == r["planning"]["seconds"])


def learning(r):
    rounds = []
    for row in r["rounds"]:
        s = row["search"]
        a = s["counts"]
        t = row["retained"]["target"]
        review = row.get("review", {})
        rounds.append(
            dict(
                round=row["round"],
                generated=a.get("generated", 0),
                greedy_correct=a.get("greedy_correct", 0),
                recovered=a.get("recovered", 0),
                reviewed_pairs=review.get("reviewed", 0),
                confirmed_pairs=review.get("confirmed", 0),
                archive=s["archive"],
                **row.get("training", {}).get("practice", dict(draws=0, distinct=0)),
                promoted=row["promoted"],
                retained_validation={
                    k: t[k] for k in ("correct", "n", "lost", "gained")
                },
            )
        )
    return dict(
        rounds=rounds,
        planning_gradients=r.get("planning", {}).get("gradients", 0),
        planning_seconds=r.get("planning", {}).get("seconds", 0),
        updates=r["work"]["updates"],
        fit_positions=r["work"]["fit_positions"],
        decode_positions=r["work"]["decode_positions"],
        test=r["audit"]["target"],
    )


def distribution(rows, labels):
    def profile(key):
        seen = set()
        choices = Counter()
        semantics = Counter()
        for row in rows:
            if row["panel"] != "target":
                continue
            reverse = row["pair"] in seen
            seen.add(row["pair"])
            y = row[key]
            if y in ("A", "B"):
                choices[y] += 1
                semantics[labels["AB".index(y) ^ reverse]] += 1
            else:
                choices["invalid"] += 1
        return dict(
            letters=dict(choices),
            actions=dict(semantics),
            collapse=bool(len(semantics) == 1 and not choices["invalid"]),
            constant_letter=bool(len(choices) == 1 and not choices["invalid"]),
        )

    return dict(original=profile("original"), retained=profile("deployed"))


def warnings(task, meta, report):
    out = task.inspect()["warnings"]
    for name, stat in report["audit"].items():
        if name != "target" and stat["initial"] < stat["n"]:
            out.append(
                f"Frozen baseline for {name} covered {stat['initial']} of {stat['n']} prompts. Inspect the misses before claiming preservation."
            )
    for layout, profiles in meta.get("outputs", {}).items():
        for side, p in profiles.items():
            if p["collapse"]:
                out.append(
                    f"Semantic collapse on {layout} ({side}): every answer selects {next(iter(p['actions']))}."
                )
            if p["constant_letter"]:
                out.append(f"Constant letter on {layout} ({side}).")
    for name, panel in report.get("transfer", {}).items():
        em = panel.get("emission", {})
        if em.get("mismatches"):
            out.append(
                f"Scored and emitted tokens differ on {name}. Check batch shape and precision."
            )
        if em.get("near_ties"):
            out.append(f"Near-tie on {name} (absolute scored margin <= 0.1).")
    return out
