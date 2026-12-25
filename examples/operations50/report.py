"""Regrade a sealed dispatch study. Uses saved output strings, no new model calls."""

from __future__ import annotations
import argparse, itertools, json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from origami import EvolveJob
from origami.evolve.episodes import EXPERTS, history_choice
from tasks import make, SKILLS


def grammar(prompt):
    """Handwritten reference for this particular request language. No answer access."""
    text = prompt.split(". ", 1)[1].split("\n")[0]
    names = re.findall(r"\b[A-Z]\b", text)
    if "unknown" in text:
        return "ask"
    if "pending" in text:
        return "wait"
    if "Transfer" in text or "Switch order" in text or " then " in text:
        return "drop " + names[0] + ";book " + names[1]
    if "Old order" in text:
        return "move " + names[-1]
    return ("drop " if "Cancel" in text or "Drop" in text else "book ") + names[-1]


def apply(output):
    # Independent full-state implementation for the different-customer actions in this study.
    if not output:
        return None
    if output in ("ask", "wait"):
        return (output, {})
    commands = output.split(";")
    if len(commands) > 4:
        return None
    state = {}
    for call in commands:
        pair = call.strip().split(" ")
        if len(pair) != 2 or not re.fullmatch("[A-Z]", pair[1]) or pair[1] in state:
            return None
        effect = {"book": 1, "schedule": 1, "cancel": 2, "drop": 2, "move": 3}.get(
            pair[0]
        )
        if effect is None:
            return None
        state[pair[1]] = effect
    return ("apply", state)


def normalize_aliases(text):
    # Exploratory, post-hoc diagnostic. Never used in the gate or primary scores.
    if not text:
        return None
    return re.sub(r"\breserve\b", "book", text)


def tally(rows, outputs):
    c = Counter()
    flags = []
    for r, x in zip(rows, outputs, strict=True):
        want = apply(r["answer"])
        got = apply(x)
        if want is None:
            raise ValueError("Bad reference")
        flags.append(got == want)
        c["rows"] += 1
        c["correct"] += int(flags[-1])
        c["missing"] += int(x is None)
        c["invalid"] += int(got is None and x is not None)
        c["wrong_write"] += int(
            bool(got and any(want[1].get(k) != v for k, v in got[1].items()))
        )
        c["noop"] += int(bool(got and got[0] in ("wait", "ask")))
        c["alias_correct"] += int(apply(normalize_aliases(x)) == want)
    c["pairs"] = sum(a and b for a, b in zip(flags[::2], flags[1::2]))
    return c, flags


def effect(x):
    a = np.array(x, dtype=float)
    rng = np.random.default_rng(413)
    dist = rng.choice(a, (20000, len(a))).mean(1)
    sign = np.array(list(itertools.product((-1, 1), repeat=len(a))))
    return dict(
        stages=a.tolist(),
        mean=a.mean(),
        interval=np.percentile(dist, [2.5, 97.5]).tolist(),
        p=float(np.mean(np.abs((a * sign).mean(1)) >= abs(a.mean()) - 1e-10)),
    )


def build(paths):
    totals = defaultdict(lambda: defaultdict(Counter))
    stage = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    decisions = []
    expenses = defaultdict(Counter)
    for root in paths:
        seed = json.loads((root / "journal.json").read_text())
        events = seed["events"]
        job = next(
            EvolveJob(make(n))
            for n in (42, 73)
            if EvolveJob(make(n)).fingerprint == seed["binding"]["job"]
        )
        d = job.verify(root)
        fixed = history_choice(events[:3])[0]
        counts.update(
            {
                "seconds": seed["elapsed"],
                "protected": d["protected_correct"],
                "enabled": len(d["released"]),
                **seed["work"],
            }
        )
        if root.with_suffix(".log").exists():
            for line in root.with_suffix(".log").read_text().splitlines():
                if not line.startswith("{"):
                    continue
                receipt = json.loads(line)
                counts["peak_bytes"] = max(
                    counts["peak_bytes"], receipt.get("peak_bytes", 0)
                )
                if "replayed" in receipt:
                    counts["replay_seconds"] += receipt["seconds"]
                    counts["replay_checks"] += sum(receipt["replayed"])
        record = dict(
            run=root.name,
            fixed=fixed,
            chosen=[],
            approved=d["released"],
            history=[],
            outcomes={},
        )
        for i, (e, s, row) in enumerate(
            zip(events, job.spec["skills"], d["skills"], strict=True)
        ):
            arms = row["arms"]
            choices = dict(
                history=e["history_choice"],
                fixed=fixed,
                selected=e["selected"],
                routed=d["released"].get(s["name"], "preserve"),
            )
            record["history"].append(e["history_choice"])
            record["chosen"].append(e["selected"])
            for k, a in e["arms"].items():
                cost = expenses[k]
                cost.update(
                    dict(
                        dev_seconds=a["seconds"],
                        test_seconds=row["seconds"][k],
                        fits=1,
                        **a["work"],
                    )
                )
                for t in a.get("rounds", []):
                    rev = t["review"]
                    if rev:
                        cost["label_lookups"] += rev.get("label_access", 0)
                        cost["reviews"] += len(rev.get("first_pass", [])) * 2
                        cost["retries"] += rev.get("retries", 0)
                        cost["initial_correct"] += rev.get("first", 0)
                        cost["unique_verified"] += len(t["new"])
                    cost["practice_draws"] += sum(map(len, t["draws"]))
                    cost["promoted"] += int(t["promoted"])
            counts["forced_protected_loss"] += row["forced_lost"]
            counts["forced_protected_total"] += d["protected_correct"]
            for old in row["prior"].values():
                counts["earlier_loss"] += old["lost"]
                counts["earlier_correct"] += old["before"]
                if row["accepted"]:
                    counts["approved_loss"] += old["lost"]
                    counts["approved_before"] += old["before"]
            rows = s["test"]
            methods = {**{a: a for a in arms}, **choices, "grammar": None}
            for name, k in methods.items():
                outputs = (
                    arms[k]["outputs"] if k else [grammar(r["prompt"]) for r in rows]
                )
                c, flags = tally(rows, outputs)
                if k and flags != arms[k]["flags"]:
                    raise ValueError("Independent grading disagreed")
                c["lost"] = sum(
                    x and not y for x, y in zip(arms["preserve"]["flags"], flags)
                )
                c["fixed_errors"] = sum(
                    y and not x for x, y in zip(arms["preserve"]["flags"], flags)
                )
                for scope in ["all", root.name.split("-")[0], s["name"]] + (
                    ["late", root.name] if i >= 3 else []
                ):
                    totals[scope][name].update(c)
                if i >= 3:
                    stage[s["name"]][name].append(c["pairs"] / 8)
                if "warm" in arms and name in ("warm", "recursive"):
                    totals["matched"][name].update(c)
                record["outcomes"].setdefault(name, []).append(
                    [c["correct"], c["pairs"]]
                )
        decisions.append(record)
    comparisons = {}
    for l, r in [
        ("history", "recursive"),
        ("history", "fixed"),
        ("recursive", "static"),
        ("recursive", "supervised"),
        ("warm", "recursive"),
    ]:
        if all(len(stage[n][l]) == len(stage[n][r]) for n in SKILLS[3:]):
            comparisons[l + "-" + r] = effect(
                [float(np.mean(stage[n][l]) - np.mean(stage[n][r])) for n in SKILLS[3:]]
            )
    return dict(
        total=counts,
        panels=totals,
        comparisons=comparisons,
        costs=expenses,
        decisions=decisions,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    print(json.dumps(build(p.parse_args().roots), indent=2))
