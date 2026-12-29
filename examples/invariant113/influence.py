"""Conditional leave-one-review-out effects. No verdicts are bought for this analysis."""

from pathlib import Path
import sys
import numpy as np
from inputs import check, setup, load, verify_file, MODELS, get, measure, write
from origami.nexus.invariant import geometry
from origami.nexus.experience import key


def effects(source, root, name, raw):
    fresh = root / "fresh"
    fit = load(root / "policies" / (name + ".json"))
    m, _, groups, answers, read, _, _ = setup(source, fresh, name)
    if fit["receipt"]["decision"] != "discover_views":
        return dict(abstained=True)
    bank = measure([p for g in groups for p in g], read, m.weights)
    g = geometry(m._anchors, m.weights, bank, groups, m._isolation)
    labels = {q["index"]: q["outcome"] for q in fit["receipt"]["trace"]}
    rows = get(fresh, "sealed")
    prompts = [c["prompt"] for r in rows for c in r["cases"]]
    rep = get(fresh, "repeat")
    x, b, d = measure(prompts + [r["prompt"] for r in rep], read, m.weights)
    y = raw["y"]
    cell = raw["cell"]
    family = raw["family"]
    new = np.isin(cell, ["new_a", "new_b"])
    n = len(cell)

    def robust(z):
        return np.logical_and.reduce(
            [z[:n][cell == c].reshape(-1, 2).all(1) for c in ("new_a", "new_b")]
        )

    def correct(t):
        return y * raw["8_" + t] > 0

    def changes(a, r):
        return [int((a & ~r).sum()), int((~a & r).sum())]

    actual = correct("transfer")
    parent = correct("static")
    full = correct("full")
    frozen = correct("frozen")
    feasible = frozen | full

    def order(t):
        return [t[:n][cell == c] for c in ("new_a", "new_b")]

    def mixed(indices, y, b, d):
        # Both rows have one viable endpoint, but require different choices.
        r = (b * y > 0)[indices]
        s = ((b + d) * y > 0)[indices]
        return (r & ~s).any(1) & (s & ~r).any(1)

    clash = mixed(np.stack(order(np.arange(len(y))), axis=1), y, b, d)
    table = []
    for i, verdict in labels.items():
        alt = {k: a for k, a in labels.items() if i != k}
        receiver, info = g.solution(alt)
        check(receiver is not None)
        hit = y * (b + d * receiver.strength(x)) > 0
        j = next(j for j, row in enumerate(rep) if row["origin"] == key(groups[i][0]))
        check(raw["order"][j] == i and answers[groups[i][0]] == verdict)
        table.append(
            dict(
                index=i,
                robust=changes(robust(actual), robust(hit)),
                individual=changes(actual[:n][new], hit[:n][new]),
                old=changes(actual[:n][cell == "old"], hit[:n][cell == "old"]),
                same=changes(actual[n + j : n + j + 1], hit[n + j : n + j + 1]),
            )
        )

    def on_forms(hit):
        familiar = hit[:n][cell == "familiar"]
        a, b = order(hit)
        return dict(
            any_form=int((a | b).sum()),
            familiar_only=int((familiar & ~(a & b)).sum()),
            all_three=int((a & b & familiar).sum()),
            only_new=int((~familiar & a & b).sum()),
            both_mixed=int((a & b & clash).sum()),
            complete_mixed=int((robust(hit) & clash.reshape(-1, 2).any(1)).sum()),
        )

    opportunities = robust(feasible) & ~robust(parent)
    diagnostics = {}
    for k in (
        "static",
        "frozen",
        "full",
        "transfer",
        "augment",
        "uncertainty",
        "active112",
        "no_penalty",
        "shuffled",
        "one_view",
        "variance",
        "unprotected",
        "random",
        "ridge_transfer",
        "ridge_uncertainty",
    ):
        z = correct(k)
        diagnostics[k] = dict(
            **on_forms(z),
            recoverable_fixed=int((robust(z) & opportunities).sum()),
            recovered_old=int(((z & ~parent)[:n] & (cell == "old")).sum()),
            changes_old=changes(z[:n][cell == "old"], parent[:n][cell == "old"]),
        )
    # Family names plus direction of change on each form allow comparison of grounded tasks.
    rows = {}
    for label in np.unique(family):
        parts = {}
        for c in ("old", "new_a", "new_b", "familiar", "cold_a", "cold_b"):
            mask = (family == label) & (cell == c)
            if mask.any():
                parts[c] = changes(actual[:n][mask], parent[:n][mask])
        rows[str(label)] = parts
    return dict(
        mixed=int(clash.sum()),
        possible=on_forms(feasible),
        details=diagnostics,
        families=rows,
        conditional=table,
    )


if __name__ == "__main__":
    source, root = map(Path, sys.argv[1:])
    for path, file in [("policies", "fit.lock"), ("results", "results.lock")]:
        pins = load(root / path / file)
        for k in pins:
            verify_file(root / path / k, pins)
    output = {}
    for name in MODELS:
        with np.load(root / "results" / (name + ".npz"), allow_pickle=False) as raw:
            output[name] = effects(source, root, name, dict(raw))
    write(root / "influence.json", output)
