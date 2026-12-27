"""Deterministic paired scoring. Run only after saving blind predictions."""

import hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from skills import assignments, SKILLS, LABELS
from origami.evolve.scope78 import _consensus


def read(f):
    return json.loads(f.read_text())


def score(folder, panel):
    b = read(folder / "blind.json")
    if (
        hashlib.sha256((panel / "messages.json").read_bytes()).hexdigest()
        != b["messages_sha256"]
    ):
        raise ValueError("Mismatch")
    key = read(panel / "key.json")
    from challenge import build

    if json.loads(json.dumps(build())) != [
        [q, k] for q, k in zip(read(panel / "messages.json"), key, strict=True)
    ]:
        raise ValueError("Wrong key")
    gold = [k[2] for k in key]
    target = assignments(0)[1] | assignments(1)[1]
    avail = b["probes"]
    if set(avail) != set(target):
        raise ValueError("Missing identities")

    def value(p, vals):
        if p < 2:
            return None
        if p < 5:
            return vals[p - 2]
        i, j = [(0, 1), (0, 2), (1, 2)][p - 5]
        return None if vals[i] is None or vals[j] is None else vals[i] == vals[j]

    probes = {
        who: [_consensus(d.get(k, []), 1.0) for k in SKILLS] for who, d in avail.items()
    }
    fidelity = Counter()
    for who, asked in target.items():
        for k, v, w in zip(SKILLS, asked, probes[who]):
            fidelity["total"] += 1
            if k not in avail[who]:
                fidelity["unavailable"] += 1
            elif w is None:
                fidelity["deferred"] += 1
            elif w == v:
                fidelity["correct"] += 1
            else:
                fidelity["wrong"] += 1

    def outcome(p, who):
        return value(p, probes[who])

    def stats(pred):
        if len(pred) != len(key):
            raise ValueError("Lost rows")
        counts = Counter()
        cuts = Counter()
        family = np.zeros(16)
        for j, (p, (g, kind, y, site)) in enumerate(zip(pred, key)):
            family[g] += int(p == y)
            cuts[kind] += int(p == y)
            counts["exact"] += int(p == y)
            counts["bad_activation"] += int(p >= 2 and p != y)
            counts["abstain"] += int(p == 1)
            if y == 0:
                counts["handoff"] += int(p == 0)
            if y < 2:
                counts["outside"] += int(p >= 2)
            if site is not None:
                base = b["base"][j]["answer"] == LABELS[site]
                counts["base_facts"] += base
                counts["retained_facts"] += int(base and p == 0)
                counts["intercepted_facts"] += int(p >= 2)
                continue
            if y < 2:
                continue
            for who, labels in target.items():
                got = outcome(p, who)
                correct = value(y, labels)
                counts["tasks"] += 1
                counts["covered"] += int(got is not None)
                counts["verified"] += int(y == p and correct == got)
                counts["coincidence"] += int(p != y and correct == got)
                counts["incorrect"] += int(got is not None and got != correct)
                counts["unavailable"] += int(
                    p >= 2
                    and any(
                        SKILLS[i] not in avail[who]
                        for i in (
                            [(p - 2)] if p < 5 else [(0, 1), (0, 2), (1, 2)][p - 5]
                        )
                    )
                )
                counts["verified_" + kind] += int(y == p and correct == got)
        return dict(counts, types=dict(cuts)), family / 15

    live = []
    observed = Counter()
    for j, row in enumerate(b["live"]):
        p = row["plan"]
        who = row["who"]
        r = row["result"]
        y = gold[j]
        live.append(p)
        observed["batch_disagreements"] += int(p != b["controls"]["scope"][j])
        observed["read_mismatches"] += int(r["answer"] != outcome(p, who))
        if y >= 2:
            observed["usable"] += int(y == p and r["answer"] == value(y, target[who]))
            observed["committed"] += int(r["answer"] is not None)
            observed["wrong_value"] += int(
                r["answer"] is not None and r["answer"] != value(y, target[who])
            )
        else:
            observed["false_commit"] += int(r["answer"] is not None)
            observed["false_probe"] += int(bool(r["reads"]))
    pred = dict(
        b["controls"],
        live=live,
        preserve=[0] * len(gold),
        delivery=[2] * len(gold),
        oracle=gold,
    )
    measures = {}
    families = {}
    for name, values in pred.items():
        measures[name], families[name] = stats(values)
    draws = np.random.default_rng(7801).integers(0, 16, (10000, 16))
    for name, x in families.items():
        measures[name]["scope_minus_method"] = (
            np.quantile((families["scope"] - x)[draws].mean(1), [0.025, 0.975])
            .round(5)
            .tolist()
        )
    reg = b["regression"]
    ret = Counter()
    for j, p in enumerate(reg["plans"]):
        correct = reg["base"][j]["answer"] == LABELS[j % 2]
        ret["base"] += int(correct)
        ret["retained"] += int(p == 0 and correct)
        ret["preserved"] += int(p == 0)
        ret["abstain"] += int(p == 1)
        ret["intercept"] += int(p >= 2)
    return dict(
        fidelity=dict(fidelity),
        scope=measures,
        live=dict(observed),
        regression=dict(ret),
        drift=sum(a != v for a, v in zip(b["base"], b["after"], strict=True)),
        cost=b["cost"],
    )


if __name__ == "__main__":
    print(json.dumps(score(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
