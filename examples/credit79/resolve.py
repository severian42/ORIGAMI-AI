"""Post-hoc, authorized probe analysis. See EVOLVE79_RESULTS for scope and limitations."""

from collections import defaultdict
from pathlib import Path
import sys, json
import numpy as np
from evaluate import build, cases, read, DEPS, SKILLS, _minimal
from origami.evolve.scope78 import _consensus


def limit(features, success):
    """Empirical upper bound on fixes with one deterministic action per equal trace."""
    groups = defaultdict(list)
    for i in np.flatnonzero(~success[:, 0]):
        groups[features[i].astype(np.float32).tobytes()].append(i)
    ceiling = 0
    conflicts = 0
    for idx in groups.values():
        profile = success[idx]
        best = int(profile.sum(0).max())
        ceiling += best
        conflicts += int(best < profile.any(1).sum())
    return {
        "classes": len(groups),
        "conflicting_classes": conflicts,
        "ceiling": ceiling,
    }


def probe_choice(k, plans, primary):
    """The optional veto remains binding unless an explicitly permitted mask changes it."""
    p, _, _, _, veto = plans[k & 1]
    roles = DEPS[p]
    if (
        not k & 4
        or not roles
        or (veto and not k & 2)
        or any(SKILLS[i] not in primary for i in roles)
    ):
        return k, 0
    weak = any(_consensus(primary[SKILLS[i]], 1.0) is None for i in roles)
    return (k | 8 if weak else k & ~8), 2 * len(roles)


def evaluate(folder, panel):
    data = read(folder / "native.json")
    plans = list(zip(*data["branches"]["test"]))
    predictions = read(folder / "prediction.json")
    results = {}
    for tag, cs, off in cases():
        x, y, _, rows = build(folder, panel, "test", cs, off)
        minimal = _minimal(y)
        result = limit(x, y)
        for mode in ("failed", "flat_failed", "fixed_failed"):
            old = np.array(predictions[tag]["arms"][mode])
            new = old.copy()
            alt = old.copy()
            blocks = defaultdict(list)
            for i, (j, c, who, missing) in enumerate(rows):
                if y[i, 0]:
                    continue  # this path receives one independent failure bit
                proposed, cost = probe_choice(
                    int(old[i]), plans[j], data["probes"][who][0]
                )
                if cost:
                    blocks[cost].append(i)
                    new[i] = proposed
            rng = np.random.default_rng(7902)
            for cost, idx in blocks.items():
                alt[idx] = (old[idx] & ~8) | rng.permutation(new[idx] & 8)

            def hits(pred):
                return (~y[:, 0]) & y[np.arange(len(y)), pred]

            before = hits(old)
            after = hits(new)
            result[mode] = dict(
                before=int(before.sum()),
                after=int(after.sum()),
                shuffled=int(hits(alt).sum()),
                fixes=int((after & ~before).sum()),
                losses=int((before & ~after).sum()),
                changed=int((old != new).sum()),
                minimal=int((after & minimal[np.arange(len(y)), new]).sum()),
                original_probes=sum(cost * len(idx) for cost, idx in blocks.items()),
                extra_probes=sum(
                    int(cost * np.count_nonzero(new[idx] & 8))
                    for cost, idx in blocks.items()
                ),
            )
        results[tag] = result
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), indent=2))
