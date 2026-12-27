"""Exploratory. Does the learned receiver distinguish answers given a common prefix?"""

import argparse
from pathlib import Path
import numpy as np
from origami.evolve.nexus import _read, _atomic, flags, read_projection, digest
from origami.evolve.nexus_mlx import Native, Bank


def differing(bank):
    ix = []
    for i in range(0, len(bank.rows), 2):
        for a, b in zip(bank.spans[i], bank.spans[i + 1]):
            if bank.labels[a] != bank.labels[b]:
                ix.extend((a, b))
                break
        else:
            raise ValueError("No differentiating token")
    return np.asarray(ix)


def diagnostic(model, root):
    n = Native(model)
    audit = _read(root / "audit.json")
    rows = [r for s in audit["heldout"] for r in s["test"]]
    bank = Bank(n, rows)
    idx = differing(bank)
    goal = bank.labels[idx]
    competitor = goal.reshape(-1, 2)[:, ::-1].reshape(-1)
    result = {}

    def record(key, w):
        logits = []
        for start in range(0, len(idx), 48):
            _, z = bank.logits(w, idx[start : start + 48])
            logits.append(np.asarray(z))
        all_z = np.concatenate(logits)
        i = np.arange(len(goal))
        margins = all_z[i, goal] - all_z[i, competitor]
        outcome = {}
        for k, name in enumerate(audit["names"]):
            m = margins[k * 32 : k * 32 + 32]
            # The two candidate logits exchange roles. A positive sum cancels a constant response bias.
            outcome[name] = {
                **flags(m > 0),
                "gap": m.tolist(),
                "aligned": int((m.reshape(-1, 2).sum(1) > 0).sum()),
            }
        result[key] = outcome
        print(
            key,
            [(x["correct"], x["both"], x["aligned"]) for x in outcome.values()],
            flush=True,
        )

    record("base", n.initial)
    lock = _read(root / "locked.json")
    for key in sorted(lock["decisions"]):
        folder = root / key
        j = _read(folder / "journal.json")
        if digest(j) != lock["decisions"][key] or j["profile"] != n.profile:
            raise ValueError("Study changed")
        if key.endswith("-nexus"):
            for i, ev in enumerate(j["history"], 1):
                if ev["accepted"]:
                    record(
                        f"{key}-{i}",
                        read_projection(
                            n, folder / f"stage-{i:02d}.safetensors", ev["sha256"]
                        ),
                    )
        else:
            record(
                key, read_projection(n, folder / "final.safetensors", j["final_hash"])
            )
    _atomic(root / "distinction.json", dict(study=digest(lock), measurements=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    diagnostic(a.model, a.out)
