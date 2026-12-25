"""Grouped, paired recount for the post-hoc intervention. Never selects a model."""

from pathlib import Path
import argparse, json
import numpy as np
from audit import exact, pair_effects, old_skills
from corpus import read, digest, fetch
from select_receiver import classify, pooled


def recount(data, arch):
    rows = fetch(data, "text")
    ids = np.array(fetch(data, "reserved"))
    expected = exact(np.array([p + [-1] * (5 - len(p)) for p in rows]))[ids]
    truth = np.stack([expected, 8 - expected], 1)
    stats = {}
    hits = {}
    for path, names in [
        (arch, ("plain", "adaptive", "guided", "hard")),
        (arch / "controls", ("shuffled", "active_ce")),
    ]:
        report = read(path / "read.json")
        if (
            digest(path / "read.npz") != report["score"]
            or digest(arch / "cache.json") != report["cache"]
        ):
            raise ValueError("Mismatched readout")
        old = old_skills(report)
        with np.load(path / "read.npz") as f:
            for mode in names:
                for seed in (3407, 3413):
                    name = f"{mode}-{seed}"
                    trial = path / name / "trial.json"
                    log = read(trial)
                    if (
                        digest(trial) != report["files"][name]
                        or log["train_rows"] != 8192
                        or log["updates"] != 512
                        or log["inputs"] != digest(data / "manifest.json")
                    ):
                        raise ValueError("Mismatched trial")
                    if mode == "adaptive":
                        duplicate = read(arch / "controls" / name / "trial.json")
                        if (
                            log["identifier"] != duplicate["identifier"]
                            or duplicate["trace"] != log["trace"]
                        ):
                            raise ValueError("Failed repeat")
                    z = f[name + "/full"]
                    rec = dict(lost=old[name + "/full"]["all"]["lost"])
                    for k, q in [("full", z), ("pooled", pooled(z))]:
                        correct = classify(q).reshape(-1, 2)[ids] == truth
                        joint = correct.all(1)
                        hits[name + "#" + k] = joint
                        rec[k] = int(joint.sum())
                        rec[k + "_items"] = int(correct.sum())
                    stats[name] = rec
    return dict(
        stats=stats,
        effects=pair_effects(
            hits, ("shuffled", "active_ce", "hard", "plain"), "adaptive"
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("arch", type=Path)
    a = p.parse_args()
    print(json.dumps(recount(a.data, a.arch), indent=2, sort_keys=True))
