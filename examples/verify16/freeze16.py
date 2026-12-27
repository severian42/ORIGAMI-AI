"""Lock controls, then build the unseen evaluation docket."""

import sys
from pathlib import Path
from origami.evolve.nexus import _read, _atomic, digest, _file
from origami.evolve.intrinsic_verify import (
    _views,
    _fit_policy,
    _validate,
    _observation_key,
    _core,
)
from study_data import calibration, challenge, wino, ambiguous


def fit(root, m):
    rows = calibration()
    d = _read(root / (m + "-calibration.json"))
    if digest(rows) != d["inputs"]:
        raise ValueError("Calibration inputs changed")
    policy = _fit_policy(
        d["state"], [x["prompt"] for x in rows], [x["answer"] for x in rows], d["rows"]
    )
    _validate(policy, d["state"])
    for r, row in zip(rows, d["rows"], strict=True):
        if (
            digest(r["prompt"]) != row["prompt"]
            or _observation_key(_views(r["prompt"])) != row["view"]
        ):
            raise ValueError("Input misalignment")
    return policy


def prepare(root, source, prior):
    for m in ("qwen", "smol"):
        p = fit(root, m)
        path = root / (m + "-policy.json")
        if path.exists():
            if _read(path) != p:
                raise ValueError("Policy changed")
        else:
            _atomic(path, p)
        print(m, p["settings"], flush=True)
    old = _read(prior / "inputs.json")
    rows = (
        challenge() + ambiguous() + wino(source, [r["prompt"] for r in old["external"]])
    )
    past = {z["prompt"] for rs in old.values() for z in rs}
    seen = set()
    for r in rows:
        t = r["prompt"]
        plan = _views(t)
        if (
            not plan
            or t in past
            or t in seen
            or digest(t) in p["seen"]
            or _observation_key(plan) in p["views"]
            or (_core(t) and _observation_key(_views(_core(t))) in p["views"])
        ):
            raise ValueError("Panel overlap or unsupported record")
        seen.add(t)
        if r["answer"] is not None and r["answer"] not in plan["pair"]:
            raise ValueError("Invalid code")
    path = root / "challenge.json"
    _atomic(path, dict(rows=rows, parquet=_file(source), old=digest(old)))
    print("Locked", len(rows), "prompts", digest(rows))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:4]))
