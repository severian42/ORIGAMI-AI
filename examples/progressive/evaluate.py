"""Score all locked arms only after every selection is final. No training or reselection."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import hashlib
from course import bind, compare

ARMS = ("evolve", "reset", "supervised")


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=1, sort_keys=True)


def load(file):
    return json.loads(file.read_bytes())


def assess(model, job, external, reference):
    start = perf_counter()
    report, checks = {}, []
    with model.serve() as ask:
        # One explicit call per route. No access to the expected output.
        roster = model.memory.active
        previous = {}
        for s in job.spec["skills"]:
            k = s["name"]
            requests = [
                c["prompt"] for r in external if r["skill"] == k for c in r["cases"]
            ]
            assert len(requests) == 24
            base = ask(None, requests) if reference is None else reference[k]["base"]
            route = ask(k, requests) if k in roster else [None] * len(requests)
            report[k] = dict(active=k in roster, base=base, route=route)
            if k in roster:
                trial = model.memory.history(k)[-1]
                if trial["revision"] != roster[k]:
                    raise RuntimeError("Changed state")
                # Check the earlier approved qualifications with their own revision
                # and with this later native adapter forced on those same inputs.
                if trial["method"] == "native":
                    for old, oldrows in previous.items():
                        queries = [r["prompt"] for r in oldrows]
                        checks.append(
                            dict(
                                skill=k,
                                earlier=old,
                                forced=ask(k, queries),
                                restored=ask(old, queries),
                            )
                        )
                previous[k] = s["test"]
            print(k, report[k]["active"], round(perf_counter() - start, 1), flush=True)
    return dict(rows=report, checks=checks, seconds=perf_counter() - start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    a = p.parse_args()
    root = a.study
    if not all((root / f"{k}.json").is_file() for k in ARMS):
        raise ValueError("Finish all arms before external scoring")
    for name, digest in load(root / "inputs.json").items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed dataset")
    ext = load(root / "outside.json")
    reference = None
    for mode in ARMS:
        model, job, strategy = bind(a.model, root, mode, a.backend)
        if model.memory.active != load(root / f"{mode}.json")["active"]:
            raise ValueError("Changed selection")
        dest = root / (mode + "-outside.json")
        if not dest.exists():
            print(mode, flush=True)
            record = assess(model, job, ext, reference)
            save(dest, record)
        if reference is None:
            reference = load(dest)["rows"]


if __name__ == "__main__":
    main()
