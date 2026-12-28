"""Replay the initial and deployed outside predictions in fresh model sessions."""

import argparse
from time import perf_counter
from pathlib import Path
from study import load, bind, POLICIES, save


def replay(model, root, backend, seed):
    start = perf_counter()
    forms = load(root / "wave2.json")["observe"]
    names = list(forms)
    prompts = sum(forms.values(), [])
    if len(prompts) != 240:
        raise ValueError("Expected 240 prompts")
    m, j, _ = bind(model, root, "evolve", backend)
    run = m.open_run(j)
    active = run.memory.active
    selected = [
        q["skill"]
        for q in run.report()["lessons"]
        if q["method"] == "native" and q["revision"] == active.get(q["skill"])
    ][-1]

    def split(y):
        if len(y) != len(prompts):
            raise ValueError("Incomplete output")
        return {k: y[i * 40 : (i + 1) * 40] for i, k in enumerate(names)}

    basepath = root / "initial.json"
    if not basepath.exists():
        with m.serve() as ask:
            main = split(ask(selected, prompts))
            by_name = {k: ask(k, forms[k]) for k in active}
            frozen = split(ask(None, prompts))
        save(
            basepath,
            dict(
                main=main,
                selected=selected,
                routed=by_name,
                base=frozen,
                seconds=perf_counter() - start,
            ),
        )
        print("root, routed and frozen checked", flush=True)
    baseline = load(basepath)["main"]
    for policy in POLICIES:
        final = root / f"{policy}-{seed}-2"
        a = load(root / f"{policy}-{seed}-1" / "outcome.json")
        b = load(final / "outcome.json")
        if a["bundle"] is None and b["result"]["reference"] != baseline:
            raise ValueError("Blocked proposal changed starting point")
        if b["bundle"] or a["bundle"]:
            outcome, stage = (b, 2) if b["bundle"] else (a, 1)
            when = perf_counter()
            with m.open_shared(
                root / f"{policy}-{seed}-{stage}" / "bundle", sha256=outcome["bundle"]
            ) as ask:
                restored = split(ask(prompts))
            if restored != b["result"]["observation" if stage == 2 else "reference"]:
                raise RuntimeError("Served results differ after reload")
            print(
                policy, "verified", stage, round(perf_counter() - when, 3), flush=True
            )
        else:
            print(policy, "original retained", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--seed", type=int, default=811)
    p.add_argument("--backend", choices=("mlx", "hf"), default="mlx")
    a = p.parse_args()
    replay(a.model, a.study, a.backend, a.seed)
