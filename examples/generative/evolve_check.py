"""Verify exported folds in another process. Compare direct prompting and nearby tasks."""

import argparse, json, time
from pathlib import Path
from dataclasses import replace
from evolve_local import Evolve, EvolveConfig, final, DEMO


def check(base, folder, device):
    run = json.loads((folder / "report.json").read_text())
    cfg = replace(EvolveConfig(**run["settings"]), seed=596)
    data = json.loads((folder / "private-answers.json").read_text())
    target = final()
    rows = [x for rs in target.values() for x in rs]
    prompts = [r["prompt"] for r in rows]
    t = time.perf_counter()
    report = {}
    with Evolve(base, config=cfg, device=device) as model:
        if run["accepted"]:
            stamp = model.mount(folder / "orders.safetensors")
            if stamp != run["identifier"]:
                raise ValueError("Wrong fold")
            initial = model.generate(prompts, original=True)
            actual = model.generate(prompts)

            def matches(a, k):
                expected = sum(data[k].values(), [])
                return sum(x != y for x, y in zip(a, expected, strict=True))

            report.update(
                reloaded=len(rows),
                base_mismatches=matches(initial, "before"),
                mismatches=matches(actual, "after"),
                bytes=(folder / "orders.safetensors").stat().st_size,
            )
            if report["base_mismatches"] or report["mismatches"]:
                raise ValueError("Reload mismatch")
            # Adjacent task. Same words as the new skill, but now ask for stock rather than orders.
            near = []
            for i in range(32):
                near.append(
                    dict(
                        prompt="Order log: Need 14 units. Have 38 units.\nStock: 38\n"
                        + f"Order log: Need {i+23} units. Have {i+56} units.\nStock:",
                        answer=str(i + 56),
                    )
                )
            q = [r["prompt"] for r in near]
            old = model.generate(q, original=True)
            new = model.generate(q)
            u = [a == r["answer"] for a, r in zip(old, near)]
            v = [a == r["answer"] for a, r in zip(new, near)]
            report["near"] = dict(
                n=len(q),
                routed=sum(model.route(q)),
                initial=sum(u),
                correct=sum(v),
                changed=sum(a != b for a, b in zip(old, new)),
                lost=sum(a and not b for a, b in zip(u, v)),
            )
        start = time.perf_counter()
        demo = model.generate(
            [DEMO + r["prompt"] for r in target["target"]], original=True
        )
        hits = [
            d == r["answer"].strip()
            for r, d in zip(target["target"], demo, strict=True)
        ]
        report["demonstrations"] = dict(
            n=len(hits),
            correct=sum(hits),
            both=sum(a and b for a, b in zip(hits[::2], hits[1::2])),
            seconds=time.perf_counter() - start,
        )
    report["seconds"] = time.perf_counter() - t
    print(report, flush=True)
    with (folder / "verification.json").open("x") as f:
        json.dump(report, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("folder", type=Path)
    p.add_argument("--device", default="auto")
    check(**vars(p.parse_args()))
