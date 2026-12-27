"""Independent native generation. No retrieval, task selection or answer candidates."""

import argparse, time
from pathlib import Path
from origami.evolve.nexus import _read, _atomic, digest, read_projection, flags
from origami.evolve.nexus_mlx import Native


def examples():
    rows = []
    for i in range(16):
        rows.append(
            {
                "prompt": f"ID: 507\nCopy: 507\nID: {631+13*i}\nCopy:",
                "answer": str(631 + 13 * i),
            }
        )
    for i in range(16):
        a, b = 11 + i, i % 8 + 1
        rows.append({"prompt": f"8 + 3 = 11\n{a} + {b} =", "answer": str(a + b)})
    return rows


def collect(n, audit, teach=None):
    t = time.monotonic()
    init = n.work.copy()
    questions = []
    for lesson in audit["heldout"]:
        if teach is None:
            demos = []
        else:
            source = next(x for x in teach if x["name"] == lesson["name"])
            demos = [
                r["prompt"] + " " + r["answer"] + "\n" for r in source["teach"][:4]
            ]
        for row in lesson["test"]:
            selected = demos.copy()
            while selected and len(n.encode("".join(selected) + row["prompt"])) > 503:
                selected = selected[:-2]
            questions.append(
                dict(
                    name=lesson["name"],
                    prompt="".join(selected) + row["prompt"],
                    shots=len(selected),
                )
            )
    outputs = n.greedy([r["prompt"] for r in questions])
    results = {}
    start = 0
    for lesson in audit["heldout"]:
        count = len(lesson["test"])
        answers = outputs[start : start + count]
        results[lesson["name"]] = dict(
            **flags(
                [v == r["answer"] for v, r in zip(answers, lesson["test"], strict=True)]
            ),
            answers=answers,
            shots=[r["shots"] for r in questions[start : start + count]],
        )
        start += count
    extra = examples()
    additional = n.greedy([r["prompt"] for r in extra])
    return dict(
        test=results,
        copy_sum=dict(
            **flags([r["answer"] == a for r, a in zip(extra, additional, strict=True)]),
            answers=additional,
        ),
        seconds=time.monotonic() - t,
        work=dict(n.work - init),
        profile=n.profile,
    )


def run(model, root, exported=False):
    n = Native(model)
    n.mx.set_cache_limit(768 * 1024**2)
    audit = _read(root / "audit.json")
    lock = _read(root / "locked.json")
    out = root / "live"
    out.mkdir(mode=0o700, exist_ok=True)

    def score(label, teach=None):
        path = out / (label + ".json")
        if path.exists():
            record = _read(path)
            if record["profile"] != n.profile:
                raise ValueError("Different model")
        else:
            record = collect(n, audit, teach)
            record.update(audit=digest(audit), study=digest(lock))
            _atomic(path, record)
        print(
            label,
            {k: v["correct"] for k, v in record["test"].items()},
            record["copy_sum"]["correct"],
            round(record["seconds"], 2),
            flush=True,
        )

    if exported:
        score("stock")
        return

    def journal(key):
        j = _read(root / key / "journal.json")
        if j["profile"] != n.profile or digest(j) != lock["decisions"][key]:
            raise ValueError("Unbound experiment")
        return j

    score("base")

    def stage(order, last_only):
        k = f"{order}-nexus"
        j = journal(k)
        n.set(n.initial)
        for i, ev in enumerate(j["history"], 1):
            if ev["accepted"]:
                n.set(
                    read_projection(
                        n, root / k / f"stage-{i:02d}.safetensors", ev["sha256"]
                    )
                )
            if i == len(j["history"]) or (ev["accepted"] and not last_only):
                score(f"{k}-{i}")

    stage(0, True)
    for key in ("0-projected", "1-projected"):
        n.set(
            read_projection(
                n, root / key / "final.safetensors", journal(key)["final_hash"]
            )
        )
        score(key)
    n.set(n.initial)
    score("four", journal("0-nexus")["lessons"])
    for i in (0, 1):
        stage(i, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--exported", action="store_true")
    a = p.parse_args()
    run(a.model, a.out, a.exported)
