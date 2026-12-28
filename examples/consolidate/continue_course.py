"""Add one skill to a qualified shared revision, choosing between two starts."""

import argparse
import hashlib
import random
from functools import partial
from pathlib import Path
from time import perf_counter

from score import outcomes
from study import load, bind, compare, save
from prepare import API, SKILLS, render

NAMES = SKILLS + ("reminder",)


def prepare_next(root, clinc):
    data = load(clinc)
    previous = load(root / "course.json")
    if previous["sources"]["calls0"] != hashlib.sha256(clinc.read_bytes()).hexdigest():
        raise ValueError("CLINC source changed")
    used = {
        " ".join(row["prompt"].split("\n")[1].lower().split())
        for group in previous["data"]
        if group["skill"] == "calls"
        for row in group["cases"]
    }
    for i in (1, 2):
        wave = load(root / f"wave{i}.json")
        for section in ("teach", "development", "audit", "observe"):
            for k, rows in wave.get(section, {}).items():
                if k in API:
                    for row in rows:
                        text = row if isinstance(row, str) else row["prompt"]
                        used.add(" ".join(text.split("\n")[1].lower().split()))
    bank = {}
    for k, (cat, _) in dict(API, reminder=("reminder", "reminder")).items():
        for j in (0, 1):
            for split, size in (("train", 17 if k == "reminder" else 5), ("val", 10)):
                options = [
                    " ".join(q.split())
                    for q, label in data[split]
                    if label == cat + ("_update" if j else "")
                ]
                random.Random(f"813-{k}-{j}-{split}").shuffle(options)
                result = []
                for q in options:
                    if q.lower() not in used and len(q) < 210:
                        used.add(q.lower())
                        result.append(q)
                    if len(result) == size:
                        break
                if len(result) != size:
                    raise ValueError(f"Short {k} pool")
                bank[split, k, j] = result

    def pair(k, i, form, split="train"):
        def case(j):
            q = bank[split, k, j][i] if (split, k, j) in bank else ""
            if k == "reminder":
                inst = [
                    "Select reminder.show() or reminder.update().",
                    "Use reminder.update() for a change, reminder.show() to read.",
                    "Choose a reminder API call.",
                    "Return one function call. Options are reminder.update() and reminder.show().",
                ][form]
                return dict(
                    prompt=f"{inst} One line only.\n{q}\nAnswer:",
                    answer=["reminder.show()", "reminder.update()"][j],
                )
            return render(k, (312 if split == "train" else 412) + i, j, form, q)

        rows = [case(j) for j in (0, 1)]
        random.Random(f"813-{k}-{i}-{split}").shuffle(rows)
        return rows

    lesson = wave["teach"]
    for k in SKILLS[:4]:
        lesson[k] = lesson[k][:16]
    lesson["reminder"] = [
        r for i in range(5, 17) for r in pair("reminder", i, (i - 5) % 3)
    ]
    dev = {k: sum([pair(k, 0, 0), pair(k, 1, 2)], []) for k in NAMES}
    audit = {k: [r for i in range(3) for r in pair(k, i + 2, i)] for k in NAMES}
    key = {
        k: [r for i in range(10) for f in (0, 3) for r in pair(k, i, f, "val")]
        for k in NAMES
    }
    controls = dict(
        copy=[
            dict(prompt=f"Copy: 5 => 5\nCopy: {x} =>", answer=str(x))
            for x in range(68, 72)
        ],
        addition=[
            dict(prompt=f"1 + 3 = 4\n{x} + 3 =", answer=str(x + 3))
            for x in range(68, 72)
        ],
    )
    save(
        root / "wave3.json",
        dict(
            teach=lesson,
            development=dev,
            audit=audit,
            protected=controls,
            observe={k: [r["prompt"] for r in v] for k, v in key.items()},
        ),
    )
    save(root / "third-key.json", key)
    save(
        root / "third.lock",
        {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("wave3.json", "third-key.json")
        },
    )


def continuation(root, model, backend):
    start = perf_counter()
    m, j, _ = bind(model, root, "evolve", backend)
    run = m.open_run(j)
    previous = load(root / "relational-811-2" / "outcome.json")
    if not previous["bundle"] or previous["result"]["lineage"]:
        raise ValueError(
            "Study requires the approved second fit from the original ledger"
        )

    def settings(panel):
        return dict(
            checkers={k: partial(compare, k) for k in panel["teach"]},
            version="course-1",
            seconds=1200,
        )

    refit = load(root / "wave2.json")
    del refit["observe"]
    directory = root / "continuation"
    directory.mkdir(exist_ok=True)
    archive = directory / "refit.json"
    if not archive.exists():
        branch = run.consolidate(**refit, **settings(refit), seed=812, max_updates=36)
        if not branch.passed or branch.report["chosen"] != previous["result"]["chosen"]:
            raise ValueError("Starting adapter did not reproduce")
        save(
            archive,
            dict(
                result=branch.report, digest=branch.save_verified(directory / "parent")
            ),
        )
    prior = load(archive)
    if prior["result"]["chosen"] != previous["result"]["chosen"]:
        raise ValueError("Changed parent")
    print("reproduced", round(perf_counter() - start, 1), flush=True)
    panel = load(root / "wave3.json")
    record = directory / "event.json"
    if not record.exists():
        branch = run.consolidate(
            **panel,
            **settings(panel),
            seed=813,
            max_updates=72,
            replay_pairs=4,
            initialization="adaptive",
            parent=(directory / "parent", prior["digest"]),
        )
        report = branch.report
        if (
            report["replayed"] != {k: 4 for k in SKILLS[:4]}
            or report["total_work"]["updates"] != 72
            or report["initial"] != prior["result"]["chosen"]
        ):
            raise ValueError("Changed history, rehearsal or budget")
        if [[s["batch"] for s in r["steps"]] for r in report["trace"]["rounds"]] != [
            [s["batch"] for s in r["steps"]]
            for r in next(iter(report["alternatives"].values()))["rounds"]
        ]:
            raise ValueError("Mismatched training")
        save(
            record,
            dict(
                result=report,
                digest=(
                    branch.save_verified(directory / "next") if branch.passed else None
                ),
            ),
        )
    event = load(record)
    report = event["result"]
    prompts = sum((panel["observe"][k] for k in NAMES), [])
    approved = bool(event["digest"])
    retained = report["observation" if approved else "reference"]
    with m.open_shared(
        directory / ("next" if approved else "parent"),
        sha256=event["digest"] or prior["digest"],
    ) as ask:
        if ask(prompts) != sum((retained[k] for k in NAMES), []):
            raise ValueError("Cold replay failed")
    for name, expected in load(root / "third.lock").items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed continuation panels")
    key = load(root / "third-key.json")
    if {k: [x["prompt"] for x in rows] for k, rows in key.items()} != panel["observe"]:
        raise ValueError("Mismatched external key")
    before = report["reference"]
    deployments = outcomes(key, retained, before)
    scores = {
        k: outcomes(key, outputs, before)
        for k, outputs in {
            **report["counterfactual"],
            report["selected_start"]: report["observation"],
        }.items()
    }
    new = deployments["skills"]["reminder"]
    save(
        directory / "scores.json",
        dict(
            parent=outcomes(key, before, before),
            selected=report["selected_start"],
            approved=approved,
            reasons=report["reasons"],
            elapsed=perf_counter() - start,
            branches=scores,
            retained=deployments,
            success=approved
            and new["gained_families"] > new["lost_families"]
            and not any(deployments["skills"][k]["lost"] for k in SKILLS),
        ),
    )
    print("verified", approved, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--backend", choices=["mlx", "hf"], default="mlx")
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", type=Path)
    modes.add_argument("--run", type=Path)
    a = p.parse_args()
    if a.prepare:
        prepare_next(a.root, a.prepare)
    else:
        continuation(a.root, a.run, a.backend)
