"""Build a new, disjoint continuation of the local six-skill study."""

from pathlib import Path
import hashlib, json, random, sys
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "consolidate"))
from prepare import API, SKILLS, render, save

ALL = SKILLS + ("reminder",)
DOMAINS = dict(API, reminder=("reminder", "reminder"))


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(old, root, clinc):
    course = load(old / "course.json")
    if digest(clinc) != course["sources"]["calls0"] or digest(
        root / "course.json"
    ) != digest(old / "course.json"):
        raise ValueError("Expected the same ledger and CLINC revision")
    data = load(clinc)
    used = set()

    def mark(text):
        used.add(" ".join(text.casefold().split()))

    for g in course["data"]:
        if g["skill"] == "calls":
            for r in g["cases"]:
                mark(r["prompt"].split("\n")[1])
    for stage in range(1, 4):
        wave = load(old / f"wave{stage}.json")
        for split in ("teach", "development", "audit", "observe"):
            for k, rows in wave.get(split, {}).items():
                if k in DOMAINS:
                    for row in rows:
                        mark(
                            (row if isinstance(row, str) else row["prompt"]).split(
                                "\n"
                            )[1]
                        )
    pool = {}
    for k, (category, _) in DOMAINS.items():
        for j in range(2):
            items = [
                " ".join(q.split())
                for q, t in data["train"]
                if t == category + ("_update" if j else "")
            ]
            random.Random(f"102-{k}-{j}").shuffle(items)
            keep = []
            for q in items:
                if q.casefold() not in used and len(q) < 210:
                    mark(q)
                    keep.append(q)
                if len(keep) == 15:
                    break
            if len(keep) != 15:
                raise ValueError("Insufficient fresh prompts")
            pool[k, j] = keep

    def case(k, i, j, v):
        x = 510 + i
        if k in DOMAINS:
            name = DOMAINS[k][1]
            a, b = name + ".show()", name + ".update()"
            inst = [
                f"Select {a} or {b}.",
                f"Use {b} for a change, {a} to read.",
                f"Choose a {name} API call.",
                f"Return one function call. Options are {b} and {a}.",
                f"Which action fits the request? Use {a} for lookup and {b} to modify.",
            ][v]
            return dict(
                prompt=f"{inst} One line only.\n{pool[k,j][i]}\nAnswer:",
                answer=[a, b][j],
            )
        r = render(k, x, j, min(v, 3))
        if v == 4:
            label = ["returned", "dispatched"][j]
            text = {
                "record": f"The latest scan on parcel {x} reads {label}.",
                "python": f"Calculate x {['minus','plus'][j]} the number {x}.",
                "svg": f"Make a {['circle','square'][j]} with {['radius','side length'][j]} of {x}.",
            }[k]
            r["prompt"] = r["prompt"].split("\n")[0] + "\n" + text + "\nAnswer:"
        return r

    def group(start, forms):
        return {
            k: [
                case(k, i, j, v)
                for i, variants in enumerate(forms, start)
                for v in variants
                for j in random.Random(f"{k}-{i}-102").sample([0, 1], 2)
            ]
            for k in ALL
        }

    dev = group(0, [(0,), (3,)])
    audit = group(2, [(1,), (2,), (0,)])
    transfer = group(5, [(0, 3), (2, 3)])
    key = group(7, [(0, 4)] * 8)
    guards = dict(
        copy=[
            dict(prompt=f"Copy: 5 => 5\nCopy: {x} =>", answer=str(x))
            for x in range(74, 78)
        ],
        addition=[
            dict(prompt=f"1 + 3 = 4\n{x} + 3 =", answer=str(x + 3))
            for x in range(74, 78)
        ],
    )
    payload = dict(
        teach=wave["teach"],
        development=dev,
        audit=audit,
        transfer=transfer,
        protected=guards,
        observe={k: [r["prompt"] for r in v] for k, v in key.items()},
    )
    save(root / "prompts.json", payload)
    save(root / "outside.json", key)
    save(
        root / "inputs.lock",
        {
            f: digest(root / f)
            for f in (
                "prompts.json",
                "outside.json",
                "course.json",
                "evolve/runtime.json",
            )
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("old", "root", "clinc"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    prepare(a.old, a.root, a.clinc)
