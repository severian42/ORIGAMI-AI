"""Construct fresh paired lessons and a separate key. No model outputs are used."""

from pathlib import Path
import json, random, argparse, hashlib
from collections import defaultdict

API = {
    "calls": ("shopping_list", "cart"),
    "calendar": ("calendar", "calendar"),
    "todo": ("todo_list", "todo"),
}
SKILLS = ("python", "calls", "svg", "record", "calendar", "todo")


def save(path, o):
    with path.open("x") as f:
        json.dump(o, f, indent=1, allow_nan=False)


def render(k, x, j, v, text=""):
    if k in API:
        f = API[k][1]
        a, b = f + ".show()", f + ".update()"
        inst = [
            f"Select {a} or {b}.",
            f"Use {b} for a change, {a} to read.",
            f"Choose a {f} API call.",
            f"Return one function call. Options are {b} and {a}.",
        ][v]
        answer = [a, b][j]
    elif k == "python":
        inst = "Write a Python expression using x. No assignment."
        text = [
            f"{['Decrease','Increase'][j]} x by {x}.",
            f"Take x and {['subtract','add'][j]} {x}.",
            f"Change x by {['subtracting','adding'][j]} {x}.",
            f"Find x {['minus','plus'][j]} {x}.",
        ][v]
        answer = f"x{['-','+'][j]}{x}"
    elif k == "svg":
        inst = "Write one SVG circle or rect element without styling."
        text = [
            f"Draw a {['circle of radius','square of side'][j]} {x}.",
            f"Size {x} is the {['radius of a circle','side length of a square'][j]}.",
            f"Use {x} as the {['radius of a circle','side of a square'][j]}.",
            f"{['Circle','Square']} requested. Its {['radius','side length'][j]} equals {x}.",
        ][v]
        answer = f'<rect width="{x}" height="{x}"/>' if j else f'<circle r="{x}"/>'
    else:
        inst = "Encode as one JSON object with boolean sent."
        verb = ["returned", "dispatched"][j]
        text = [
            f"Shipment {x} was {verb}.",
            f"Status for parcel {x} is now {verb}.",
            f"Parcel number {x}: {verb}.",
            f"The team marked shipment number {x} as {verb}.",
        ][v]
        answer = json.dumps(dict(sent=bool(j)), separators=(",", ":"))
    return dict(prompt=f"{inst} One line only.\n{text}\nAnswer:", answer=answer)


def prepare(root, clinc):
    data = json.loads(clinc.read_text())
    source = json.loads((root / "course.json").read_text())
    if source["sources"]["calls0"] != hashlib.sha256(clinc.read_bytes()).hexdigest():
        raise ValueError("Use the original public dataset revision")
    used = {
        x["prompt"].split("\n")[1].casefold()
        for g in source["data"]
        if g["skill"] == "calls"
        for x in g["cases"]
    }
    banks = defaultdict(list)
    for part, split in [
        ("fit", "train"),
        ("qualification", "train"),
        ("external", "val"),
    ]:
        for k, (category, _) in API.items():
            for j in (0, 1):
                options = [
                    q
                    for q, t in data[split]
                    if t == category + ("_update" if j else "")
                ]
                random.Random(f"812-{part}-{k}-{j}").shuffle(options)
                for q in options:
                    q = " ".join(q.split())
                    if q.casefold() not in used and len(q) < 210:
                        used.add(q.casefold())
                        banks[part, k, j].append(q)
                    if (
                        len(banks[part, k, j])
                        == {"fit": 12, "qualification": 10, "external": 10}[part]
                    ):
                        break

    def block(part, i, style):
        out = {}
        for k in SKILLS:
            x = {"fit": 112, "qualification": 152, "external": 212}[part] + i
            rows = [
                render(k, x, j, style, banks[part, k, j][i] if k in API else "")
                for j in (0, 1)
            ]
            random.Random(f"{k}-{part}-{i}").shuffle(rows)
            out[k] = rows
        return out

    def combine(groups):
        return {k: [row for g in groups for row in g[k]] for k in SKILLS}

    teach = combine([block("fit", i, i % 3) for i in range(12)])
    final = combine([block("external", i, v) for i in range(10) for v in (0, 3)])
    locks = {}
    for stage in (1, 2):
        ix = 5 * (stage - 1)
        dev = combine([block("qualification", ix + i, v) for i, v in enumerate([0, 2])])
        audit = combine([block("qualification", ix + 2 + i, i) for i in range(3)])
        keys = SKILLS[: 4 + stage]

        def subset(panel):
            return {k: panel[k] for k in keys}

        guards = {k: [] for k in ("copy", "addition")}
        for i in range(4):
            x = 40 + stage * 8 + i
            guards["copy"].append(
                dict(prompt=f"Copy: 5 => 5\nCopy: {x} =>", answer=str(x))
            )
            guards["addition"].append(
                dict(prompt=f"1 + 3 = 4\n{x} + 3 =", answer=str(x + 3))
            )
        args = dict(
            teach=subset(teach),
            development=subset(dev),
            audit=subset(audit),
            protected=guards,
        )
        if stage == 2:
            args["observe"] = {
                k: [x["prompt"] for x in rows] for k, rows in final.items()
            }
        save(root / f"wave{stage}.json", args)
    save(root / "answers.json", final)
    for name in ("wave1.json", "wave2.json", "answers.json", "course.json"):
        locks[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    save(root / "panels.lock", locks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("clinc", type=Path)
    a = p.parse_args()
    prepare(a.study, a.clinc)
