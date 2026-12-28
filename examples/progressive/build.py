"""Seven signed decisions. Build from local CLINC150 data_full.json and GLUE SST-2 parquet."""

import argparse, hashlib, json, random
from pathlib import Path

SKILLS = ("record", "math", "python", "calls", "reviews", "svg", "compose")
SPLITS = (
    ("teach", 10),
    ("probe", 2),
    ("practice", 4),
    ("dev", 4),
    ("test", 6),
    ("external", 12),
)


def write(file, data):
    with file.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, ensure_ascii=False)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect(args):
    import pyarrow.parquet as pq

    sources = {}
    bank = {}
    for skill, files in (
        ("calls", [args.clinc] * 2),
        ("reviews", [args.train, args.validation]),
    ):
        for external, f in enumerate(files):
            sources[skill + str(external)] = digest(f)
            if skill == "calls":
                seq = json.loads(f.read_bytes())["test" if external else "train"]
                data = [
                    (s, int(t == "shopping_list_update"))
                    for s, t in seq
                    if t in ("shopping_list", "shopping_list_update")
                ]
            else:
                data = [
                    (v["sentence"], v["label"]) for v in pq.read_table(f).to_pylist()
                ]
            random.Random(902 + external).shuffle(data)
            bank[skill, external] = data
    return bank, sources


def generate(bank, root, sources):
    data, held = [], []
    used = set()

    def public(k, out, j):
        for text, y in bank[k, int(out)]:
            t = " ".join(text.split())
            if y == j and len(t) <= 260 and t.lower() not in used:
                used.add(t.lower())
                return t
        raise ValueError("Too few unique public rows")

    for k in SKILLS:
        serial = 0
        for role, size in SPLITS:
            out = role == "external"
            for n in range(size):
                # Opposite effects on the same object. Never give group IDs to the model.
                i = serial
                serial += 1
                x = i + 13
                cases = []
                for j in range(2):
                    alt = out and n >= size // 2
                    direction = ["decrease", "increase"][j]
                    if k == "record":
                        verb = ["returned", "dispatched"][j]
                        p = (
                            f"Shipment {x} was {verb}."
                            if not alt
                            else f"Status for parcel {x} is now {verb}."
                        )
                        a = json.dumps({"sent": bool(j)}, separators=(",", ":"))
                        task = "Encode as one JSON object with boolean sent."
                    elif k == "math":
                        p = (
                            f"{direction.title()} {x} by 7."
                            if not alt
                            else f"Start at {x}. Move seven units {['down','up'][j]}."
                        )
                        a = str(x + 7 * (2 * j - 1))
                        task = "Give the resulting integer."
                    elif k == "python":
                        p = (
                            f"{direction.title()} x by {x}."
                            if not alt
                            else f"Take x and {['subtract','add'][j]} {x}."
                        )
                        a = "x" + ("-", "+")[j] + str(x)
                        task = "Write a Python expression using x. No assignment."
                    elif k == "calls":
                        p = public(k, out, j)
                        a = ("cart.show()", "cart.update()")[j]
                        task = (
                            "Select cart.show() or cart.update()."
                            if not alt
                            else "Choose the cart API call for this customer."
                        )
                    elif k == "reviews":
                        p = public(k, out, j)
                        a = ("skip", "watch")[j]
                        task = (
                            "Classify film review as skip or watch."
                            if not alt
                            else "Should I watch or skip this film based on its review?"
                        )
                    elif k == "svg":
                        p = (
                            f"Draw a {['circle of radius','square of side'][j]} {x}."
                            if not alt
                            else f"Size {x} is the {['radius of a circle','side length of a square'][j]}."
                        )
                        a = (
                            f'<rect width="{x}" height="{x}"/>'
                            if j
                            else f'<circle r="{x}"/>'
                        )
                        task = "Write one SVG circle or rect element without styling."
                    else:
                        p = (
                            f"{direction.title()} item count {x} by 7."
                            if not alt
                            else f"Stock {x}. Seven units {['left','arrived'][j]}."
                        )
                        a = json.dumps(
                            {"count": x + 7 * (2 * j - 1)}, separators=(",", ":")
                        )
                        task = "Give the updated count as one JSON object with integer count."
                    prompt = f"{task} One line only.\n{p}\nAnswer:"
                    cases.append(dict(prompt=prompt, answer=a))
                random.Random(f"order/{k}/{i}").shuffle(cases)
                (held if out else data).append(
                    dict(skill=k, role=role, group=f"{k}-{i}", cases=cases)
                )
    protect = {
        "copy": [
            dict(prompt=f"Copy: 5 => 5\nCopy: {k} =>", answer=str(k))
            for k in (8, 6, 13, 19)
        ],
        "addition": [
            dict(prompt=f"1 + 3 = 4\n{k} + 3 =", answer=str(k + 3))
            for k in (2, 4, 7, 9)
        ],
    }
    strings = [c["prompt"] for r in data + held for c in r["cases"]] + [
        c["prompt"] for v in protect.values() for c in v
    ]
    assert len(set(" ".join(s.lower().split()) for s in strings)) == len(strings)
    root.mkdir(exist_ok=False, parents=True)
    write(root / "course.json", dict(data=data, protected=protect, sources=sources))
    write(root / "outside.json", held)
    write(
        root / "inputs.json",
        {p.name: digest(p) for p in [root / "course.json", root / "outside.json"]},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clinc", "train", "validation", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    bank, sources = collect(args)
    generate(bank, args.out, sources)
