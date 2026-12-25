"""Post-study check with separate, additional access. Never changes the original results."""

from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
from origami.evolve import ObservationModel
from systems import read, write, label, ABC, KINDS


def audit(folder, dest):
    source = folder / "blind"
    records = read(folder / "results.json")["systems"]
    rows = []
    summary = Counter()
    for i, s in enumerate(read(source / "fixtures.json")):
        if s["kind"] not in KINDS:
            continue
        for n in (0, 1):
            r = read(source / f"{i}-{n}-joint.json")
            if not r["accepted"]:
                continue
            model = ObservationModel(r)

            def check(w):
                return label(s, [ABC.index(z) for z in w])

            receipt = model.audit(
                check, budget=100000, cost=lambda w: 1 + len(w) // 10, depth=2
            )
            solved = records[i]["runs"][str(n)]["arms"]["joint"]["solved"]
            summary[(n, solved, receipt["reason"] or "pass")] += 1
            rows.append(dict(system=i, noise=n, solved=solved, audit=receipt))
    write(dest, rows)
    print(summary)
    print(
        "additional calls",
        sum(len(t["audit"]["observations"]) for t in rows),
        "additional spend",
        sum(t["audit"]["spent"] for t in rows),
    )
    for t in rows:
        if t["audit"]["witness"]:
            print(t["system"], t["noise"], t["audit"]["witness"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    audit(args.folder, args.out)
