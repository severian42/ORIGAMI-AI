"""Retrospective check on the east question of the v3.8 route data."""

from pathlib import Path
import argparse, re
from worlds import read, write, SYMBOLS
from language import receiver


def run(root, cases):
    rows = read(cases / "turns/test.json")
    labels = read(cases / "turns/test.truth")
    r = receiver(root)
    result = []
    for row, (idx, y) in zip(rows[::2], labels[::2], strict=True):
        if idx != row["id"] or "east" not in row["x"][0].split("\n")[-1]:
            raise ValueError("Expected original east questions")

        def commands(p):
            return [
                SYMBOLS[["forward", "right", "left"].index(k)]
                for k in re.findall(r"\b(?:forward|right|left)\b", p)
            ]

        inputs = [commands(s) for s in row["x"]]
        if any(len(seq) != 18 for seq in inputs):
            raise ValueError("Incorrect route")
        result.append(
            dict(
                id=idx,
                pred=[r.predict(seq)["answer"] for seq in inputs],
                target=[y, 1 - y],
            )
        )
    return dict(
        pairs=sum(x["pred"] == x["target"] for x in result), n=len(result), rows=result
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cases38", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(a.out, run(a.root, a.cases38))
