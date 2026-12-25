"""Trace each generated edge to the original public question and verify its orientation."""

import argparse, json, re
from pathlib import Path
from prepare import pinned, load, NAMES
from report import audit, check


def audit_sources(raw, data):
    cases = audit(data)
    train = [json.loads(line) for line in pinned(raw, "train", False).open()]
    selected = {
        row["id"]: (p, row)
        for p in ("public1", "public2", "public3")
        for row in cases[p]
    }
    public = 0
    for i, line in enumerate(pinned(raw, "test", False).open()):
        if i in selected:
            p, row = selected[i]
            src = json.loads(line)
            check(
                int(src["k_hop"]) == int(p[-1])
                and NAMES[int(row["answer"]) - 1] == src["label"]
            )
            check(row["text"] == " ".join(src["story"]) + "\n" + src["question"])
            public += 1
    check(public == 300)
    edges = 0
    names = re.compile(
        r"What is the relation of the agent ([A-Z]) to the agent ([A-Z])\?"
    )
    for p in ("train", "single", "dev", "held", "long"):
        for row in cases[p]:
            points = row["entities"]
            check(len(set(points)) == len(points) == len(row["path"]) + 1)
            text, q = row["text"].rsplit("\n", 1)
            check(names.fullmatch(q).groups() == (points[0], points[-1]))
            statements = []
            total = [0, 0]
            for edge, key in enumerate(row["ids"]):
                src = train[key]
                check(int(src["k_hop"]) == len(src["story"]) == 1)
                a, b = names.fullmatch(src["question"]).groups()
                dest = dict(zip((a, b), points[edge : edge + 2]))
                source = src["story"][0]
                check(set(re.findall(r"\b[A-Z]\b", source)) == set(dest))
                statements.append(
                    re.sub(r"\b[A-Z]\b", lambda m: dest[m.group()], source)
                )
                label = src["label"]
                check(NAMES[int(row["path"][edge]) - 1] == label)
                total[0] += int("right" in label) - int("left" in label)
                total[1] += int(label.startswith(("above", "upper"))) - int(
                    label.startswith(("lower", "below"))
                )
                edges += 1
            check(sorted(row["order"]) == list(range(len(statements))))
            check(" ".join(statements[i] for i in row["order"]) == text)
            x, y = total
            col = 0 if x < 0 else 2 if x > 0 else 1
            line = 0 if y < 0 else 2 if y > 0 else 1
            check(row["answer"] == ("123", "456", "789")[line][col])
    return dict(primitive_occurrences=edges, original_cases=public)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    print(audit_sources(a.raw, a.data))
