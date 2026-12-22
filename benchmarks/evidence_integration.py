"""Local BANKING77 routing study. See docs/INTEGRATION.md for inputs, attribution and scope."""

from pathlib import Path
import json, random, re, unicodedata
import pyarrow.parquet as pq

tasks = {
    "charges": (
        {15: "card fee", 19: "cash fee", 16: "card unknown", 20: "cash unknown"},
        [17, 76],
    ),
    "transfers": (
        {27: "declined", 48: "pending", 8: "cancel", 66: "missing"},
        [35, 67],
    ),
    "returns": (
        {59: "failed", 61: "reversed", 63: "duplicate", 51: "refund"},
        [47, 52],
    ),
}


def norm(t):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", t).casefold()))


def rows(split):
    return pq.read_table(
        f"data/{split}-00000-of-00001.parquet", use_threads=False
    ).to_pylist()


def panel(name, split):
    mapping, other = tasks[name]
    rng = random.Random(640)
    seen = set()
    if split == "test":
        seen.update(norm(r["text"]) for r in rows("train"))
    d = rows(split)
    groups = {}
    for label in [*mapping, *other]:
        pool = [r["text"].strip() for r in d if r["label"] == label]
        rng.shuffle(pool)
        g = groups[label] = []
        for q in pool:
            if norm(q) in seen:
                continue
            seen.add(norm(q))
            g.append([q, mapping.get(label)])
    return groups


def prepare(name):
    from origami.evolve import save_lesson, validate

    groups = panel(name, "train")
    a, b = tasks[name]
    print(name, list(map(len, groups.values())))

    def make(i, n, classes=a):
        assert all(len(groups[k]) >= i + n for k in classes)
        return [groups[k][j] for j in range(i, i + n) for k in classes]

    def teach(i, n):
        return [
            dict(prompt="Support request: " + q + "\nIssue:", answer=" " + y)
            for q, y in make(i, n)
        ]

    def old(i, n):
        return [
            dict(
                prompt=f"Copy the sample number.\nSample: 9\nNumber: 9\nSample: {v}\nNumber:",
                answer=f" {v}",
                pair=str(v // 2),
            )
            for v in range(i, i + n)
        ]

    lesson = dict(
        lessons=teach(0, 40),
        discover=teach(40, 8),
        calibration=teach(48, 4),
        validation=dict(target=teach(52, 12), copy=old(40, 16)),
        test=dict(target=teach(64, 16), copy=old(60, 24)),
        anchors=old(20, 20),
        settings=dict(
            min_pairs=0,
            scoped=True,
            steps=40,
            rounds=3,
            candidates=2,
            lr=0.001,
            tokens=7,
            policy="replay",
            support=0.25,
            seed=42,
            step_projection=True,
        ),
    )
    print(validate(lesson))
    save_lesson(lesson, f"{name}.json")
    with Path(name + ".dev").open("x") as output:
        json.dump(make(80, 40) + make(0, 40, b), output)


def evaluate(name, device):
    from origami import EvidenceSession, EvidenceIntegrator, from_pretrained
    import numpy as np

    a, b = tasks[name]
    tr = panel(name, "train")
    dev = json.loads(Path(name + ".dev").read_text())
    more = [row for k in a for row in tr[k][:48]] + [
        row for k in b for row in tr[k][40:80]
    ]
    if len(more) != 272:
        raise ValueError("Check the revision and class counts")
    labels = [v for _, v in dev + more]
    template = "Support request: {text}\nIssue:"
    with EvidenceSession("model", name, template=template, device=device) as s:
        X, V, R = s.measure([q for q, _ in dev])
        c = s.receiver.fit(X, V, labels[:240], routed=R)
        te = panel(name, "test")
        cases = [(k, x, y) for k, g in te.items() for x, y in g]
        x, v, r = s.measure([q for _, q, _ in cases])
        outputs = {
            key: c.decide(x, v, routed=r, policy=key)
            for key in (
                "adaptive",
                "frozen",
                "evolve",
                "mix",
                "additive",
                "interaction",
            )
        }
        cost = EvidenceIntegrator(false_cost=3).fit(X, V, labels[:240], routed=R)
        outputs["cost3"] = cost.decide(x, v, routed=r)
        print(name, c.selected, c.settings)
    with from_pretrained("model", backend="hf", device=device) as model:
        extra = np.vstack(
            [
                model.states([q for q, _ in more[i : i + 16]], pooled=True)
                for i in range(0, len(more), 16)
            ]
        )
        for n in (432, 512):
            frozen = EvidenceIntegrator().fit(
                np.vstack((X, extra))[:n], [None] * n, labels[:n]
            )
            outputs[f"frozen{n}"] = frozen.decide(x, [None] * len(x), policy="frozen")
    result = []
    for i, (k, q, y) in enumerate(cases):
        pred = {p: row[i].answer for p, row in outputs.items()}
        rec = outputs["adaptive"][i]
        pred.update(
            raw=v[i] if r[i] else None,
            frozen=rec.frozen,
            agree=rec.frozen if rec.evolve == rec.frozen else None,
        )
        result.append(dict(intent=k, expected=y, pred=pred, trace=rec.to_dict()))
    for p in result[0]["pred"]:
        print(
            p,
            sum(t["pred"][p] == t["expected"] for t in result),
            "/",
            len(result),
            "unwanted assignments",
            sum(t["expected"] is None and t["pred"][p] is not None for t in result),
        )
    with Path(name + ".decisions.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["prepare", "evaluate"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for name in tasks:
        if args.operation == "prepare":
            prepare(name)
        else:
            evaluate(name, args.device)
