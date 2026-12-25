"""Recount labels, crossings and binary answers with a separate scalar implementation."""

from collections import Counter
from pathlib import Path
import argparse, re, math, numpy as np
from data38 import read, sha, SPLITS, TASKS
from lock38 import check, MODELS


def grams(x, n):
    return Counter(zip(*(x[j:] for j in range(n))))


def label(task, w, j, q):
    if task == "roles":
        return int(w["names"][q] == w["names"][1 - j])
    if task == "keys":
        key = w["colors"][q]
        east = w["colors"][j]
        return int(key == east)
    if task == "records":
        events = [(k, k != j) for k in (0, 1)]
        history = []
        for k in w["order"]:
            initial = events[k][1]
            history.append(
                (k, not initial if any(k == i for i, _ in history) else initial)
            )
        return int(dict(history)[q])
    heading = 1j
    loc = 0j
    for c in w["paths"][j]:
        if c == "F":
            loc += heading
        elif c == "L":
            heading *= 1j
        elif c == "R":
            heading *= -1j
        else:
            raise ValueError("Move")
    assert loc.real != 0
    return int(loc.real > 0 if q == 0 else loc.real < 0)


def validate(root, paired):
    digests = read(root / "cases/manifest.json")
    for name, d in digests.items():
        assert sha(root / "cases" / name) == d
    for t in TASKS:
        src = root / "cases" / t
        used = set()
        names = set()
        for s, n in SPLITS.items():
            rows = read(src / (s + ".json"))
            answers = read(src / (s + ".truth"))
            specs = read(src / (s + ".worlds"))
            assert len(rows) == 2 * n == len(answers) and len(specs) == n
            for i, (g, w, j) in enumerate(specs):
                if t == "turns":
                    x, y = w["paths"]
                    for k in (1, 2, 3):
                        assert grams(x, k) == grams(y, k)
                    orbit = tuple(sorted(grams(x, 3).items())), x[:2]
                else:
                    orbit = tuple(sorted(w["names"]))
                    if s in ("teach", "dev"):
                        names.update(orbit)
                    if s == "test":
                        assert not names.intersection(orbit)
                assert orbit not in used
                used.add(orbit)
                for q in (0, 1):
                    r = rows[2 * i + q]
                    truth = label(t, w, j, q)
                    assert label(t, w, 1 - j, q) == 1 - truth == label(t, w, j, 1 - q)
                    assert r["group"] == g and answers[2 * i + q] == [r["id"], truth]
                    for key in ("x", "alt") if s in ("teach", "dev") else ("x",):
                        a, b = r[key]
                        assert a != b
                        assert Counter(re.findall(r"\w+|[^\w\s]", a)) == Counter(
                            re.findall(r"\w+|[^\w\s]", b)
                        )
                        assert a.split("\n")[-1] == b.split("\n")[-1]
                        for index, text in enumerate((a, b)):
                            body, question = text.rsplit("\n", 1)
                            assert (
                                body
                                == rows[2 * i + 1 - q][key][index].rsplit("\n", 1)[0]
                            )
                            words = re.findall(r"\w+", body)
                            if t == "turns":
                                seq = "".join(
                                    v[0].upper()
                                    for v in words
                                    if v in ("left", "right", "forward")
                                )
                                assert seq == w["paths"][j ^ index]
                            else:
                                assert w["names"][q] in re.findall(r"\w+", question)
                                if t == "roles":
                                    assert words.index(
                                        w["names"][index ^ j]
                                    ) < words.index(w["names"][1 - index ^ j])
                                if t == "records":
                                    events = [
                                        r
                                        for r in body.split(".")
                                        if w["names"][q] in r.split()
                                    ]
                                    assert len(events) == 2 and (
                                        ("open" in events[-1].split())
                                        == bool(truth ^ index)
                                    )
                                if t == "keys":
                                    owner = next(
                                        v
                                        for v in body.split(".")
                                        if w["names"][q] in v.split()
                                    )
                                    keycolor = next(
                                        u for u in w["colors"] if u in owner.split()
                                    )
                                    east = next(
                                        v
                                        for v in body.split(".")
                                        if "east" in v.split()
                                    )
                                    assert (keycolor in east.split()) == bool(
                                        truth ^ index
                                    )


def verify(root, paired):
    validate(root, paired)
    folder = root / "locked"
    results = read(root / "results.json")
    gates = read(root / "gates.json")
    assert check(root, folder) == gates["seal"] == results["seal"]
    total = 0
    for k, cell in results["cells"].items():
        _, t = k.split("-")
        gate = gates["table"][k]
        assert cell["gate"] == gate
        info = read(folder / k / "choice.json")
        for split in ("verify", "protect", "test"):
            truth = read(root / "cases" / t / (split + ".truth"))
            with np.load(folder / k / (split + ".npz"), allow_pickle=False) as data:
                if paired:
                    assert list(data["groups"]) == [
                        r["group"]
                        for r in read(root / "cases" / t / (split + ".json"))[::2]
                    ]
                else:
                    assert list(data["ids"]) == [r[0] for r in truth]
                preds = {
                    m: data[m].tolist()
                    for m in data.files
                    if m not in ("groups", "ids")
                }
            baseline = "raw" if paired else "incumbent"
            proposal = "proposal" if paired else "context"
            target = (
                [y for _, y in truth[::2]]
                if paired
                else [v for _, y in truth for v in (y, 1 - y)]
            )
            for name, out in (("ordinary", "ordinary_gated"), (proposal, "gated")):
                preds[out] = preds[name] if gate[name]["accepted"] else preds[baseline]
            for m in cell["metrics"] if split == "test" else (proposal, "ordinary"):
                old = [
                    int(x == y) for x, y in zip(preds[baseline], target, strict=True)
                ]
                new = [int(x == y) for x, y in zip(preds[m], target, strict=True)]
                a, b = (
                    (old, new)
                    if paired
                    else ([x * y for x, y in zip(v[::2], v[1::2])] for v in (old, new))
                )
                saved = (
                    cell["metrics"][m]
                    if split == "test"
                    else gate[m]["verification" if split == "verify" else "protected"]
                )
                assert sum(b) == saved["after"] and sum(a) == saved["before"]
                assert sum(x > y for x, y in zip(old, new)) == saved["broken"]
                assert sum(x < y for x, y in zip(old, new)) == saved["rescued"]
                n = 1 if paired else 2
                delta = [
                    sum(b[i : i + n]) - sum(a[i : i + n]) for i in range(0, len(b), n)
                ]
                w = sum(x > 0 for x in delta)
                l = sum(x < 0 for x in delta)
                assert saved["p"] == sum(
                    math.comb(w + l, j) for j in range(l + 1)
                ) / 2 ** (w + l)
                if split == "test":
                    total += 1
                    if not paired:
                        assert sum(new) == saved["items"]
                        assert (
                            sum(all(new[i : i + 4]) for i in range(0, len(new), 4))
                            == saved["worlds"]
                        )
                        if m == "bag":
                            assert sum(b) == 0 and sum(new) == len(b)
        for name in (proposal, "ordinary"):
            r = gate[name]
            v = r["verification"]
            p = r["protected"]
            if paired:
                metric = "hits"
                base = info["before"]
                new = (
                    info["search"][info["selected"]]["best"]
                    if name == proposal
                    else info["ordinary"]
                )
                den = new["n"]
                n = v["n"]
                hits = p["before"]
            else:
                metric = "pairs"
                base = info["scores"][info["incumbent"]][metric]
                new = (
                    info["search"][info["selected"]]["best"]
                    if name == proposal
                    else max(
                        [
                            info["search"]["ordinary"]["best"],
                            info["controls"]["extra"]["best"],
                        ],
                        key=lambda x: x["pairs"],
                    )
                )
                den = new["total"]
                n = v["total"]
                hits = p["held"]
            passed = (
                base * 10 < 9 * den
                and new[metric] > base
                and 50 * (v["after"] - v["before"]) >= n
                and v["p"] <= 0.00625
                and hits > 0
                and p["broken"] == 0
            )
            assert passed == r["accepted"]
    print(
        "Checked",
        total,
        "cell/method outcomes and",
        2 * len(results["cells"]),
        "decisions",
        root,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--crossed", action="store_true")
    a = p.parse_args()
    verify(a.root, a.crossed)
