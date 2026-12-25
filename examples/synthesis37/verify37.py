"""Scalar recount of the locked paired outcomes. Optional direct public label verification."""

import json, hashlib, math, argparse, re
from pathlib import Path
import numpy as np
from data37 import TASKS, SPLITS, read, sha, DIR


def recount(root, out, gates, result, raw):
    data = read(root / "cases/data.json")
    for f, digest in data.items():
        if sha(root / "cases" / f) != digest:
            raise ValueError(f)
    manifest = read(out / "seal.json")
    for k, folder in [("inputs", root), ("outputs", out)]:
        for f, digest in manifest[k].items():
            if sha(folder / f) != digest:
                raise ValueError(f)
    assert result["seal"] == gates["seal"] == sha(out / "seal.json")
    stats = {}
    for task in TASKS:
        public = {}
        if raw and task != "paths":
            from origami.benchmark.panel import SOURCE, PINS
            import pyarrow.parquet as pq

            for name, tag in (("train", "train"), ("validation", "val")):
                f = raw / f"{task}-{name}.parquet"
                assert sha(f) == PINS["data/" + f.name]
                for row in pq.read_table(f).to_pylist():
                    public[tag + str(row["idx"])] = (
                        int(row["label"]),
                        [" ".join(row[k].split()).casefold() for k in SOURCE[task]],
                    )
        seen = set()
        for split in SPLITS:
            rows = read(root / "cases" / task / (split + ".truth"))
            prompts = read(root / "cases" / task / (split + ".json"))
            current = set()
            for (i, y, g), p in zip(rows, prompts, strict=True):
                assert i == p["id"] and not seen.intersection(g)
                current.update(g)
                if split != "test":
                    assert len(current) >= 1
                for form in ("x", "alt") if "alt" in p else ("x",):
                    if task == "paths":
                        steps = [
                            [
                                DIR.index(s)
                                for s in re.findall(
                                    r"\b(?:" + "|".join(DIR) + r")\b", q
                                )
                            ]
                            for q in p[form]
                        ]
                        assert steps[1] == [8 - j for j in steps[0]]
                        l = sorted(steps[0])
                        assert i == "".join(map(str, min(l, sorted(steps[1]))))
                        x = sum((j % 3) - 1 for j in l)
                        z = sum(j // 3 - 1 for j in l)
                        assert y == [0, 1, 2][int(np.sign(x)) + 1] + 3 * (
                            int(np.sign(z)) + 1
                        )
                    elif public:
                        assert public[i] == (y, g)
                        assert all(s in q.casefold() for s in g for q in p[form])
            seen.update(current)
            if split in ("teach", "dev"):
                continue
            for arch in ("q3", "s3"):
                key = arch + "-" + task
                gate = gates["cells"][key]
                assert result["cells"][key]["gate"] == gate
                with np.load(out / key / (split + ".npz"), allow_pickle=False) as file:
                    assert list(file["keys"]) == [r[0] for r in rows]
                    pred = {m: file[m].tolist() for m in file.files if m != "keys"}
                pred["raw"] = pred["legacy"][0]
                pred["gated"] = (
                    pred["proposal"] if gate["accepted"] else pred["existing"]
                )

                def count(m):
                    wins = losses = a = b = broken = rescued = pairs = novel = (
                        missed
                    ) = 0
                    for j, (_, y, _) in enumerate(rows):
                        before = after = 0
                        for s, expected in enumerate(
                            (y, (8 if task == "paths" else 1) - y)
                        ):
                            old = pred["existing"][j][s] == expected
                            new = pred[m][j][s] == expected
                            miss = all(v[j][s] != expected for v in pred["legacy"])
                            before += old
                            after += new
                            broken += old and not new
                            rescued += new and not old
                            novel += new and miss
                            missed += miss
                        wins += after > before
                        losses += before > after
                        pairs += after == 2
                        a += before
                        b += after
                    p = sum(
                        math.comb(wins + losses, j) for j in range(losses + 1)
                    ) / 2 ** (wins + losses)
                    return (
                        dict(
                            before=a,
                            after=b,
                            broken=broken,
                            rescued=rescued,
                            novel=novel,
                            wins=wins,
                            losses=losses,
                            pair=pairs,
                            p=p,
                            items=len(rows) * 2,
                        ),
                        missed,
                    )

                if split != "test":
                    table = gate["verification" if split == "verify" else "protected"]
                    observed, _ = count("proposal")
                    assert all(
                        observed[k] == v for k, v in table.items() if k != "gain"
                    )
                else:
                    for m, item in result["cells"][key]["methods"].items():
                        observed, missed = count(m)
                        assert all(item[k] == v for k, v in observed.items())
                        assert result["cells"][key]["all_wrong"] == missed
                        stats.setdefault(m, []).append(
                            observed["after"] / observed["items"]
                        )
                    selection = read(out / key / "selection.json")
                    base = selection["existing"][selection["incumbent"]]
                    best = selection["searches"][selection["selected"]]["best"]
                    v, g = gate["verification"], gate["protected"]
                    ok = (
                        base["accuracy"] < 0.9
                        and best["items"] > base["items"]
                        and (v["after"] - v["before"]) * 50 >= v["items"]
                        and v["p"] <= 0.00625
                        and g["before"] > 0
                        and g["broken"] == 0
                    )
                    assert ok == gate["accepted"]
    assert len(stats) == 12
    for m, v in stats.items():
        assert (
            len(v) == 8 and abs(sum(v) / 8 - result["summary"][m]["accuracy"]) < 1e-12
        )
    print(
        "Verified eight gates and 96 method-by-task outcomes",
        "with original source labels" if raw else "using saved labels",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out", "gates", "result"):
        p.add_argument(k, type=Path)
    p.add_argument("--raw", type=Path)
    a = p.parse_args()
    recount(a.root, a.out, read(a.gates), read(a.result), a.raw)
