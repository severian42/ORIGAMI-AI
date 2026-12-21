"""Cross-check saved panel decisions and counts directly from pinned Parquet, without running models."""

from collections import Counter
from pathlib import Path
from statistics import fmean
from math import isclose
from hashlib import sha256
import json
import argparse


def verify(inputs, out):
    from origami.benchmark import verify_results

    verify_results(inputs, out)
    import pyarrow.parquet as pq
    from origami.benchmark.panel import PINS
    from origami.benchmark.science import SCIENCE_PINS

    def read(p):
        return json.loads((out / p).read_text(encoding="utf-8"))

    def check(ok, what):
        if not ok:
            raise ValueError("Mismatch in " + what)

    def table(key, split="validation"):
        path = inputs / "data" / f"{key}-{split}.parquet"
        expected = (
            SCIENCE_PINS[key][1] if key in SCIENCE_PINS else PINS["data/" + path.name]
        )
        check(sha256(path.read_bytes()).hexdigest() == expected, key + " checksum")
        return pq.read_table(path).to_pylist()

    def correct(y, p):
        check(len(y) == len(p), "length")
        return sum(a == b for a, b in zip(y, p))

    def differences(y, p, q):
        return (
            sum(a == b and a != c for a, b, c in zip(y, p, q)),
            sum(a != b and a == c for a, b, c in zip(y, p, q)),
        )

    tasks = ["sst2", "mrpc", "rte", "cb", "copa"]
    cfg = read("panel.json")
    check(not cfg["smoke"], "smoke")
    pred = read("predictions.json")["predictions"]
    selection = read("decisions.json")
    scores = read("report.json")
    live = read("steering-trace.json")["traces"]
    transfers = read("transfer-predictions.json")
    report = read("transfer.json")["methods"]
    stats = read("steering.json")["tasks"]
    models = ["small", "frozen", "ce", "consistency", "joint"]
    val = {t: table(t) for t in tasks}

    def keys(r):
        return {
            " ".join(r[c].casefold().split())
            for c in ("sentence", "sentence1", "sentence2", "premise", "hypothesis")
            if c in r
        }

    seen = {s for t in tasks for r in val[t] for s in keys(r)}
    for arm in models[2:]:
        log = read(arm + "/work.json")
        loss = [row["dev"] for row in log["history"]]
        best = float("inf")
        signal = 0
        for epoch, v in enumerate(loss, 1):
            if best - v >= 0.005:
                best, signal = v, epoch
            if epoch >= 4 and epoch - signal >= 2:
                break
        check(
            epoch == len(loss) and epoch >= 4 and epoch - signal >= 2,
            arm + " convergence",
        )
        check(log["selected_epoch"] == 1 + loss.index(min(loss)), arm + " selection")
        check(isclose(log["reloaded"], min(loss), abs_tol=0.0001), arm + " reload")

    gains = []
    for t in tasks:
        train = table(t, "train")
        for part in ("fit", "dev"):
            for i in cfg["partition"][t][part]:
                k = keys(train[i])
                check(seen.isdisjoint(k), t + " split overlap")
                seen.update(k)
        y = [r["label"] for r in val[t]]
        k = 3 if t == "cb" else 2
        for a in models:
            choice = selection["scores"][a][t]
            d = choice["dev"]
            pick = max(
                ("mean", "first", "plain", "simple_mix", "contrast", "mix"), key=d.get
            )
            if d[pick] - d["mean"] < 2:
                pick = "mean"
            check(
                pick == choice["policy"] and pred[a][t][pick] == pred[a][t]["selected"],
                "chosen receiver",
            )
            for method, p in pred[a][t].items():
                row = scores["scores"][t][a][method]
                check(
                    len(y) == row["total"] and all(0 <= j < k for j in p),
                    t + " classes",
                )
                cm = Counter(zip(y, p))
                f = fmean(
                    2 * cm[j, j] / max(1, p.count(j) + y.count(j)) for j in range(k)
                )
                check(
                    correct(y, p) == row["correct"]
                    and isclose(f, row["macro_f1"])
                    and isclose(correct(y, p) / len(y), row["accuracy"]),
                    t + "/" + a + "/" + method,
                )
        rival = max(
            ["ce", "consistency"],
            key=lambda a: selection["scores"][a][t]["dev"][
                selection["scores"][a][t]["policy"]
            ],
        )
        check(
            selection["conventional"][t]
            == [rival, selection["scores"][rival][t]["policy"]],
            t + " rival",
        )
        f, h = differences(y, pred["joint"][t]["selected"], pred[rival][t]["selected"])
        paired = scores["paired"][t]["conventional"]
        check((f, h) == (paired["fixes"], paired["harms"]), t + " pairing")
        if t in tasks[:3]:
            gains.append((f - h) / len(y))
        check(
            [r["idx"] for r in val[t][:24]] == [s["idx"] for s in live[t]],
            "steering identities",
        )
        check(all(row["restored"] for row in live[t]), "restoration flags")
        for m, count in stats[t]["correct"].items():
            check(
                correct(y[:24], [s["predictions"][m] for s in live[t]]) == count,
                t + " steering",
            )
        for a, values in transfers.items():
            for m, p in values[t].items():
                s = report[a][t]["scores"][m]
                check(
                    correct(y, p) == s["correct"]
                    and correct(pred["joint"][t]["mean"], p) == s["agree"],
                    t + " transfer",
                )
        print(t, len(y), "verified")
    check(
        isclose(
            fmean(gains), scores["primary"]["conventional"]["delta"], abs_tol=1.0e-12
        ),
        "primary macro average",
    )
    science = read("science.json")
    start = 0
    for task in ["ARC-Easy", "ARC-Challenge"]:
        data = table(task)
        y = [r["choices"]["label"].index(r["answerKey"]) for r in data]
        check(len(y) == science["counts"][task], "ARC denominator")
        for a in models:
            votes = read("science/" + a + ".json")["predictions"]
            for method, n in science["scores"][task][a].items():
                check(
                    correct(y, votes[method][start : start + len(y)]) == n,
                    task + " " + method,
                )
        start += len(y)
        print(task, len(y), "verified")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive",
        action="store_true",
        help="Check bundled aggregate contents and arithmetic only. No data downloads.",
    )
    p.add_argument("inputs", type=Path, nargs="?")
    p.add_argument("output", type=Path, nargs="?")
    a = p.parse_args()
    if a.archive:
        if a.inputs or a.output:
            p.error("Use --archive alone")
        from origami.benchmark import verify_archive

        verify_archive(
            json.loads(
                (
                    Path(__file__).resolve().parents[2] / "benchmarks/panel-40.json"
                ).read_text()
            )
        )
        print(
            "Bundled aggregate and arithmetic checked. Per-item predictions and uncertainty require a local run."
        )
    else:
        if not a.inputs or not a.output:
            p.error("Supply inputs and output, or --archive")
        verify(a.inputs, a.output)
