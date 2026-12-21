"""Summarize a geometry_transfer.py run. Bootstrap whole templates, not heads."""

from pathlib import Path
import sys, json
import numpy as np


def summarize(rows):
    def metrics(arm, template=None):
        r = [
            x
            for x in rows
            if x["arm"] == arm and (template is None or x["context"] % 4 == template)
        ]

        def total(k):
            return sum(x[k] for x in r)

        n = total("n")
        return np.array(
            [total(f) / n for f in ("hits", "fractional", "first", "sink", "ties")]
            + [
                (
                    total("other") / (n - total("first"))
                    if n != total("first")
                    else float("nan")
                ),
                total("out_error") / len(r),
                total("fit") / len(r),
            ]
        )

    print(
        "arm   first-index   tie-adjusted   always-first   top-salience   ties   non-first   output-error   fit+pack-sec"
    )
    for arm in ["uniform", "weighted", "shuffled", "first", "sink"]:
        print(arm, np.round(metrics(arm), 6))
    for rival in ("uniform", "sink"):
        deltas = np.stack(
            [metrics("weighted", i) - metrics(rival, i) for i in range(4)]
        )
        rng = np.random.default_rng(83)
        sample = deltas[rng.integers(0, 4, (20000, 4))].mean(1)
        print("weighted minus", rival, "template bootstrap intervals")
        print(np.round(np.quantile(sample, [0.025, 0.975], axis=0), 6))


if __name__ == "__main__":
    summarize(json.loads(Path(sys.argv[1]).read_text())["rows"])
