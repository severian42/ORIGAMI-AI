"""Score JSONL files from receiver_checks.py. The template is the resampling unit."""

from pathlib import Path
from collections import Counter
import json, re, sys
import numpy as np
from receiver_checks import cases

MATCHED = ("preserve", "pool", "contrast", "adaptive", "reverse")
PRIMARY = MATCHED + ("short",)
FREE = ("direct", "short", "contrast", "adaptive")


def score(paths):
    fixtures = {
        (i, s): (notes, q, x.casefold(), y.casefold(), sel)
        for i, s, notes, q, x, y, sel in cases()
    }
    panels = {}
    setup = {}
    for f in paths:
        header, *rows = map(json.loads, Path(f).read_text().splitlines())
        model = header["model"]
        assert model not in panels
        predictions = {}
        for d in rows:
            key = (d["case"], d["swap"], d["extract"], d["policy"])
            assert key not in predictions
            predictions[key] = d
        assert set(predictions) == {
            (i, s, e, p)
            for i, s in fixtures
            for e in [True, False]
            for p in (PRIMARY if e else FREE)
        }
        for i, s in fixtures:
            assert (
                len(
                    {
                        tuple(
                            predictions[i, s, True, p]["work"][k]
                            for k in ("prefills", "prompt_tokens", "generated_tokens")
                        )
                        for p in MATCHED
                    }
                )
                == 1
            )
            assert (
                len(
                    {
                        tuple(predictions[i, s, e, p]["selected"])
                        for e in [True, False]
                        for p in (PRIMARY if e else FREE)
                    }
                )
                == 1
            )
        panels[model] = predictions
        setup[model] = header

    def get(m, i, s, kind, p):
        return panels[m][i, s, kind != "mentions", p]

    def correct(m, i, s, kind, p):
        _, _, x, y, _ = fixtures[i, s]
        d = get(m, i, s, kind, p)
        if kind == "mentions":
            words = re.findall(r"\b\w+\b", d["text"].casefold())
            return x in words and y not in words
        if kind == "first":
            return d["control"].get("first_piece", d["text"]).strip().casefold() == x
        return d["text"].strip().casefold() == x

    def matrix(kind, p):
        return np.array(
            [[correct(m, i, s, kind, p) for i, s in fixtures] for m in panels],
            dtype=int,
        )

    output = {"setup": setup, "model_order": list(panels)}
    shared = [get(m, i, s, "extract", "adaptive") for m in panels for i, s in fixtures]
    output["recovered"] = sum(
        set(d["selected"]) == fixtures[d["case"], d["swap"]][-1] for d in shared
    )
    output["actions"] = dict(Counter(d["control"]["reason"] for d in shared))
    output["ingestion"] = {
        k: sum(d["ingest"][k] for d in shared) for k in shared[0]["ingest"]
    }
    output["last_word"] = sum(
        notes[next(j for j in sel if notes[j].split()[0] != "The")]
        .split()[-1]
        .strip(".")
        .casefold()
        == x
        for notes, q, x, y, sel in fixtures.values()
    ) * len(panels)
    for kind, policies in (
        ("extract", PRIMARY),
        ("first", PRIMARY),
        ("mentions", FREE),
    ):
        output[kind] = {}
        vals = {p: matrix(kind, p) for p in policies}
        ref = vals["adaptive"]
        for p, v in vals.items():
            work = [get(m, i, s, kind, p)["work"] for m in panels for i, s in fixtures]
            output[kind][p] = dict(
                total=int(v.sum()),
                by_model=v.sum(1).tolist(),
                both=int(v.reshape(-1, 2).prod(-1).sum()),
                hard=int(v[:, 12:].sum()),
                gain=int((ref > v).sum()),
                harm=int((ref < v).sum()),
                work={k: sum(row[k] for row in work) for k in work[0]},
            )
        rivals = (
            ("preserve", "contrast", "pool")
            if kind != "mentions"
            else ("short", "contrast", "direct")
        )

        def unit(p):
            return vals[p].reshape(len(panels), -1, 2).mean((0, 2))

        effects = np.array([unit("adaptive") - unit(p) for p in rivals])
        draws = np.random.default_rng(292).integers(
            0, effects.shape[1], (20000, effects.shape[1])
        )
        output[kind]["delta"] = float(effects.mean(1).min())
        output[kind]["interval"] = np.quantile(
            effects[:, draws].mean(2).min(0), [0.025, 0.975]
        ).tolist()
    return output


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1:]), indent=2))
