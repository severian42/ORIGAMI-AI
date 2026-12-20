"""SQuAD normalized exact match and token F1 with paired article-level resampling."""

from collections import Counter
from pathlib import Path
import json, sys
import numpy as np
from document_checks import MODELS, inputs
from origami.portable.spans import norm, WORD


def compare(pred, refs):
    x = norm(pred)

    def f(y):
        if not x or not y:
            return float(x == y)
        return (
            2
            * sum((Counter(x.split()) & Counter(y.split())).values())
            / (len(x.split()) + len(y.split()))
        )

    return [max(f(y) for y in refs), float(x in refs)]


def score(root):
    keys = list(map(json.loads, (root / "held.key.jsonl").read_text().splitlines()))
    raw = list(map(json.loads, (root / "predictions.jsonl").read_text().splitlines()))
    inps = inputs(root, "held")
    assert len(keys) == len(inps) and len(raw) == len(keys) * len(MODELS)
    rows = {(v["model"], v["id"]): v for v in raw}
    assert len(rows) == len(raw)
    articles = list(dict.fromkeys(k["article"] for k in keys))
    N = len(articles)
    assert N > 0 and len(keys) == 4 * N
    policies = list(raw[0]["answers"])
    # M x article x item x score
    values = {p: np.zeros((len(MODELS), N, 4, 2)) for p in policies}
    lengths = []
    representable = []
    for j, (r, k) in enumerate(zip(inps, keys, strict=True)):
        assert (
            r["id"] == k["id"]
            and k["group"] == ["multi", "multi", "single", "null"][j % 4]
            and articles[j // 4] == k["article"]
        )
        refs = set(norm(a["text"]) for a in k["answers"]) - {""} or {""}
        if k["group"] == "multi":
            lengths.append(min(len(a["text"].split()) for a in k["answers"]))
            words = list(WORD.finditer(r["passage"]))
            representable.append(
                any(
                    norm(r["passage"][w.start() : v.end()]) in refs
                    for i, w in enumerate(words)
                    for v in words[i : i + 16]
                )
            )
        for m, model in enumerate(MODELS):
            row = rows[model, k["id"]]
            for p in policies:
                values[p][m, j // 4, j % 4] = compare(row["answers"][p], refs)
    scores = {}
    for p, v in values.items():
        scores[p] = dict(
            multi=v[:, :, :2].mean((0, 1, 2)).tolist(),
            exact=int(v[:, :, :2, 1].sum()),
            by_model=v[:, :, :2].mean((1, 2)).tolist(),
            single=v[:, :, 2].mean((0, 1)).tolist(),
            null=float(v[:, :, 3, 1].mean()),
            all=v.mean((0, 1, 2)).tolist(),
            refused=sum(not r["answers"][p] for r in raw),
        )
    rng = np.random.default_rng(2606)
    idx = rng.integers(0, N, (20000, N))
    rivals = ["native", "grounded", "lexical", "pointer", "cosine"]

    def unit(p):
        return values[p][:, :, :2, 0].mean((0, 2))

    effects = {}
    for p in rivals + ["static", "shifted", "shift_rel", "strongest"]:
        diffs = np.stack(
            [
                unit("relational") - unit(q)
                for q in (rivals if p == "strongest" else [p])
            ]
        )
        rival = min(rivals, key=lambda q: -unit(q).mean()) if p == "strongest" else p
        diff = values["relational"][:, :, :2] - values[rival][:, :, :2]
        effects[p] = dict(
            rival=rival,
            delta=float(diffs.mean(1).min()),
            interval=np.quantile(
                diffs[:, idx].mean(-1).min(0), [0.025, 0.975]
            ).tolist(),
            better=int((diff[:, :, :, 0] > 0).sum()),
            worse=int((diff[:, :, :, 0] < 0).sum()),
            fixed=int((diff[:, :, :, 1] > 0).sum()),
            spoiled=int((diff[:, :, :, 1] < 0).sum()),
        )
    for p in ["native", "relational", "protect_cosine", "cosine"]:
        if "protect" not in policies:
            continue
        diff = unit("protect") - unit(p)
        effects["protect_vs_" + p] = dict(
            delta=float(diff.mean()),
            interval=np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist(),
        )
    cost = {k: sum(r["work"][k] for r in raw) for k in raw[0]["work"]}
    cost["feature_seconds"] = sum(r["feature_seconds"] for r in raw)
    cost["rank_seconds"] = sum(r["details"]["relational"]["seconds"] for r in raw)
    return dict(
        models=MODELS,
        scores=scores,
        effects=effects,
        cost=cost,
        multi_min_words=float(np.mean(lengths)),
        word_boundary_ceiling=sum(representable),
    )


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
