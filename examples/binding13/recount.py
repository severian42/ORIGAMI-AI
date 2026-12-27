"""CPU-only check and paired analysis of the complete, frozen experiment."""

from pathlib import Path
import sys
import numpy as np
from fit_study import paths, locked
from origami.evolve.nexus import _read, _file, _atomic, digest
from origami import score_bindings, binding_profile


def compare(left, right):
    a, b = np.asarray(left, bool), np.asarray(right, bool)
    return dict(
        gains=int((~a & b).sum()), losses=int((a & ~b).sum()), both=int((a & b).sum())
    )


def interval(values):
    v = np.array(values, float)
    r = np.random.default_rng(1313)
    d = r.choice(v, size=(20000, len(v))).mean(axis=1)
    return [
        round(float(x) * 100, 3) for x in (v.mean(), *np.percentile(d, [2.5, 97.5]))
    ]


def summary(root):
    seal = locked(root)
    if seal != (root / "history.lock").read_text().strip():
        raise ValueError("Wrong training seal")
    outcomes = {}
    pairs = {}
    same = None
    for key in ("qwen", "smol"):
        out = root / "audit" / key
        panel = _read(out / "panel.json")["panel"]
        stamp = digest(panel)
        if same is None:
            same = stamp
        if stamp != same:
            raise ValueError("Different populations")
        cluster = [
            tuple(sorted(r["answer"] for r in e["rows"][:2])) for e in panel["fresh"]
        ]
        if len(set(cluster)) != 28 or cluster[:28] != cluster[28:]:
            raise ValueError("Check pairing")
        style = np.array([e["style"] for e in panel["fresh"]])
        pts = {}
        for name, cfg in [(key + "-base", None)] + list(paths(root, key)):
            r = _read(out / (name + ".json"))
            if (r["inputs"], r["seal"], r["vectors"]) != (
                stamp,
                seal,
                _file(out / (name + ".npy")),
            ):
                raise ValueError("Record mismatch")
            if cfg:
                run = _read(root / name / "run.json")
                if run["spec"]["candidate"] != r["weights"]:
                    raise ValueError("Wrong checkpoint")
            for part in ("fresh", "familiar"):
                s = r[part]
                if score_bindings(panel[part], s["answers"]) != {
                    k: v for k, v in s.items() if k != "answers"
                }:
                    raise ValueError("Free generation recount")
            for part, rows in (
                ("prior", panel["prior"]),
                ("qa", sum([x["rows"] for x in panel["qa"]], [])),
                ("guard", panel["replay"]),
            ):
                if [
                    x["answer"] == y
                    for x, y in zip(rows, r[part]["answers"], strict=True)
                ] != r[part]["hits"]:
                    raise ValueError("Auxiliary recount")
            control = [
                x["answer"] == y
                for x, y in zip(panel["protect"], r["controls"]["answers"], strict=True)
            ]
            old = r["guard"]["hits"] + control
            if cfg is None:
                original = old
            ext = np.array(r["qa"]["hits"]).reshape(-1, 4)
            prior = np.array(r["prior"]["hits"]).reshape(-1, 4)
            d = r["details"]
            labels = np.array([e["labels"] for e in d])

            def field(method, k):
                return np.array([e["runs"][method][k] for e in d])

            native = field("native", "top")
            correct = native == labels
            opposite = labels.reshape(-1, 2)[:, ::-1].reshape(labels.shape)
            edits = {}
            for method in (
                "native",
                "restore",
                "erase",
                "reverse",
                "rotate",
                "transplant",
            ):
                pred = field(method, "top")
                margin = field(method, "margin")
                if (
                    not np.array_equal(pred == labels, field(method, "correct"))
                    or not np.isfinite(margin).all()
                ):
                    raise ValueError("Decision disagreement")
                edits[method] = dict(
                    top=int((pred == labels).sum()),
                    margin=float(margin.mean()),
                    conditional_flip=int(((pred == opposite) & correct).sum()),
                    flips=int((pred == opposite).sum()),
                    **compare(correct, pred == labels),
                )
            if any(x["runs"]["native"] != x["runs"]["restore"] for x in d):
                raise ValueError("Failed restoration")
            l = np.array([x["lens"] for x in d])
            D = np.load(out / (name + ".npy"), allow_pickle=False).reshape(56, 2, -1)
            cos = (D[:, 0] * D[:, 1]).sum(-1) / np.maximum(
                1e-12, np.linalg.norm(D, axis=-1).prod(-1)
            )
            f = r["fresh"]
            ans = np.array(f["answers"], object).reshape(-1, 2, 2, 2)
            gold = np.array(
                [[row["answer"] for row in g["rows"]] for g in panel["fresh"]], object
            )
            valid = (ans.reshape(56, 8) == gold[:, :1]) | (
                ans.reshape(56, 8) == gold[:, 1:2]
            )
            ok = np.array(f["hits"]).reshape(56, 8)
            pts[name] = dict(rows=ok, complete=ok.all(1), qa=ext.all(1), old=old)
            outcomes[name] = dict(
                exploratory_pattern=binding_profile(panel["fresh"], f["answers"]),
                rows=f["exact"],
                quartets=f["quartets"],
                complete=f["complete"],
                reversals=f["reversals"],
                familiar=r["familiar"]["complete"],
                familiar_rows=r["familiar"]["exact"],
                unchanged=int((ans[:, :, 0] == ans[:, :, 1]).sum()),
                invalid=int((~valid).sum()),
                qa=int(ext.sum()),
                qa_cases=int(ext.all(1).sum()),
                qa_total=len(ext),
                prior=int(prior.sum()),
                prior_cases=int(prior.all(1).sum()),
                guard=sum(old),
                previous=compare(original, old),
                protected=[
                    compare(original[i:j], old[i:j])
                    for i, j in ((0, 48), (48, 80), (80, 112), (112, 144))
                ],
                edits=edits,
                lens=float(l.mean()),
                lens_positive=int((l > 0).sum()),
                cos=float(cos.mean()),
                raw_norm=float(np.linalg.norm(D, axis=-1).mean()),
                prefill=r["prefill"],
                audit_seconds=r["seconds"],
                train_seconds=run["seconds"] if cfg else 0.0,
                picked=run["spec"]["picked"] if cfg else None,
                peak=r["peak"],
                early=int((correct & ~ok).sum()),
                retokenized=int((~correct & ok).sum()),
            )
        for mode in ("ce", "point", "output", "mean", "wrong", "base"):

            def lookup(seed, m):
                return pts[f"{key}-{seed}-{m}" if m != "base" else key + "-base"]

            comp = {}
            for fieldname in ("complete", "rows", "qa"):
                a = np.array([lookup(s, mode)[fieldname] for s in (313, 1979)])
                b = np.array([lookup(s, "binding")[fieldname] for s in (313, 1979)])
                diff = (
                    (b.astype(float) - a)
                    .reshape(2, len(style) if fieldname != "qa" else a.shape[1], -1)
                    .mean(-1)
                )
                case = diff.mean(0)
                comp[fieldname] = dict(
                    paired=compare(a, b),
                    seeds=diff.mean(-1).tolist(),
                    interval=interval(
                        case if fieldname == "qa" else case.reshape(2, 28).mean(0)
                    ),
                )
                if fieldname != "qa":
                    comp[fieldname]["template"] = interval(
                        [case[style == k].mean() for k in range(8)]
                    )
            pairs[key + "-vs-" + mode] = comp
    return dict(seal=seal, panel=same, results=outcomes, differences=pairs)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = summary(root)
    _atomic(root / "results.json", result)
    for name, r in result["results"].items():
        print(
            name,
            r["complete"],
            r["rows"],
            r["familiar"],
            r["qa_cases"],
            r["previous"]["losses"],
        )
    for name, r in result["differences"].items():
        print(name, r["complete"]["interval"], r["rows"]["interval"])
