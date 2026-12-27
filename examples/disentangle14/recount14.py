"""Check all run digests and paired estimates offline without importing MLX."""

import sys
from pathlib import Path
import numpy as np
from fit import SEEDS, design, seal
from origami import order_profile
from origami.evolve.nexus import _read, digest, _file


def change(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return dict(
        gained=int((~a & b).sum()), lost=int((a & ~b).sum()), kept=int((a & b).sum())
    )


def interval(effects):
    counts = np.asarray(effects, float)
    draw = np.random.default_rng(14309).choice(
        counts, size=(20000, len(counts)), replace=True
    )
    return [
        float(counts.mean()) * 100,
        *[float(v * 100) for v in np.quantile(draw.mean(1), [0.025, 0.975])],
    ]


def paired(a, b, frames=None):
    diff = np.array(a, float) - np.array(b, float)
    ev = diff.mean(0)
    res = dict(
        cases=interval(ev),
        seeds=(100 * diff.mean(1)).tolist(),
        ahead=int((diff > 0).sum()),
        behind=int((diff < 0).sum()),
        ties=int((diff == 0).sum()),
    )
    if frames is not None:
        res["frames"] = interval([ev[frames == i].mean() for i in sorted(set(frames))])
    return res


def inspect_edits(entries):
    summary = {}
    for offset, tag in enumerate(("role", "order")):
        records = entries[offset::2]

        def field(m, k):
            return np.array([x["runs"][m][k] for x in records])

        gold = np.array([x["labels"] for x in records])
        other = gold.reshape(-1, 2)[:, ::-1].reshape(gold.shape)
        native = field("native", "top")
        if any(x["runs"]["native"] != x["runs"]["restore"] for x in records):
            raise ValueError("Activation restoration failed")
        correct = native == gold

        def patterns(m):
            # Convert signed margins to fixed-name margins before taking contrasts.
            values = np.where(gold == gold[:, 0:1], m, -m)
            L, A, Q = 1 - 2 * np.indices((2, 2, 2)).reshape(3, 8)
            return dict(
                position=float(np.abs((values * (L * A)).mean(1)).mean()),
                role=float((values * A * Q).mean(1).mean()),
                ordinal=float((values * L * A * Q).mean(1).mean()),
            )

        edits = {}
        for method in records[0]["runs"]:
            top = field(method, "top")
            m = field(method, "margin")
            if (
                not np.array_equal(top == gold, field(method, "correct"))
                or not np.isfinite(m).all()
            ):
                raise ValueError("Readout mismatch")
            edits[method] = dict(
                correct=int((top == gold).sum()),
                flipped=int(((top == other) & correct).sum()),
                changed=int((top != native).sum()),
                margin=float(m.mean()),
                **change(correct, top == gold),
            )
        summary[tag] = dict(
            actions=edits,
            hidden=patterns(np.array([x["lens"] for x in records])),
            final=patterns(field("native", "margin")),
        )
    return summary


def qa_summary(inputs, answers):
    rows = sum([a["rows"] for a in inputs["articles"]], []) + inputs["guards"]
    forced = []
    valid = []
    hits = []
    ties = []
    opposite = []
    for r, a in zip(rows, answers, strict=True):
        options = r.get("options", ["A", "B"])
        scores = a["scores"]
        if (
            len(options) != len(scores)
            or options[np.argmax(scores)] != a["forced"]
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Forced choice mismatch")
        forced.append(a["forced"] == r["answer"])
        hits.append(a["correct"])
        ties.append(a["tie"])
        opposite.append(
            options[len(options) - 1 - int(np.argmax(scores[::-1]))] == r["answer"]
        )
    count = len(inputs["articles"]) * 8
    q = {}
    for mode, values in (
        ("forced", forced),
        ("other_tie", opposite),
        ("free_token", hits),
    ):
        h = np.array(values[:count]).reshape(-1, 8)
        q[mode] = dict(
            total=int(h.sum()),
            complete=int(h.all(1).sum()),
            by_article=h.all(1).tolist(),
        )
        if mode != "free_token":
            q[mode]["flips"] = int((h[:, :4] != h[:, 4:]).sum())
    q["ties"] = sum(ties[:count])
    q["n"] = count
    return q, forced[count:]


def report(root):
    history = seal(root)
    if history != (root / "history.lock").read_text().strip():
        raise ValueError("Training lock mismatch")
    data = {}
    contrasts = {}
    mark = None
    for m in ("qwen", "smol"):
        out = root / "audit" / m
        panel = _read(out / "panel.json")
        inputs = panel["inputs"]
        if mark is None:
            mark = digest(inputs)
        if digest(inputs) != mark or panel["history"] != history:
            raise ValueError("Unmatched evaluation")
        frames = np.array([g["frame"] for g in inputs["primary"]])
        paths = list(design(m, False))
        for name, cfg in [(m + "-base", None)] + paths:
            z = _read(out / (name + ".json"))
            source = _read(root / (name if cfg else paths[0][0]) / "run.json")
            spec = source["spec"]
            if (z["inputs"], z["history"], z["weights"], z["axes"]) != (
                mark,
                history,
                spec["candidate" if cfg else "initial"],
                _file(out / (name + ".npy")),
            ):
                raise ValueError("Predictions do not match candidate")
            labels = np.load(out / (name + ".npy"), allow_pickle=False)
            if labels.shape[:2] != (56, 3) or not np.isfinite(labels).all():
                raise ValueError("Axes missing")
            rec = {}
            for tag in ("primary", "literal"):
                pred = z["predictions"][tag]
                v = order_profile(
                    inputs[tag], pred["role_answers"], pred["order_answers"]
                )
                if v != pred["profile"]:
                    raise ValueError("Free response mismatch")
                rec[tag] = v
            qa, protected = qa_summary(inputs, z["qa"])
            copy = [
                a == row["answer"]
                for row, a in zip(inputs["copy"], z["copy"], strict=True)
            ]
            guards = copy + protected
            if not cfg:
                baseline = guards
            edits = inspect_edits(z["details"])
            rec.update(
                guards=sum(guards),
                previous=change(baseline, guards),
                qa=qa,
                actions=edits,
                selected=spec["picked"] if cfg else None,
                rate=cfg.lr if cfg else None,
                train_seconds=source["seconds"] if cfg else 0.0,
                audit_seconds=z["seconds"],
                replay_seconds=z["replay_seconds"],
                peak=z["peak"],
            )
            data[name] = rec
        for mode in ("ce", "point", "output", "fixed", "blind", "base"):

            def seq(method):
                return [
                    data[f"{m}-{i}-{method}" if method != "base" else m + "-base"]
                    for i in SEEDS
                ]

            sel = seq("selective")
            comp = seq(mode)
            d = {}
            for k, den in (
                ("complete", 1),
                ("flips", 4),
                ("role", 8),
                ("order", 8),
                ("joint", 1),
                ("invalid", 8),
            ):

                def arr(group):
                    return np.array([x["primary"]["by_event"][k] for x in group]) / den

                d[k] = paired(arr(sel), arr(comp), frames)

            def articles(group):
                return np.array([x["qa"]["forced"]["by_article"] for x in group])

            d["forced"] = paired(articles(sel), articles(comp))
            d["loss_delta"] = sum(x["previous"]["lost"] for x in sel) - sum(
                x["previous"]["lost"] for x in comp
            )
            good = d["complete"]
            bad = d["flips"]
            d["cleared"] = bool(
                good["cases"][0] >= 5
                and bad["cases"][0] <= -5
                and min(good["seeds"]) > 0
                and max(bad["seeds"]) < 0
                and good["cases"][1] > 0
                and bad["cases"][2] < 0
                and d["order"]["cases"][0] >= 0
                and d["invalid"]["cases"][0] <= 0
                and d["loss_delta"] <= 0
            )
            contrasts[m + "-" + mode] = d
    return dict(inputs=mark, history=history, runs=data, compare=contrasts)


if __name__ == "__main__":
    from origami.evolve.nexus import _atomic

    root = Path(sys.argv[1])
    s = report(root)
    _atomic(root / "results.json", s)
    for m, v in s["compare"].items():
        print(
            m,
            v["cleared"],
            "complete, fewer flips favorable if negative",
            np.round(v["complete"]["cases"], 2),
            np.round(v["flips"]["cases"], 2),
        )
