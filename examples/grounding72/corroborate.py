"""Evaluate restatements as optional external evidence, independent of primary thresholds."""

import json, sys
from pathlib import Path
import numpy as np
from origami.evolve.ground72 import _Gate, _confirm, _agreement, _screen
from recount import unpack, readsplit, read, indices, gold, count, TAGS, _choice


def trial(base, backend, model, tag, part):
    extra = base / "extra" / backend / model
    root = base / "sources/panel71"
    novel = part.startswith("new")
    source = {"new": "fresh", "new_learned": "learned"}.get(part, part)
    shift = dict(dev=1, confirm=1, fresh=0, learned=2, old=0)[source]
    views = []
    for j in range(3):
        with np.load(extra / f"{tag}-{shift}-{j}.npz") as f:
            views.append(dict(f))
    i, _, t = indices(tag[0], source)
    key = (i // (4 * (max(t) + 1))) * 16 + np.arange(len(t)) % 16
    if novel:
        use = t == 0
        key = key[use]
        data = read(extra / f"{tag}-{shift}.json")
        native = {k: unpack(v, tag, 96) for k, v in data.items()}
        main = views[2]
        y = np.tile(gold(root, tag, source)[use], (2, 1))
        valid = main["valid"]
    else:
        raw, native, y, _ = readsplit(base / backend / model / tag, root, tag, source)
        main = dict(
            raw, ridge=_choice(raw["pred_ridge"]), inverse=_choice(raw["pred_inverse"])
        )
        valid = np.ones(len(t), dtype=bool)
    assert np.all(key == np.arange(96)) if novel else len(key) == y.shape[1]
    rows = {}
    for name, arm, method, score in (
        ("combined", "repair", "inverse", "support"),
        ("standard", "rival", "ridge", "ridge_support"),
    ):
        for n in (2, 1, 0, -1):
            ix = key if n >= 0 else (key // 16) * 16 + (key + 4) % 16
            probes = [
                {k: x[ix] for k, x in v.items()} for v in views[: (2 if n < 0 else n)]
            ]
            support = _agreement(
                native[arm],
                [v[method] for v in [main, *probes]],
                [main[score], *[np.where(v["valid"], v[score], -1) for v in probes]],
            )
            label = name + {2: "", 1: "_one", 0: "_none", -1: "_wrong"}[n]
            rows[label] = (
                native["base"][:, valid],
                native[arm][:, valid],
                support[:, valid],
                y[:, valid],
            )
    return rows, key[valid] // 16 + int(tag[0]) * 6


def evaluate(base, backend, model):
    gates = {}
    parts = ("dev", "confirm", "fresh", "learned", "old", "new", "new_learned")
    data = {tag: {} for tag in TAGS}
    for tag in TAGS:
        for part in parts[:2]:
            data[tag][part] = trial(base, backend, model, tag, part)
        gates[tag] = {}
        for name, pack in data[tag]["dev"][0].items():
            g = _confirm(_Gate(0.0, True, "development"), *pack, 3)
            gates[tag][name] = _confirm(g, *data[tag]["confirm"][0][name], 3).enabled
    report = dict(approved=gates)
    for part in parts[2:]:
        pool = {}
        for tag in TAGS:
            samples, group = trial(base, backend, model, tag, part)
            for name, (b, p, h, y) in samples.items():
                pool.setdefault(name, []).append(_screen(_Gate(0.0, True, ""), b, p, h))
                pool.setdefault(name + "_gate", []).append(
                    _screen(_Gate(0.0, gates[tag][name], ""), b, p, h)
                )
            for k, val in dict(base=b, y=y, group=group).items():
                pool.setdefault(k, []).append(val)
        vals = {k: np.concatenate(v, axis=-1) for k, v in pool.items()}
        y, group = vals.pop("y"), vals.pop("group")
        report[part] = {k: count(vals["base"], v, y, group) for k, v in vals.items()}
        report[part]["vs_standard"] = count(
            vals["standard_gate"], vals["combined_gate"], y, group
        )
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            {m: evaluate(Path(sys.argv[1]), sys.argv[2], m) for m in ("qwen", "smol")},
            sort_keys=True,
            indent=1,
        )
    )
