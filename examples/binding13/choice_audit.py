"""Exploratory after observing format drift. Restrict the very first token on identical prompts."""

from collections import defaultdict
from pathlib import Path
import time, sys, shutil
import numpy as np
from fit_study import locked, paths
from origami import BindingLearner
from origami.evolve.nexus import _read, _atomic, digest


def evaluate(n, qs):
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    options = [n.encode(" " + a) for a in ("A", "B")]
    if any(len(x) != 1 for x in options):
        raise ValueError("Expected two leading-space tokens")
    slots = mx.array([x[0] for x in options])
    groups = defaultdict(list)
    for i, q in enumerate(qs):
        ids = n.encode(q)
        groups[len(ids)].append((i, ids))
    result = [None] * len(qs)
    for chunk in groups.values():
        for start in range(0, len(chunk), 24):
            w = chunk[start : start + 24]
            ids = mx.array([q for _, q in w])
            logits = n.m.embed_tokens.as_linear(
                n.m(ids, cache=make_prompt_cache(n.net))[:, -1]
            ).astype(mx.float32)
            z = logits[:, slots]
            first = mx.argmax(logits, axis=1)
            if not mx.isfinite(logits).all().item():
                raise FloatingPointError("Invalid logit")
            for (index, _), pair, token in zip(
                w, z.tolist(), first.tolist(), strict=True
            ):
                result[index] = dict(
                    scores=pair,
                    pick="AB"[int(pair[1] > pair[0])],
                    top=token,
                    tie=pair[1] == pair[0],
                )
    return result


def run(root, model, path):
    import mlx.core as mx

    start = time.monotonic()
    mx.set_cache_limit(640 * 1024**2)
    seal = locked(root)
    dest = root / "audit" / model
    panel = _read(dest / "panel.json")
    if seal != panel["lock"] or seal != (root / "history.lock").read_text().strip():
        raise ValueError("Unbound histories")
    rows = sum([g["rows"] for g in panel["panel"]["qa"]], [])
    gold = [x["answer"] for x in rows]
    plan = list(paths(root, model))
    obj = None
    try:
        for key, cfg in [(model + "-base", plan[0][1])] + plan:
            if (
                (root / "STOP").exists()
                or time.monotonic() - start > 1200
                or mx.get_active_memory() > 26 * 1024**3
                or shutil.disk_usage(root).free < 5 * 1024**3
            ):
                raise TimeoutError("Paused")
            a = _read(dest / (key + ".json"))
            if a["seal"] != seal or a["inputs"] != digest(panel["panel"]):
                raise ValueError("Unbound generations")
            if obj is None or obj.config.seed != cfg.seed:
                if obj:
                    obj.close()
                obj = BindingLearner(path, config=cfg)
            obj.config = cfg
            if key != model + "-base":
                obj.load_candidate(root / key)
            if obj.n.fold.identifier() != a["weights"]:
                raise ValueError("Candidate changed")
            before = time.monotonic()
            rec = evaluate(obj.n, [x["prompt"] for x in rows])
            hits = np.array([r["pick"] == g for r, g in zip(rec, gold, strict=True)])
            valid = sum(v in ("A", "B") for v in a["qa"]["answers"])
            out = dict(
                choices=rec,
                record=digest(a),
                positions=sum(len(obj.n.encode(r["prompt"])) for r in rows),
                seconds=time.monotonic() - before,
                peak=mx.get_peak_memory(),
                valid=valid,
                hits=int(hits.sum()),
                cases=int(hits.reshape(-1, 4).all(1).sum()),
                ties=sum(r["tie"] for r in rec),
            )
            file = dest / (key + ".choices.json")
            if file.exists():
                raise FileExistsError(file)
            _atomic(file, out)
            print(
                key,
                valid,
                out["hits"],
                out["cases"],
                out["ties"],
                round(out["seconds"], 1),
                flush=True,
            )
    finally:
        if obj:
            obj.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
