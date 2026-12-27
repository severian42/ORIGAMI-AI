"""Unrestricted conventional classifiers. Fit per prefix, no guard. No terminal scores used for selection."""

from pathlib import Path
import importlib.util, sys
import numpy as np
from time import perf_counter as clock
from origami import InvariantConsolidator
from origami.evolve.consolidate68 import numeric_view
from study import course, load, save, cases

spec = importlib.util.spec_from_file_location(
    "text_reference", Path(__file__).resolve().parents[1] / "memory67/references.py"
)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


def linear_fit(x, y, ridge):
    return x.T @ np.linalg.solve(x @ x.T + ridge * np.eye(len(x)), y)


def controls(model, path, panels, out):
    root = Path(out) / model
    locks = [load(root / f"dev-{key}.json") for key in ("native", "typed")]
    with InvariantConsolidator(path, backend="mlx") as m:
        for name, d in cases():
            data, prompts, verify = course(
                Path(panels), name, list(range(8))[:: 1 - 2 * d]
            )
            seen = set()
            test = m._capture(prompts, m._r._tokens(prompts, seen)).x
            typed_test = np.column_stack([test, numeric_view(prompts, (8, 4))])
            train = []
            pairs = []
            results = []
            for row in data:
                t = clock()
                pairs += row["pairs"]
                new = [s for p in row["pairs"] for s in p]
                ids = m._verify(new, verify, seen)
                train.append(m._capture(new, ids).x)
                x = np.vstack(train)
                f = clock() - t
                t = clock()
                w = linear_fit(
                    x, np.tile([1.0, -1.0], len(pairs)), locks[0]["rates"]["replay"]
                )
                solve = clock() - t
                t = clock()
                xt = np.column_stack(
                    [x, numeric_view([s for p in pairs for s in p], (8, 4))]
                )
                wt = linear_fit(
                    xt, np.tile([1.0, -1.0], len(pairs)), locks[1]["rates"]["replay"]
                )
                typed = clock() - t
                t = clock()
                fun = ref.text_model(pairs)
                text_time = clock() - t
                results.append(
                    dict(
                        native=(test @ w).tolist(),
                        typed=(typed_test @ wt).tolist(),
                        text=[fun(t) for t in prompts],
                        feature_seconds=f,
                        native_seconds=solve,
                        typed_seconds=typed,
                        text_seconds=text_time,
                    )
                )
            save(root / f"control-{name}-{d}.json", results)
            print(model, name, d, flush=True)


if __name__ == "__main__":
    panels, out, q, s = sys.argv[1:]
    for model, path in [("qwen", q), ("smol", s)]:
        controls(model, path, panels, out)
