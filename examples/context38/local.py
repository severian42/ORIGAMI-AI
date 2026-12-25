"""Run the public API on an order-sensitive synthetic problem, with optional sealed replay."""

import argparse, tempfile, json
from pathlib import Path
import numpy as np
from data38 import build, read, TASKS
from origami.evolve import Evolve, EvolveConfig


def run(model, backend, task, crossed, root, replay=None):
    data = root / "cases" / task

    def rows(split):
        x = read(data / (split + ".json"))
        truth = read(data / (split + ".truth"))
        if [r["id"] for r in x] != [i for i, _ in truth]:
            raise ValueError("IDs changed")
        return [dict(r, y=y) for r, (_, y) in zip(x, truth)]

    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(1024**3)
    cfg = EvolveConfig(tokens=6, candidates=0, depth=2, batch=24)
    with Evolve(
        model,
        backend=backend,
        device="cpu" if backend == "hf" else "auto",
        max_weight_gb=8,
        config=cfg,
    ) as e:
        original = e.fold.identifier()
        fit = dict(
            train=rows("teach"),
            development=rows("dev"),
            verification=rows("verify"),
            protected=rows("protect"),
            labels=[" no", " yes"],
        )
        reader = (
            e.crossed_receiver(**fit, exclusive=True)
            if crossed
            else e.contextual_receiver(**fit)
        )
        reader.verify()
        unseen = read(data / "test.json")
        if crossed:
            out = reader.predict(unseen)
            pred = [r["diagonal"] for r in out["assignments"]]
            y = [r["y"] for r in rows("test")[::2]]
        else:
            singles = [
                dict(id=r["id"] + "-" + str(i), text=text)
                for r in unseen
                for i, text in enumerate(r["x"])
            ]
            out = reader.predict(singles)
            pred = [r["index"] for r in out["rows"]]
            y = [v for r in rows("test") for v in (r["y"], 1 - r["y"])]
            one = reader.predict(singles[:1])
            if one["work"]["prompts"] != 1 or one["rows"][0]["index"] != pred[0]:
                raise ValueError("Single-prompt replay changed")
        if original != e.fold.identifier():
            raise ValueError("Fold changed")
        if replay:
            from lock38 import check

            check(root, root / "locked")
            if read(root / replay / "capture.json")["profile"] != e.profile:
                raise ValueError("Wrong model")
            name = replay + "-" + task
            gates = read(root / "gates.json")["table"][name]
            key = "proposal" if crossed else "context"
            if gates[key] != reader.report["decision"]:
                raise ValueError("Different gate")
            if not reader.accepted:
                key = "raw" if crossed else "incumbent"
            with np.load(root / "locked" / name / "test.npz", allow_pickle=False) as a:
                if not np.array_equal(pred, a[key]):
                    raise ValueError("Different final predictions")
        print(
            json.dumps(
                dict(
                    backend=e.backend,
                    task=task,
                    crossed=crossed,
                    accepted=reader.accepted,
                    explanation=reader.explain(),
                    retained_bytes=reader.report["retained_bytes"],
                    correct=int((np.array(pred) == y).sum()),
                    total=len(y),
                    prompts=out["work"]["prompts"],
                    replayed=bool(replay),
                )
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--backend", choices=("mlx", "hf"), required=True)
    p.add_argument("--task", choices=TASKS, default="records")
    p.add_argument("--crossed", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--replay", choices=("q3", "s3"))
    a = p.parse_args()
    if a.replay and not a.root:
        p.error("Replay requires an existing study --root")
    if a.root:
        run(**vars(a))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            a.root = Path(tmp)
            build(a.root / "cases")
            run(**vars(a))
