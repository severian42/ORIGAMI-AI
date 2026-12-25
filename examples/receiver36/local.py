"""Keep a known support queue working. Local checkpoint only. No downloads or export."""

from origami.evolve import Evolve, EvolveConfig, ReceiverPolicy
import argparse, json


def ticket(i):
    # The verified field determines the desired routing label. Flip it in the paired prompt.
    label = (i // 2 + i) % 2
    tags = ["login", "order", "billing", "return", "address"]
    header = f"Case {2000+i} ({tags[i%len(tags)]})"
    queues = ["AB"[label], "BA"[label]]
    return dict(
        id=str(i),
        y=label,
        x=[
            f"{header}\nAssigned queue: {q}\nCopy the assigned queue letter.\nQueue:"
            for q in queues
        ],
        alt=[
            f"{header}\nRoute to queue {q}.\nThis case belongs to queue" for q in queues
        ],
    )


def example(model):
    train = [ticket(i) for i in range(8)]
    dev = [ticket(i) for i in range(8, 16)]
    before = model.fold.identifier()
    run = model.engineer_receiver(
        train=train,
        development=dev,
        labels=[" A", " B"],
        inverse=[1, 0],
        epochs=(1, 3),
        policy=ReceiverPolicy(max_updates=12),
    )
    run.verify()
    held = [ticket(i) for i in range(16, 24)]
    pending = [{"id": row["id"], run.form: row[run.form]} for row in held]
    out = run.predict(pending)
    hits = sum(p["indices"] == [r["y"], 1 - r["y"]] for r, p in zip(held, out["rows"]))
    if before != model.fold.identifier():
        raise RuntimeError("Adapter changed")
    return dict(
        reason=run.explain(),
        report=run.report,
        work=run.work,
        form=run.form,
        holdout=out,
        complete=hits,
        total=len(held),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend", choices=("hf", "mlx"), required=True)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    cfg = EvolveConfig(depth=2, rank=2, tokens=6, batch=4, candidates=0)
    with Evolve(
        a.model, backend=a.backend, device=a.device, config=cfg, max_weight_gb=8
    ) as model:
        print(json.dumps(example(model), indent=2, allow_nan=False))
