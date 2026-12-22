"""Use the same model, example batches, checks and generation budgets in each arm."""

import argparse, json, time, random
from pathlib import Path
import torch
from cases import training, tests
from origami.learning import GenerationSettings, GenerativeTrainer
from origami.learning.generative import compare, encode_rows

arms = ["unguarded", "sft", "replay", "distill", "relational", "shuffled"]


def run(model, out, device, seeds, modes, export):
    out.mkdir(exist_ok=True)
    train, monitor, replay = training()
    with GenerativeTrainer(model, device=device) as trainer:
        for seed in seeds:
            order = list(modes)
            random.Random(seed).shuffle(order)
            for arm in order:
                path = out / f"{seed}-{arm}.json"
                if path.exists():
                    raise FileExistsError(path)
                torch.manual_seed(seed)
                cfg = GenerationSettings(
                    strategy="sft" if arm == "unguarded" else arm,
                    lr=2e-5,
                    tokens=10,
                    steps=32,
                    check_every=8,
                    stop="line",
                    max_lost=1024 if arm == "unguarded" else 0,
                    seed=seed,
                )
                trainer.fit(train, monitor, replay=replay, settings=cfg)
                # Each test is sealed. Reuse the identical frozen tensors across runs.
                start = time.perf_counter()
                test = tests()
                stats, base, final = trainer.audit(test, predictions=True)
                doc = trainer.report()
                doc.update(
                    audit_seconds=time.perf_counter() - start,
                    profile=trainer.profile,
                    baseline_text=base,
                    final_text=final,
                )
                for name, sl in [
                    ("dispatch", slice(128)),
                    ("inventory", slice(128, None)),
                    ("known_wording", None),
                    ("new_wording", None),
                ]:
                    idx = (
                        list(range(256))[sl]
                        if sl is not None
                        else [
                            i
                            for i in range(256)
                            if (i % 8 >= 4) == (name == "new_wording")
                        ]
                    )
                    enc = encode_rows(
                        trainer.tok, [test["target"][i] for i in idx], set(), cfg, 1024
                    )
                    doc[name] = compare(
                        enc,
                        [final["target"][i] for i in idx],
                        [base["target"][i] for i in idx],
                    )
                if export and arm in ("relational", "distill") and seed == 42:
                    trainer.save_pretrained(out / arm)
                with path.open("x") as f:
                    json.dump(doc, f, allow_nan=False, indent=1)
                print(
                    seed,
                    arm,
                    doc["selected"],
                    round(doc["seconds"], 2),
                    round(doc["audit_seconds"], 2),
                    [(k, v["correct"], v["lost"]) for k, v in stats.items()],
                    flush=True,
                )
                trainer.restart()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 73, 117])
    p.add_argument("--arms", nargs="+", choices=arms, default=arms)
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    run(args.model, args.out, args.device, args.seeds, args.arms, args.export)
