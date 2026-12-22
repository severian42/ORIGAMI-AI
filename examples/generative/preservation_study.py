"""Repeat the full-weight proposal study on a local SmolLM2 checkpoint."""

import argparse, json, time, random
from pathlib import Path
from origami.learning import GenerativeTrainer, GenerationSettings, Preservation
from cases import training, tests
from preserve_cases import protection, independent


def run(model, out, device, seeds, policies, export):
    out.mkdir(exist_ok=True)
    train, monitor, replay = training()
    old = protection()
    with GenerativeTrainer(model, device=device) as trainer:
        for seed in seeds:
            order = list(policies)
            random.Random(313 + seed).shuffle(order)
            for policy in order:
                dest = out / f"{seed}-{policy}.json"
                if dest.exists():
                    raise FileExistsError(dest)
                setting = GenerationSettings(
                    strategy="relational",
                    lr=2e-5,
                    steps=32,
                    check_every=8,
                    tokens=10,
                    stop="line",
                    seed=seed,
                )
                options = (
                    {}
                    if policy == "plain"
                    else dict(preservation=Preservation(policy=policy), protect=old)
                )
                r = trainer.fit(
                    train, monitor, replay=replay, settings=setting, **options
                )
                before = time.perf_counter()
                # Re-generate the protected prompts freely from the restored checkpoint.
                from origami.learning.generative import encode_rows, compare

                encoded = {
                    k: encode_rows(trainer.tok, v, set(), setting, 128)
                    for k, v in old.items()
                }
                protected = trainer._measure(encoded)
                state = trainer._snapshot()
                try:
                    trainer._restore(trainer._base)
                    original = trainer._measure(encoded)
                finally:
                    trainer._restore(state)
                del state
                checks = {
                    k: compare(v, protected[k], original[k]) for k, v in encoded.items()
                }
                panel = tests()
                unseen = independent()
                for k, v in unseen.items():
                    panel[k] += v
                stats, base, final = trainer.audit(panel, predictions=True)
                held = {
                    k: compare(
                        encode_rows(trainer.tok, v, set(), setting, 128),
                        final[k][32:],
                        base[k][32:],
                    )
                    for k, v in unseen.items()
                }
                tasks = [
                    compare(
                        encode_rows(
                            trainer.tok,
                            panel["target"][j : j + 128],
                            set(),
                            setting,
                            128,
                        ),
                        final["target"][j : j + 128],
                        base["target"][j : j + 128],
                    )
                    for j in (0, 128)
                ]
                r.update(
                    profile=trainer.profile,
                    checks=checks,
                    old_base=original,
                    old_after=protected,
                    final=final,
                    base=base,
                    held=held,
                    tasks=tasks,
                    audit=stats,
                    evaluation_seconds=time.perf_counter() - before,
                )
                if export and seed == 42 and policy == "predictive":
                    trainer.save_pretrained(out / "standalone")
                with dest.open("x") as f:
                    json.dump(r, f, allow_nan=False)
                print(
                    seed,
                    policy,
                    round(r["seconds"], 2),
                    round(r["evaluation_seconds"], 2),
                    r["selected"],
                    [t["correct"] for t in tasks],
                    sum(t["lost"] for t in checks.values()),
                    sum(t["lost"] for t in held.values()),
                    flush=True,
                )
                trainer.restart()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 73])
    p.add_argument(
        "--policies",
        nargs="+",
        default=["observe", "backtrack", "predictive", "oracle", "plain"],
    )
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    run(a.model, a.out, a.device, a.seeds, a.policies, a.export)
