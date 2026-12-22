"""Paired precommit policies and sealed transfer audit, offline."""

import argparse, json, random, time
from pathlib import Path
from cases import training
from invariant_cases import watched, audit
from origami.learning import GenerativeTrainer, GenerationSettings, Preservation


def study(args):
    train, monitor, replay = training()
    args.output.mkdir()
    with GenerativeTrainer(args.model, device=args.device) as m:
        for seed in args.seeds:
            policies = list(args.policies)
            random.Random(851 + seed).shuffle(policies)
            for policy in policies:
                cfg = GenerationSettings(
                    strategy="relational",
                    tokens=10,
                    stop="line",
                    seed=seed,
                    steps=args.steps,
                    check_every=min(8, args.steps),
                )
                r = m.fit(
                    train,
                    monitor,
                    settings=cfg,
                    replay=replay,
                    protect=watched(),
                    preservation=Preservation(policy),
                )
                if not args.pilot:
                    scores, a, b = m.audit(audit(), predictions=True)
                    r = m.report()
                    r.update(before=a, after=b, accepted=m.acceptance())
                r.update(profile=m.profile)
                with (args.output / f"{seed}-{policy}.json").open("x") as f:
                    json.dump(r, f, allow_nan=False)
                pre = r["preservation"]
                print(
                    seed,
                    policy,
                    round(r["seconds"], 2),
                    r["selected"],
                    pre["coverage"],
                    sum(s["contrast_rows"] for s in pre["steps"]),
                    [
                        (k, v["correct"], v["lost"])
                        for k, v in r.get("audit", {}).items()
                    ],
                    flush=True,
                )
                m.restart()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 73])
    p.add_argument(
        "--policies",
        nargs="+",
        default=["invariant", "distant", "observe", "predictive"],
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--pilot", action="store_true")
    study(p.parse_args())
