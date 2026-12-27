"""Train a temporal readout and inspect its proposals. No application action is executed."""

from pathlib import Path
import argparse, json, time
from lesson import TRAIN, DEV, LABELS, SCOPE, TERMS
from origami import TemporalReceiver, EvidenceSkill


def teach(skill):
    receiver = TemporalReceiver(skill, scope=SCOPE, terms=TERMS)
    # In an application use approved historical examples or an independent policy.
    outcomes = TRAIN | DEV

    def check(text, age, prior, answer):
        return outcomes[text][age][LABELS.index(prior)] == answer

    gate = receiver.fit(TRAIN, checks=DEV, verify=check)
    if not gate["retained"]:
        raise RuntimeError(gate)
    return receiver, gate


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("--backend", choices=["mlx", "hf"], default="mlx")
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    start = time.perf_counter()
    with EvidenceSkill(args.model, labels=LABELS, backend=args.backend) as skill:
        loaded = time.perf_counter()
        r, gate = teach(skill)
        print(gate)
        if args.out:
            args.out.mkdir(exist_ok=False)
            digest = r.save(args.out / "receiver.safetensors")
            summary = dict(
                gate=gate,
                digest=digest,
                tokens=skill.tokens,
                positions=skill.positions,
                setup=loaded - start,
                fit=time.perf_counter() - loaded,
            )
            (args.out / "gate.json").write_text(json.dumps(summary, indent=2))
        for j, message in enumerate(
            [
                "This delivery only, use the store.",
                "Use the store twice then revert.",
                "Use the store on every order from now on.",
                "The notes conflict. Please confirm.",
            ]
        ):
            p = r.propose(
                message,
                subject="Demo",
                scope=SCOPE,
                order=4,
                event=f"example-{j}",
                authorize=lambda scope, name, parent: (scope, name, parent)
                == (SCOPE, "Demo", None),
            )
            print(message, p.kind, p.target, [p.at(i) for i in range(4, 7)])
