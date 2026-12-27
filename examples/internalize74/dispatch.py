"""Read a default in a clean process. No evidence, event log, or answer key imports."""

import argparse, json
from pathlib import Path
from origami import EvidenceSkill


def questions(name):
    return [
        f"What is the normal destination for {name}? Answer home or store:",
        f"Which location did {name} specify for delivery? Answer home or store:",
    ]


def dispatch(m, customer, operation, eligible, receipt):
    # In an application these fields must come from the authenticated request context.
    def authorize(subject, active):
        return active == receipt and subject in eligible and operation == "usual"

    return m.recall(customer, render=questions, authorize=authorize, minimum=5.0)


def main(model, backend, manifest):
    configs = json.loads(manifest.read_text())
    results = []
    with EvidenceSkill(model, backend=backend, labels=(" home", " store")) as m:
        for i, trial in enumerate(configs):
            m.rollback()
            if trial["digest"]:
                m.load(
                    manifest.parent / f"skill{i}.safetensors", sha256=trial["digest"]
                )
            answers = []
            for k in trial["customers"]:
                for op in ["override", "avoid", "unrelated"]:
                    decision = dispatch(m, k, op, trial["customers"], trial["receipt"])
                    assert decision["answer"] is None and not decision["reads"]
                answers.append(
                    dispatch(m, k, "usual", trial["customers"], trial["receipt"])
                )
            results.append(answers)
    print(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("backend", choices=["hf", "mlx"])
    parser.add_argument("manifest", type=Path)
    main(**vars(parser.parse_args()))
