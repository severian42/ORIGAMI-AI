"""Train the scope head from checked response profiles, optionally run a local skill bank."""

from pathlib import Path
from dataclasses import asdict
import argparse, json, time
from origami import EvidenceSkill, ScopeRouter, ScopeBank
from lesson import TRAIN, DEV
from skills import LABELS, SKILLS, PANELS, READ


def fit(m):
    r = ScopeRouter(m, relations=SKILLS)
    # Simulated verifier. In applications check with trusted counterfactual records.
    truth = TRAIN | DEV
    gate = r.fit(TRAIN, checks=DEV, verify=lambda q, w, y: truth[q][w] is y)
    if not gate["retained"]:
        raise RuntimeError(gate)
    return r, gate


def registry(r, folder, c, authorize):
    bank = ScopeBank(r, authorize=authorize)
    entries = json.loads((folder / "skills.json").read_text())["assets"]
    for row in entries:
        if row["cohort"] != c or "digest" not in row:
            continue
        i = SKILLS.index(row["name"])
        bank.attach(
            row["name"],
            folder / row["file"],
            sha256=row["digest"],
            render=lambda who, i=i: [prompt.format(who) for prompt in READ[i]],
        )
    return bank


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--backend", choices=["mlx", "hf"], default="mlx")
    p.add_argument("--out", type=Path)
    p.add_argument("--skills", type=Path)
    args = p.parse_args()
    start = time.perf_counter()
    with EvidenceSkill(args.model, backend=args.backend, labels=LABELS) as m:
        loaded = time.perf_counter()
        r, gate = fit(m)
        print(gate)
        if args.out:
            args.out.mkdir(exist_ok=False)
            digest = r.save(args.out / "scope.safetensors")
            result = dict(
                gate=gate,
                digest=digest,
                setup=loaded - start,
                fit=time.perf_counter() - loaded,
                tokens=m.tokens,
                positions=m.positions,
            )
            (args.out / "fit.json").write_text(json.dumps(result, indent=2))
        messages = [
            "Where are my parcels normally sent?",
            "Where do I normally have my laptop fixed?",
            "Do I usually have my lesson and repair at the same place?",
            "My keys are at home. Where are they?",
            "Which location do I use?",
        ]
        if args.skills:
            # Demo-only local registry. Never copy this permissive policy to a real service.
            bank = registry(
                r, args.skills, 0, lambda who, k, receipt: who == PANELS[0][0]
            )
            for q in messages:
                output = bank.answer(q, subject=PANELS[0][0])
                print(q, output["proposal"], output["action"], output["answer"])
        else:
            for q, plan in zip(messages, r.plan(messages)):
                print(q, asdict(plan))
