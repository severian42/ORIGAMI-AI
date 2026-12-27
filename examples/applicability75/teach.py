"""Teach and validate from paired outcomes before opening any test requests."""

import sys, json, time
from pathlib import Path
from lesson import TRAIN, DEV, LABELS, TERMS
from origami import EvidenceSkill, ApplicabilityRouter


def fit(skill):
    oracle = {**TRAIN, **DEV}

    def verify(message, default, answer):
        return oracle[message][LABELS.index(default)] == answer

    r = ApplicabilityRouter(skill, scope="dispatch/v4", terms=TERMS)
    gate = r.fit(TRAIN, checks=DEV, verify=verify, tune=True)
    if not gate["retained"]:
        raise RuntimeError(gate)
    return r, gate


def run(model, backend, folder):
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    with EvidenceSkill(model, backend=backend, labels=LABELS) as skill:
        init = time.perf_counter() - start
        router, gate = fit(skill)
        digest = router.save(path / "router.safetensors")
        report = dict(
            gate=gate,
            digest=digest,
            seconds=time.perf_counter() - start,
            setup=init,
            tokens=skill.tokens,
            positions=skill.positions,
            retries=skill.retries,
        )
    (path / "gate.json").write_text(json.dumps(report))
    print(gate, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
