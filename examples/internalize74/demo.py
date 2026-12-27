"""Local shipping course. Admissions require two independently checked order outcomes."""

import argparse, json, sys, time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from origami import LatentComposer, EvidenceSkill
from course import (
    LABELS,
    SCOPE,
    EXTRA,
    PILOT,
    ANCHORS,
    PROTECT,
    checks_for,
    source_data,
    inquiry,
    render,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resolution73.demo import teach, fit, texts, MESSAGE, RIGHT, RECORDS, TEST


def investigate(op, q, k, verify):
    resolver = fit(op, SCOPE + "/" + k)
    evidence = None
    log = []
    questions = []

    def observe(probe):
        nonlocal evidence
        questions.append(probe.question)
        outcomes = [texts("outcome", i)[0] for i in (0, 1)]
        if (
            probe.role != "left"
            or probe.right != RIGHT[0]
            or probe.outcome not in outcomes
        ):
            return None
        evidence = q.investigate(k, budget=6)
        if evidence.answer is not None:
            return (evidence.answer == " store") == (probe.outcome == outcomes[0])

    for j, event in enumerate(TEST[1]):
        event_id = k + str(j)

        def check(request, observed, roster, key):
            # Interpret the native proposal as a claim about the historical method.
            if evidence is None or evidence.answer is None:
                return False
            inferred = LABELS[j if key == " Bob" else 1 - j]
            return inferred == evidence.answer and verify(SCOPE, k, event_id, inferred)

        result = resolver.resolve(
            MESSAGE,
            event,
            RECORDS,
            observe=observe,
            budget=int(j == 0),
            verify=check,
            confirm_fact=lambda probe, bit: verify(SCOPE, k, event_id, evidence.answer),
        )
        log.append(
            {
                key: result[key]
                for key in (
                    "proposal",
                    "original",
                    "answer",
                    "spent",
                    "stored",
                    "verified",
                    "reused",
                )
            }
        )
        if evidence is None or evidence.answer is None:
            break

        # Bind the already adjudicated proposal to this exact episode. No label enumeration.
        def approved(scope, subject, which, answer):
            return bool(
                result["verified"]
                and (scope, subject, which, answer)
                == (SCOPE, k, event_id, evidence.answer)
            )

        q.confirm(evidence, event_id, verify=approved)
        if not result["verified"]:
            break
    return dict(
        subject=k,
        questions=questions,
        discovery=asdict(evidence) if evidence else None,
        events=log,
        eligible=q.ready(k),
    )


def collect(model, backend, panels):
    courses = []
    start = time.perf_counter()
    with TemporaryDirectory() as tmp, LatentComposer(model, backend=backend) as m:
        m.calibrate()
        op = teach(m, Path(tmp))
        setup = time.perf_counter() - start
        for i, (names, seed) in enumerate(panels):
            tic = time.perf_counter()
            assert len(set(names + EXTRA)) == len(names) + len(EXTRA)
            files, verify, policy = source_data(Path(tmp) / str(i), names, seed)
            q = inquiry(files)
            log = [investigate(op, q, k, verify) for k in names + EXTRA]
            courses.append(
                (
                    q,
                    checks_for(names, policy),
                    dict(
                        snapshot=q.snapshot,
                        traces=log,
                        bytes=q.size,
                        records=q.records,
                        seconds=time.perf_counter() - tic,
                        setup=setup,
                    ),
                )
            )
    return courses


def learn(m, q, checks):
    # Separate trusted validation fixture. Do not admit labels from validation into training.
    return m.fit(
        q,
        render,
        checks=checks,
        protected=PROTECT,
        anchors=ANCHORS,
        verify=lambda p, a: checks.get(p) == a,
        margin=10.0,
        ridge=0.002,
    )


def main(model, backend, save):
    q, checks, report = collect(model, backend, [(PILOT, 974)])[0]
    print(json.dumps(report["traces"][0], indent=2))
    print(
        "Verified twice:",
        sum(v["eligible"] for v in report["traces"]),
        "/",
        len(report["traces"]),
    )
    with EvidenceSkill(model, labels=LABELS, backend=backend) as m:
        gate = learn(m, q, checks)
        print(gate)
        if gate["retained"]:
            digest = m.save(save)
            m.rollback()
            print("Load using a separately trusted digest:", digest)
            m.load(save, sha256=digest)
            prompt = "Which destination has Marcus chosen? Answer home or store:"
            print(prompt, m.predict([prompt])[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend", required=True, choices=["mlx", "hf"])
    p.add_argument("--save", type=Path, required=True)
    main(**vars(p.parse_args()))
