"""Compare the private, single-read review range with a full matrix enumeration."""

import sys, itertools
from pathlib import Path
import numpy as np
from diagnostic import variants
from evidence import open_study, load, MODELS, write, get, check, measure, read_bank
from origami.nexus.discovery import anchors


def compare(source, study):
    results = {}
    for name in MODELS:
        model, make, pool, _, read, _, _ = open_study(source, study / "fresh", name)
        data = load(study / "policies" / (name + ".json"))
        session = make().restore(
            study / "policies" / (name + "-private.json"), sha256=data["pin"]
        )
        w = model.weights
        prior = np.r_[model._isolation.offset, model._isolation.direction]
        qr = [pool[item["index"]] for item in session.history[-1]["trace"]]
        x, b, d = measure(qr, read, w)
        H = np.column_stack((np.ones(len(x)), x))
        P = anchors(model._anchors, w)
        outcomes = np.array(list(itertools.product([-0.45, 0.45], repeat=len(qr)))).T
        residual = (-b / d - H @ prior)[:, None] + outcomes
        # A single pseudoinverse is sufficient for all counterfactual verdicts.
        B = np.linalg.pinv(np.vstack([P, H]))[:, len(P) :]
        policies = prior[:, None] + B @ residual
        all_p = [
            c["prompt"] for g in get(study / "fresh", "sealed") for c in g["cases"]
        ]
        controls, meta = read_bank(study / "format" / name / "features.npz")
        check(meta["model"] == model.identity)
        peak = []
        for prompts, reader in [
            (all_p, read),
            ([p for p, _, _ in variants(study / "fresh")], controls),
        ]:
            x, b, d = measure(prompts, reader, w)
            grades = b[:, None] + d[:, None] * np.clip(
                np.column_stack([np.ones(len(x)), x]) @ policies, 0, 1
            )
            session.read = reader
            audits = [session.explain(p)["review_range"] for p in prompts]
            observed = np.array([[a["min_margin"], a["max_margin"]] for a in audits])
            expected = np.column_stack([grades.min(1), grades.max(1)])
            peak.append(float(np.max(np.abs(observed - expected))))
            np.testing.assert_allclose(observed, expected, atol=1e-7, rtol=0)
            np.testing.assert_array_equal(
                [a["answer_can_change"] for a in audits],
                np.sign(expected[:, 0]) != np.sign(expected[:, 1]),
            )
        results[name] = dict(
            error=max(peak),
            cases=len(all_p) + len(variants(study / "fresh")),
            outcomes=outcomes.shape[1],
        )
        print(name, results[name])
    write(study / "ranges.json", results)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
