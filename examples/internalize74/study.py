"""Acquire, adjudicate and train. No access to final probes in this process."""

import json, time, sys, hashlib
from pathlib import Path
import numpy as np
from origami.evolve.imprint74 import EvidenceSkill, _fit
from course import PANELS, LABELS, ANCHORS, PROTECT, render
from demo import collect, learn


def training(folder, backend, model):
    folder = Path(folder)
    vault = folder / "cold"
    vault.mkdir(parents=True, exist_ok=False)
    courses = collect(model, backend, [(p, 7407 + j) for j, p in enumerate(PANELS)])
    timing = time.perf_counter()
    reports = []
    manifest = []
    with EvidenceSkill(model, labels=LABELS, backend=backend) as m:
        setup = time.perf_counter() - timing
        for j, (q, checks, record) in enumerate(courses):
            start = time.perf_counter()
            tokens, positions = m.tokens, m.positions
            m.rollback()
            gate = learn(m, q, checks)
            item = {}
            if gate["retained"]:
                item["skill"] = m.save(vault / f"skill{j}.safetensors")
            record.update(
                gate=gate,
                seconds_fit=time.perf_counter() - start,
                tokens=m.tokens - tokens,
                positions=m.positions - positions,
                load=setup,
            )
            start = time.perf_counter()
            # Equal verified data and native feature budget for ridge controls. Never export as skills.
            train = q.lessons(render)
            x, h, base = m._run(list(train), capture=True)
            gs = np.vstack([m._run(a, capture=True)[0] for a in (PROTECT, ANCHORS)])
            y = np.array([1 if a == LABELS[0] else -1 for a in train.values()])
            # Preserve whole accounts under permutation. Exact permutation seed is fixed.
            rng = np.random.default_rng(483 + j)
            flip = rng.permutation(y.reshape(-1, len(render("name"))), axis=0).flatten()
            probes = {}
            for arm in ("candidate", "plain", "replay", "permuted"):
                guard = gs if arm in ("permuted", "candidate") else []
                a, b, r = x, h, flip if arm == "permuted" else y
                if arm == "replay":
                    # Add normalized soft constraints with desired update zero.
                    a = np.vstack((x, gs))
                    b = np.vstack((h, np.zeros((len(gs), h.shape[1]))))
                    r = np.r_[y, np.zeros(len(gs))]
                v = _fit(a, b, m._axis, r, guard, 10.0, 0.002)
                if arm == "candidate" and gate["retained"]:
                    np.testing.assert_array_equal(v, m._active)
                probes[arm] = v
            name = vault / f"controls{j}.npz"
            np.savez(name, **probes)
            item["controls"] = hashlib.sha256(name.read_bytes()).hexdigest()
            record.update(
                control_seconds=time.perf_counter() - start,
                control_relative={
                    k: float(np.linalg.norm(v) / m._size) for k, v in probes.items()
                },
                perm_changed=int((y != flip).sum()),
            )
            reports.append(record)
            manifest.append(item)
            print("panel written", j, flush=True)
    (vault / "digests.json").write_text(json.dumps(manifest))
    (folder / "audit.json").write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    training(*sys.argv[1:])
