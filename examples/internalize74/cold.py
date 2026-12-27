"""Read in an isolated, fresh process. Only model, numeric weights and blind prompts."""

import hashlib, time, sys, json
from pathlib import Path
import numpy as np
from origami import EvidenceSkill


def test(folder, backend, model):
    root = Path(folder)
    manifest = json.loads((root / "digests.json").read_text())
    required = {"digests.json"}
    for j, item in enumerate(manifest):
        required.update([f"prompts{j}.json", f"controls{j}.npz"])
        if "skill" in item:
            required.add(f"skill{j}.safetensors")
    if {f.name for f in root.iterdir()} != required:
        raise ValueError("Unexpected files in cold room")
    begin = time.perf_counter()
    reports = []
    with EvidenceSkill(model, backend=backend, labels=(" home", " store")) as m:
        for j, item in enumerate(manifest):
            # Read base and verified export BEFORE opening any experimental controls.
            m.rollback()
            p = json.loads((root / f"prompts{j}.json").read_text())
            rows = {}
            timings = {}

            def run(key, call):
                start = time.perf_counter()
                rows[key] = call()
                timings[key] = time.perf_counter() - start

            run("base", lambda: m.predict(p))
            if "skill" in item:
                m.load(root / f"skill{j}.safetensors", sha256=item["skill"])
            run("retained", lambda: m.predict(p))
            m.rollback()
            assert rows["base"] == m.predict(p), "rollback changed the native result"
            path = root / f"controls{j}.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["controls"]
            with np.load(path, allow_pickle=False) as data:
                for arm in data.files:
                    v = data[arm]
                    m._validate(v)
                    run(arm, lambda: m._run(p, v))
            if "skill" in item:
                assert rows["retained"] == rows["candidate"]
            reports.append(
                dict(
                    rows=rows,
                    seconds=timings,
                    prompt_sha=hashlib.sha256(
                        (root / f"prompts{j}.json").read_bytes()
                    ).hexdigest(),
                )
            )
            print("blind panel complete", j, flush=True)
        body = dict(
            panels=reports,
            retries=m.retries,
            tokens=m.tokens,
            positions=m.positions,
            total=time.perf_counter() - begin,
        )
    with (root.parent / "predictions.json").open("x") as f:
        json.dump(body, f)


if __name__ == "__main__":
    test(*sys.argv[1:])
