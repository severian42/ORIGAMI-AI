"""Apply the same locked experiment to an original checkpoint without the 1.4 adapter."""

from pathlib import Path
import sys, time
from origami import ReceiverCorrector
from origami.evolve.correction_mlx import observe, mx
from origami.evolve.correction import _read, _atomic, digest, CorrectionPolicy
from origami.evolve.nexus import _file
from trial15 import measure, latency
from acquire import guard
from tasks15 import events


def run(root, model, path):
    if model not in ("qwen", "smol"):
        raise ValueError("Choose qwen or smol")
    job = model + "-stock"
    t0 = time.monotonic()
    dest = root / "calibrate" / job
    dest.mkdir(parents=True, exist_ok=False)
    out = root / "audit" / job
    out.mkdir(exist_ok=False)
    mx.set_cache_limit(640 * 2**20)
    guard(root, t0)
    with ReceiverCorrector(path) as c:
        records = []
        for split in ("fit", "dev"):
            t = time.monotonic()
            data = observe(c._runner.n, events(split), c._stamp, t0 + 900)
            data["seconds"] = time.monotonic() - t
            _atomic(dest / (split + ".json"), data)
            print(job, split, round(data["seconds"], 2), flush=True)
            records.append(data)
            guard(root, t0)
        t = time.monotonic()
        pol, trials = CorrectionPolicy.calibrate(*records)
        pol.save(dest / "control.json")
        _atomic(
            dest / "selection.json",
            dict(selection=trials, seconds=time.monotonic() - t),
        )
        if c._runner.n.fold.identifier() != c._stamp:
            raise ArithmeticError("Calibration drift")
    start = time.monotonic()
    with ReceiverCorrector(path, policy=dest / "control.json") as c:
        n = c._runner.n
        inputs = _read(root / "inputs.json")
        stamp = digest(inputs)
        policy = _file(dest / "control.json")
        raw = _read(root / "audit" / (model + "-base") / "base.json")
        if raw["inputs"] != stamp or raw["model"] != n.profile:
            raise ValueError("Mismatched reference")
        prompts = {k: [r["prompt"] for r in v] for k, v in inputs.items()}
        for tag in ("main", "explicit", "external"):
            if c._policy.seen.intersection(map(digest, prompts[tag])):
                raise ValueError("Overlap")
            record = measure(n, c._policy, prompts[tag], root, t0)
            _atomic(
                out / (tag + ".json"),
                dict(state=c._stamp, policy=policy, inputs=stamp, **record),
            )
            if tag == "main":
                if raw["answers"] != [
                    r["bank"]["0"]["text"] for r in record["predictions"]
                ]:
                    raise ArithmeticError("Independent stock reference mismatch")
                live = latency(c, prompts[tag], record["predictions"])
                _atomic(out / "live.json", live)
                if not all(row["identical"] for row in live["rows"]):
                    raise ArithmeticError("Stand-alone mismatch")
            print(job, tag, round(record["seconds"], 2), flush=True)
        before = [c._runner.generate([p], tokens=6)[0] for p in prompts["guards"]]
        after = [c.answer(p, method="guarded")["answer"] for p in prompts["guards"]]
        guard(root, t0)
        if before != after or c._stamp != n.fold.identifier():
            raise ArithmeticError("Protected controls failed")
        _atomic(
            out / "receipt.json",
            dict(
                state=c._stamp,
                policy=policy,
                inputs=stamp,
                model=n.profile,
                guard=before,
                repeat=after,
                seconds=time.monotonic() - start,
                peak=mx.get_peak_memory(),
            ),
        )
        print("stock done", model, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:4])
