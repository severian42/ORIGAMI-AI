"""Cold model load, independent live decisions, actual work and latency."""

from pathlib import Path
from time import monotonic
import random, sys
from origami import RelationalVerifier
from origami.evolve.nexus import _read, _atomic, digest


def run(root, prior, key, model, destination):
    rows = _read(root / "challenge.json")["rows"]
    expected = _read(root / (key + "-results.json"))
    results = expected["predictions"]
    controls = _read(prior / "inputs.json")["guards"][:16]
    start = monotonic()
    records = []
    policy = root / (key + "-policy.json")
    with RelationalVerifier(model, policy=policy) as v:
        load = monotonic() - start
        if v._reader._stamp != expected["state"] or digest(rows) != expected["inputs"]:
            raise ValueError("Wrong model or prompts")
        ids = [i for i, r in enumerate(rows) if r["task"] in ("simple", "decoy", "new")]
        rng = random.Random(16277)
        rng.shuffle(ids)
        timed = ids[:24]
        check = set()
        for task in ("external", "simple", "decoy", "position", "ambiguous", "new"):
            ix = [i for i, r in enumerate(rows) if r["task"] == task]
            check.update(ix[:2])
            for tag in (
                "correct",
                "decoder_rejected",
                "clause_conflict",
                "agree",
                "insufficient_support",
            ):
                check.update(
                    [
                        i
                        for i in ix
                        if results[i]["status"]["intrinsic"] == tag
                        and results[i]["valid"]
                    ][:1]
                )
        # Explicit timing controls. Avoid picking cases by outcome for timing.
        for j, i in enumerate(timed + sorted(check - set(timed))):
            p = rows[i]["prompt"]
            ref = results[i]
            for m in (
                ["native", "intrinsic", "pooled"][j % 3 :]
                + ["native", "intrinsic", "pooled"][: j % 3]
                if j < 24
                else ["intrinsic", "dry", "restricted"]
            ):
                if monotonic() - start > 600 or (root / "STOP").exists():
                    raise TimeoutError("Live check budget")
                t = monotonic()
                if m == "native":
                    data = dict(answer=v._reader._runner.generate([p], tokens=6)[0])
                    want = ref["native"]
                else:
                    op = m if m == "pooled" else "intrinsic"
                    scope = "transfer" if rows[i]["task"] == "external" else "records"
                    data = v.answer(
                        p,
                        scope=scope,
                        method=op,
                        apply=m != "dry",
                        restrict_invalid=m == "restricted",
                    )
                    want = (
                        ref["answer"][op]
                        if (ref["valid"] or m == "restricted") and m != "dry"
                        else ref["native"]
                    )
                    if (
                        data["native"] != ref["native"]
                        or data["continuations"] > 2
                        or data["probes"] > 44
                    ):
                        raise ArithmeticError("Live input or work mismatch")
                    if "score" in data and (
                        abs(data["score"] - ref["score"][op]) > 1e-7
                        or data["proposed"] != ref["proposal"][op]
                    ):
                        raise ArithmeticError("Verifier confidence mismatch")
                secs = monotonic() - t
                if data["answer"] != want:
                    raise ArithmeticError(f"Replay mismatch {m} at {i}")
                records.append(
                    dict(i=i, method=m, timed=j < 24, seconds=secs, result=data)
                )
        for r in controls:
            p = r["prompt"]
            before = v._reader._runner.generate([p], tokens=6)[0]
            result = v.answer(p, apply=True)
            if result["answer"] != before or result["probes"]:
                raise ArithmeticError("Unscoped drift")
        if v._reader._runner.n.fold.identifier() != expected["state"]:
            raise ArithmeticError("Receiver identity changed")
    path = destination / (key + "-live.json")
    if path.exists():
        raise FileExistsError(path)
    _atomic(
        path,
        dict(
            checks=records, guards=len(controls), load=load, seconds=monotonic() - start
        ),
    )
    print(
        key,
        len(records),
        "matched",
        len(controls),
        "guards",
        round(monotonic() - start, 1),
        "sec",
        flush=True,
    )


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        sys.argv[4],
        Path(sys.argv[5]),
    )
