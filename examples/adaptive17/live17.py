"""Fresh, uncached service executions. Use from the locally installed artifact."""

import sys, random
from pathlib import Path
from time import monotonic
from origami import AdaptiveVerifier
from origami.evolve.nexus import _read, _atomic, digest


def run(root, key, model):
    import mlx.core as mx

    mx.set_cache_limit(700 * 2**20)
    rows = _read(root / "test.json")["rows"]
    rng = random.Random(17189)
    timed = []
    for task in ("copa", "paws", "squad"):
        timed += rng.sample([i for i, u in enumerate(rows) if u["task"] == task], 8)
    rng.shuffle(timed)
    begin = monotonic()
    out = []
    for suffix in ("", "-warm"):
        label = key + suffix
        policy = root / f"{label}-adaptive.json"
        expected = _read(root / f"{label}-results.json")
        if expected["inputs"] != digest(rows) or expected["policy"] != digest(
            _read(policy)
        ):
            raise ArithmeticError("Wrong inputs")
        preds = expected["predictions"]
        start = monotonic()
        with AdaptiveVerifier(model, policy=policy) as v:
            setup = monotonic() - start
            if v._reader._stamp != expected["state"]:
                raise ValueError("Wrong checkpoint")
            special = set()
            for t in ("copa", "paws", "squad", "position", "ambiguous", "wino"):
                indices = [i for i, u in enumerate(rows) if u["task"] == t]
                special.add(indices[0])
                for outcome in ("repair", "harm", "veto"):
                    for i in indices:
                        r = preds[i]
                        if not r["flags"]["adaptive"]:
                            continue
                        tag = (
                            "veto"
                            if r["native"] == r["output"]["adaptive"]
                            else (
                                "repair"
                                if r["gold"] == r["output"]["adaptive"]
                                else "harm"
                            )
                        )
                        if tag == outcome:
                            special.add(i)
                            break
            for j, i in enumerate(
                (timed if not suffix else [])
                + sorted(special - (set() if suffix else set(timed)))
            ):
                ref = preds[i]
                p = rows[i]["prompt"]
                trial = not suffix and j < len(timed)
                modes = (
                    (["adaptive", "native"] if j % 2 else ["native", "adaptive"])
                    if trial
                    else ["adaptive"]
                )
                if i in special or ref["flags"]["adaptive"]:
                    modes += ["inspect", "restore"]
                for m in modes:
                    if monotonic() - begin > 600 or (root / "STOP").exists():
                        raise TimeoutError("Live budget")
                    t = monotonic()
                    if m in ("native", "restore"):
                        data = dict(answer=v._reader._runner.generate([p], tokens=6)[0])
                    else:
                        data = v.answer(p, apply=m == "adaptive")
                        if (
                            data["native"] != ref["native"]
                            or data["probes"] != ref["probes"]
                            or data["probe_tokens"] != ref["probe_tokens"]
                        ):
                            raise ArithmeticError(
                                f"Receiver or cost mismatch {label} at {i}"
                            )
                        if data["probes"] and (
                            abs(data["score"] - ref["score"]) > 1e-7
                            or data["channel"] != ref["channel"]
                        ):
                            raise ArithmeticError(f"Readout drift {i}")
                        if (
                            (data["proposed"] is not None) != ref["flags"]["adaptive"]
                            or data["applied_relative"] > 0.129
                            or data["continuations"] > 2
                        ):
                            raise ArithmeticError("Intervention drift")
                    seconds = monotonic() - t
                    want = (
                        ref["output"]["adaptive"] if m == "adaptive" else ref["native"]
                    )
                    if data["answer"] != want:
                        raise ArithmeticError(f"Answer mismatch {label} at {i} {m}")
                    out.append(
                        dict(
                            index=i,
                            mode=m,
                            timed=trial and m in ("adaptive", "native"),
                            setup=setup,
                            condition=label,
                            seconds=seconds,
                            data=data,
                        )
                    )
            if v._reader._runner.n.fold.identifier() != v._reader._stamp:
                raise ArithmeticError("Drift")
    path = root / (key + "-live.json")
    if path.exists():
        raise FileExistsError(path)
    _atomic(
        path, dict(records=out, elapsed=monotonic() - begin, peak=mx.get_peak_memory())
    )
    print(key, len(out), "matched", round(monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), *sys.argv[2:])
