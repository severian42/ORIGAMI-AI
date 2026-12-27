"""Independent replay of the optional code fallback, with optional live verification."""

import argparse
from pathlib import Path
from time import monotonic
from check17 import read, hashed, reconstruct


def verify(root, key, model=None):
    if not __debug__:
        raise RuntimeError("Requires Python assertions")
    rows = read(root / "test.json")["rows"]
    bank = read(root / f"{key}-test-bank.json")
    assert bank["inputs"] == hashed([u["prompt"] for u in rows])
    live = []
    start = monotonic()
    for mode in ("", "-warm"):
        tag = key + mode
        policy = root / f"{tag}-codes.json"
        cfg = read(policy)
        result = read(root / f"{tag}-codes-results.json")
        assert (
            cfg["restrict_invalid"]
            and hashed(cfg) == result["policy"]
            and result["inputs"] == hashed(rows)
        )
        assert bank["state"] == result["state"] == cfg["state"]
        n = 0
        check = set()
        seen = set()
        for i, (u, b, r) in enumerate(
            zip(rows, bank["rows"], result["predictions"], strict=True)
        ):
            pair = [x[0] for x in u["prompt"].split("\n")[:2]]
            assert b["native"]["text"] == r["original"] and r["gold"] == u["answer"]
            z = dict(b)
            for branch in ("native", "edited", "rotation"):
                raw = b[branch]
                a, c = raw["scores"]
                x = raw["text"]
                z[branch] = dict(
                    raw, text=x if x in pair else pair[0] if a >= c else pair[1]
                )
            n += reconstruct(u["prompt"], z, cfg, r)
            kind = (
                u["task"],
                r["constrained"],
                (
                    "preserved"
                    if not r["flags"]["adaptive"]
                    else "false" if r["native"] == r["gold"] else "repair"
                ),
            )
            if kind not in seen:
                check.add(i)
                seen.add(kind)
        print(tag, len(rows), "checked", n, "reconstructed", flush=True)
        if model is None:
            continue
        from origami import AdaptiveVerifier
        from origami.evolve.nexus import _atomic

        with AdaptiveVerifier(model, policy=policy, restrict_invalid=True) as v:
            for i in sorted(check):
                if monotonic() - start > 600 or (root / "STOP").exists():
                    raise TimeoutError("Live check budget")
                r = result["predictions"][i]
                data = v.answer(rows[i]["prompt"], apply=True)
                assert (
                    data["native"] == r["original"]
                    and data["base"] == r["native"]
                    and data["format_repaired"] == r["constrained"]
                )
                assert (
                    data["answer"] == r["output"]["adaptive"]
                    and data["probes"] == r["probes"]
                )
                if data["probes"]:
                    assert (
                        abs(data["score"] - r["score"]) < 1e-7
                        and data["channel"] == r["channel"]
                    )
                if r["flags"]["adaptive"]:
                    assert (
                        data["candidate_text"] == r["candidate_text"]
                        and data["continuations"] == 2
                    )
                live.append(dict(condition=tag, index=i, data=data))
            assert v._reader._stamp == v._reader._runner.n.fold.identifier()
    if model is not None:
        path = root / f"{key}-codes-live.json"
        if path.exists():
            raise FileExistsError(path)
        _atomic(path, dict(records=live, elapsed=monotonic() - start))
        print(key, len(live), "live code decisions matched", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("key", choices=("qwen", "smol"))
    p.add_argument("--model")
    args = p.parse_args()
    verify(args.root, args.key, args.model)
