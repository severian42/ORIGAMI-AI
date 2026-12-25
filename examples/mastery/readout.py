"""Observe locked adaptations, interventions and preservation without opening the test key."""

from pathlib import Path
import time
import numpy as np
from corpus import prompts, read, write, digest, fetch
from extract import Evolve, args, config, advance, Bank, mx, guards, DEPTH


def load(e, a, base):
    states = {"base": base}
    logs = {}
    for seed in (3407, 3413):
        modes = ["plain", "guided", "hard"]
        if "reserved" in read(a.data / "manifest.json")["files"]:
            modes.append("adaptive")
        if getattr(a, "controls", False):
            modes = ["shuffled", "active_ce"]
        for m in modes:
            name = f"{m}-{seed}"
            p = getattr(a, "branch", a.out) / name
            log = read(p / "trial.json")
            if (
                digest(p / "weights.npz") != log["weights"]
                or digest(p / "development.npz") != log["development"]
                or log["profile"] != e.profile
            ):
                raise ValueError("Changed trial")
            with np.load(p / "weights.npz", allow_pickle=False) as f:
                e.fold.restore(dict(f))
            if e.fold.identifier() != log["identifier"]:
                raise ValueError("Incorrect branch")
            trained = e.fold.params
            half = len(e.net.model.layers) - DEPTH // 2
            for side in ("full", "upstream", "last"):
                states[name + "/" + side] = {
                    k: (
                        v
                        if side == "full"
                        or (int(k.split(".")[0]) < half) == (side == "upstream")
                        else base[k]
                    )
                    for k, v in trained.items()
                }
            logs[name] = digest(p / "trial.json")
    return states, logs


def measure(a):
    start = time.perf_counter()
    meta = read(a.out / "cache.json")
    for f, d in meta["files"].items():
        if digest(a.out / f) != d:
            raise ValueError("Cache mismatch")
    with Evolve(a.model, backend="mlx", config=config(), max_weight_gb=8) as e:
        states, logs = load(e, a, e.fold.params)
        net = e.net.model
        cut = len(net.layers) - DEPTH
        ids = mx.array(meta["ids"])
        bank = Bank(e)
        z = mx.load(str(a.out / f"prefix-{DEPTH}.npy"))
        with np.load(a.out / "states.npz", allow_pickle=False) as f:
            pos = mx.array(f["pos"])
        raw = {}
        full = {}
        n = len(z)
        features = {}
        checks = []
        shape_tests = []
        for t, (name, params) in enumerate(states.items()):
            e.fold.assign(params)
            projected = []
            greedy = []
            for j in range(0, n, 32):
                h = z[j : j + 32]
                row = mx.arange(len(h))
                for k in range(cut, len(net.layers)):
                    h = advance(net, h, k, k + 1)
                    if name == "base" or name.endswith("full"):
                        akey = name + "@" + str(k + 1)
                        features.setdefault(akey, []).append(
                            np.asarray(h[row, pos[j : j + 32]].astype(mx.float32))
                        )
                result = e._project(net.norm(h[row, pos[j : j + 32]]))
                if not mx.isfinite(result).all().item():
                    raise ArithmeticError("Invalid readout")
                projected.append(np.asarray(result[:, ids]))
                greedy.extend(np.asarray(mx.argmax(result, axis=1)).tolist())
            raw[name] = np.vstack(projected)
            full[name] = greedy
            if name != "base":
                run, side = name.split("/")
                dev = [i * 2 + k for i, _ in fetch(a.data, "dev") for k in (0, 1)]
                with np.load(
                    getattr(a, "branch", a.out) / run / "development.npz",
                    allow_pickle=False,
                ) as f:
                    ref = f[side].reshape(-1, 9)
                delta = float(np.max(np.abs(raw[name][dev] - ref)))
                checks.append(
                    [
                        name,
                        delta,
                        int((raw[name][dev].argmax(1) != ref.argmax(1)).sum()),
                    ]
                )
                if delta > 0.25:
                    raise ValueError(("Projection mismatch", checks[-1]))
            if name in ("base", "guided-3407/full", "plain-3413/full"):
                # Direct, uncached all-layer forward on a fresh batch.
                rows = [
                    (e.tok.encode(p), [0])
                    for s in fetch(a.data, "text")[:16]
                    for p in prompts(s)
                ]
                # Same batch and right padding as the cache. A BF16 kernel can
                # use different accumulation orders when these dimensions change.
                direct_ids = mx.array(
                    [q + [0] * (z.shape[1] - len(q)) for q, _ in rows]
                )
                scores = e._project(net(direct_ids)[mx.arange(32), pos[:32]])
                direct = np.asarray(scores[:, ids])
                np.testing.assert_array_equal(direct, raw[name][:32])
                np.testing.assert_array_equal(
                    np.asarray(mx.argmax(scores, axis=1)), greedy[:32]
                )
                natural = np.asarray(e._forward(rows[:16])[0][:, 0, ids])
                shape_tests.append(
                    [
                        name,
                        float(np.max(np.abs(natural - direct[:16]))),
                        int((natural.argmax(1) != direct[:16].argmax(1)).sum()),
                    ]
                )
            print(name, round(time.perf_counter() - start, 1), flush=True)
        # Each reference token must win after the true prefix. A leading space does not suffice.
        rows = [
            (e.tok.encode(r["prompt"]), e.tok.encode(r["answer"])) for r in guards()
        ]
        old = {k: [] for k in states}
        for j in range(0, len(rows), 8):
            chunk = rows[j : j + 8]
            prefix = bank.prefix(e, chunk)
            for key, val in states.items():
                e.fold.assign(val)
                y, _ = bank.suffix(e, chunk, prefix)
                if not mx.isfinite(y).all().item():
                    raise ArithmeticError("Invalid guard")
                if j == 0 and key in ("base", "guided-3413/full"):
                    bank.verify(e, chunk, y)
                top = np.asarray(mx.argmax(y, axis=2)).tolist()
                old[key].extend([x[: len(r[1])] for x, r in zip(top, chunk)])
        with (getattr(a, "branch", a.out) / "read.npz").open("xb") as f:
            np.savez(
                f,
                **raw,
                **{key: np.vstack(v).astype(np.float16) for key, v in features.items()},
            )
        write(
            getattr(a, "branch", a.out) / "read.json",
            dict(
                files=logs,
                score=digest(getattr(a, "branch", a.out) / "read.npz"),
                cache=digest(a.out / "cache.json"),
                labels=[y for _, y in rows],
                retention=old,
                top=full,
                checks=checks,
                shape_tests=shape_tests,
                guard_checks=bank.checks,
                seconds=time.perf_counter() - start,
            ),
        )


if __name__ == "__main__":
    measure(args().parse_args())
