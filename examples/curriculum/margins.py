"""Optional second pass after the main experiment. Record the nine output scores."""

import argparse, time
from pathlib import Path
import numpy as np
from prepare import read, write, digest, load, prompt, V
from assess import decide, restore, BASE
from curriculum_run import Bank, cfg, SEEDS, STEPS, RATES, Evolve, advance, chunks, mx


def retention(e, bank, states):
    """A greedy match requires every answer token. Do not require EOS for completions."""
    from origami.evolve import starter

    rows = []
    cases = starter()["test"]
    for domain in ("reasoning", "coding", "knowledge"):
        for item in cases[domain]:
            rows.append(
                tuple(
                    e.tok.encode(item[k], add_special_tokens=False)
                    for k in ("prompt", "answer")
                )
            )
    out = {k: [None] * len(rows) for k in states}
    for j, (indices, batch) in enumerate(chunks(rows, 8)):
        prefix = bank.prefix(e, batch)
        for key, state in states.items():
            e.fold.assign(state)
            z, _ = bank.suffix(e, batch, prefix)
            if j == 0 and key == BASE:
                bank.verify(e, batch, z)
            if not mx.isfinite(z).all().item():
                raise ArithmeticError("Invalid old-skill scores")
            pred = np.asarray(mx.argmax(z, axis=-1)).tolist()
            for ix, values in zip(indices, pred):
                out[key][ix] = values[: len(rows[ix][1])]
    return dict(expected=[y for _, y in rows], pred=out)


def collect(a):
    t = time.perf_counter()
    d = read(a.out / "test.json")
    lock = read(a.out / "lock.json")
    if (
        lock != decide(a.out)
        or d["lock"] != digest(a.out / "lock.json")
        or a.arch != d["arch"]
        or d["inputs"] != digest(a.data / "manifest.json")
    ):
        raise ValueError("Changed study")
    with Evolve(
        a.model,
        backend="mlx",
        config=cfg("staged", 33, RATES[0], STEPS),
        max_weight_gb=8,
    ) as e:
        bank = Bank(e)
        states = {BASE: e.fold.params}
        for seed in SEEDS:
            branch = restore(e, a, seed, lock["best"].values())
            states.update({f"{m}.{seed}": branch[k] for m, k in lock["best"].items()})
        ids = mx.array([d["digits"][v][0] for v in V])
        rows = []
        panel = []
        for p in (
            "dev",
            "train",
            "single",
            "held",
            "long",
            "public1",
            "public2",
            "public3",
        ):
            for r in load(a.data, p):
                q = e.tok.encode(prompt(r["text"], a.arch), add_special_tokens=False)
                rows.append((q, [0]))
                panel.append(p)
        logits = {k: np.empty((len(rows), 9), np.float32) for k in states}
        top = {k: np.empty(len(rows), np.int32) for k in states}
        for j, (idx, batch) in enumerate(chunks(rows)):
            if j % 10 == 0:
                print(j * 32, len(rows), flush=True)
            h = bank.prefix(e, batch)
            ix = mx.arange(len(batch))
            pos = mx.array([len(row[0]) - 1 for row in batch])
            net = e.net.model
            for k, state in states.items():
                e.fold.assign(state)
                hidden = net.norm(advance(net, h, bank.cut, len(net.layers)))
                out = e._project(hidden[ix[:, None], pos[:, None]])
                if j == 0 and k in (BASE, "intrinsic.89"):
                    bank.verify(e, batch, out)
                x = out[:, 0]
                digits = x[:, ids].astype(mx.float32)
                which = mx.where(
                    mx.isfinite(x).all(1), mx.argmax(x, axis=1).astype(mx.int32), -1
                )
                mx.eval(which, digits)
                top[k][idx] = np.asarray(which)
                logits[k][idx] = np.asarray(digits)
        for k in states:
            if not np.isfinite(logits[k]).all() or np.any(top[k] < 0):
                raise ValueError("Invalid model scores")
        old = retention(e, bank, states)
        path = a.out / "digits.npz"
        with path.open("xb") as f:
            np.savez(f, **logits)
        write(
            a.out / "digits.json",
            dict(
                test=digest(a.out / "test.json"),
                data=digest(path),
                panel=panel,
                old=old,
                top={k: v.tolist() for k, v in top.items()},
                seconds=time.perf_counter() - t,
                checks=bank.checks,
                positions=bank.positions,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arch", required=True, choices=["q3", "s3"])
    collect(p.parse_args())
