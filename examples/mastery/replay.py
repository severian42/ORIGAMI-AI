"""Secondary numerical sensitivity check for chain runs. No checkpoint selection."""

import time
import numpy as np
from readout import load
from corpus import fetch, read, write, digest
from extract import Evolve, args, config, advance, mx, DEPTH
from native_fit import indexes
from select_receiver import classify
from audit import exact


def repeat(a):
    start = time.perf_counter()
    meta = read(a.out / "cache.json")
    rep = read(a.out / "read.json")
    if (
        digest(a.out / "read.npz") != rep["score"]
        or digest(a.data / "manifest.json") != meta["inputs"]
    ):
        raise ValueError("Changed measurements")
    paths = fetch(a.data, "text")
    reserved = np.array(fetch(a.data, "reserved"))
    labels = exact(np.array([p + [-1] * (5 - len(p)) for p in paths]))[reserved]
    truth = np.stack([labels, 8 - labels], 1)
    dev = indexes(fetch(a.data, "dev"))[0].ravel()
    if len(dev) != 40:
        raise ValueError("Use the chain study")
    table = {}
    with (
        Evolve(a.model, backend="mlx", config=config(), max_weight_gb=8) as e,
        np.load(a.out / "read.npz") as primary,
    ):
        states, logs = load(e, a, e.fold.params)
        if logs != rep["files"]:
            raise ValueError("Changed logs")
        net = e.net.model
        cut = len(net.layers) - DEPTH
        w = (e.net.lm_head if hasattr(e.net, "lm_head") else net.embed_tokens).weight[
            mx.array(meta["ids"])
        ]
        prefix = mx.load(str(a.out / f"prefix-{DEPTH}.npy"))
        with np.load(a.out / "states.npz") as f:
            pos = mx.array(f["pos"])

        def score(ix):
            ix = mx.array(ix)
            h = advance(net, prefix[ix], cut, len(net.layers))
            h = net.norm(h[mx.arange(len(ix)), pos[ix]])
            return np.asarray((h @ w.T).astype(mx.float32))

        for name, params in states.items():
            if name == "base":
                continue
            e.fold.assign(params)
            run, side = name.split("/")
            with np.load(a.out / run / "development.npz") as f:
                expected = f[side].reshape(-1, 9)
            dev_scores = np.vstack([score(ix) for ix in np.split(dev, 2)])
            np.testing.assert_array_equal(dev_scores, expected)
            if side != "full":
                continue
            new = np.vstack(
                [
                    score(ix)
                    for ix in np.split(np.arange(len(prefix)), len(prefix) // 20)
                ]
            )
            if not np.isfinite(new).all():
                raise ValueError("Unstable scores")

            def judge(z):
                return classify(z).reshape(-1, 2)[reserved]

            original = judge(primary[name])
            other = judge(new)
            table[name] = dict(
                primary=int((original == truth).all(1).sum()),
                repeat=int((other == truth).all(1).sum()),
                changed=int((original != other).sum()),
            )
    write(
        a.out / "stability.json",
        dict(seconds=time.perf_counter() - start, checked=len(states) - 1, table=table),
    )
    print(table)


if __name__ == "__main__":
    repeat(args().parse_args())
