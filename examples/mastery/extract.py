"""Build a label-free frozen prefix cache, plus layer probes, for two text models."""

from pathlib import Path
import argparse, sys, time
import numpy as np
from corpus import VOCAB, fetch, prompts, digest, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "invariant"))
from panel import advance, Bank
from origami.evolve import Evolve, EvolveConfig, starter
from origami.evolve.apple import _pads
import mlx.core as mx

DEPTH = 4


def config(seed=42, depth=DEPTH):
    return EvolveConfig(
        seed=seed,
        depth=depth,
        rank=8,
        rounds=1,
        tokens=6,
        stop="eos",
        batch=16,
        steps=100,
        candidates=0,
    )


def guards():
    d = starter()
    return [r for pair in (d["anchors"],) for r in pair] + [
        r for name in ("reasoning", "coding", "knowledge") for r in d["test"][name]
    ]


def args():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    return p


def extract(a):
    t = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=False)
    with Evolve(a.model, backend="mlx", config=config(), max_weight_gb=8) as e:
        net = e.net.model
        n = len(net.layers)
        ids = [e.tok.encode(" " + k) for k in VOCAB]
        if any(len(x) != 1 for x in ids):
            raise ValueError("Single answer tokens required")
        ids = [x[0] for x in ids]
        seq = [e.tok.encode(p) for s in fetch(a.data, "text") for p in prompts(s)]
        if len(set(map(tuple, seq))) != len(seq):
            raise ValueError("Duplicate role prompts")
        x, _ = _pads(seq)
        if x.shape[1] < 17:
            x = mx.pad(x, [(0, 0), (0, 17 - x.shape[1])])
        bank = Bank(e)
        pos = mx.array([len(s) - 1 for s in seq])
        h = net.embed_tokens(x)
        blocks = {}
        probes = {}
        for i in range(n + 1):
            if i in (n - DEPTH, n - 2):
                mx.save(str(a.out / f"prefix-{n-i}.npy"), h)
            if i in (n // 4, n // 2, 3 * n // 4, n - DEPTH, n - 2, n - 1, n):
                last = h[mx.arange(len(seq)), pos]
                # Mean over the lexical statement, excluding the constant question.
                lengths = mx.array(
                    [
                        len(e.tok.encode(p.split("\n")[0]))
                        for s in fetch(a.data, "text")
                        for p in prompts(s)
                    ]
                )
                mask = mx.arange(x.shape[1])[None, :] < lengths[:, None]
                avg = (h.astype(mx.float32) * mask[:, :, None]).sum(1) / lengths[
                    :, None
                ]
                probes[f"last{i}"] = np.asarray(last.astype(mx.float32))
                probes[f"mean{i}"] = np.asarray(avg)
            if i < n:
                h = mx.concatenate(
                    [
                        advance(net, h[j : j + 32], i, i + 1)
                        for j in range(0, len(seq), 32)
                    ]
                )
                mx.eval(h)
        z = net.norm(h[mx.arange(len(seq)), pos])
        raw = []
        unrestricted = []
        for j in range(0, len(seq), 16):
            y = e._project(z[j : j + 16])
            raw.append(np.asarray(y[:, mx.array(ids)]))
            unrestricted.extend(np.asarray(mx.argmax(y, 1)).tolist())
        # Check the cache against complete native forwards including padding.
        for j in (0, len(seq) - 16):
            rows = [(s, [0]) for s in seq[j : j + 16]]
            real = e._forward(rows)[0][:, 0, :]
            ref = np.asarray(real[:, mx.array(ids)])
            np.testing.assert_allclose(np.vstack(raw)[j : j + 16], ref, atol=0.06, rtol=0.02)
        np.savez(
            a.out / "states.npz", **probes, logits=np.vstack(raw), pos=np.asarray(pos)
        )
        write(
            a.out / "cache.json",
            dict(
                profile=e.profile,
                ids=ids,
                positions=int(x.size),
                inputs=digest(a.data / "manifest.json"),
                seconds=time.perf_counter() - t,
                base=unrestricted,
                files={p.name: digest(p) for p in sorted(a.out.iterdir())},
            ),
        )
        print(n, x.shape, round(time.perf_counter() - t, 2))


if __name__ == "__main__":
    extract(args().parse_args())
