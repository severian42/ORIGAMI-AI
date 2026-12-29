"""Preflight only. Compare packed layers with dense products and check prefix causality."""

import argparse
from pathlib import Path
import math
import numpy as np
import mlx.core as mx
from origami.nexus.model import observe
from origami.nexus.inkling import f, expert, conv, project


def check(path):
    scores = []

    def compare(name, got, want, limit=0.012):
        x = np.array(f(got))
        y = np.array(f(want))
        err = float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-6))
        print(name, err, flush=True)
        if not err < limit:
            raise ArithmeticError(name)
        scores.append(err)

    with observe(path) as source:
        net = source.net
        mx.random.seed(345)
        for index in (0, 22):
            w = net.layers[index]
            for part, n in [("gate_up_proj", 2304), ("down_proj", 1152)]:
                k = "mlp.experts." + part
                x = mx.random.normal((1, 1, n)).astype(mx.bfloat16)
                for j in [2, 97]:
                    actual = expert(w, k, x, mx.array([j]))
                    args = (
                        dict(mode="nvfp4", global_scale=w[k + ".global_scale"][j])
                        if index == 0
                        else dict(mode="mxfp8")
                    )
                    weights = mx.dequantize(
                        w[k + ".weight"][j], w[k + ".scales"][j], **args
                    )
                    compare(f"{index}.{j}.{part}", actual, f(x) @ f(weights).T)
            k = "self_attn.q_proj"
            x = mx.random.normal((2, 2304)).astype(mx.bfloat16)
            dense = mx.dequantize(
                w[k + ".weight"],
                w[k + ".scales"],
                w[k + ".biases"],
                group_size=64,
                bits=8,
            )
            compare("attention", project(w, k, x), f(x) @ f(dense).T)
        rng = np.random.default_rng(33)
        x = rng.normal(size=(1, 9, 32)).astype("f")
        s = rng.normal(size=(4, 32)).astype("f")
        for dynamic in (False, True):
            d = rng.normal(size=x.shape).astype("f")
            z = conv(
                mx.array(x),
                mx.array(s if dynamic else s.T[:, :, None]),
                mx.array(d) if dynamic else None,
            )
            y = x.copy()
            for j in range(9):
                for tap in range(min(j + 1, 4)):
                    weight = (
                        s[tap] + np.repeat(d[0, j, tap::4], 4)
                        if dynamic
                        else s[3 - tap]
                    )
                    y[:, j] += x[:, j - tap] * weight
            compare("conv", z, mx.array(y / (3 if dynamic else math.sqrt(5))), 0.00001)
        prompts = [
            ("The capital of France is", " Paris"),
            ("The opposite of hot is", " cold"),
            ("The capital of Italy is", " Rome"),
        ]
        for p, expected in prompts:
            ids = net.ids(p)
            seen = []
            h = net.forward([ids], observe=lambda i, t, state: seen.append((i, t)))
            if len(seen) != 48 or any(seen.count((6, t)) != 1 for t in range(3)):
                raise AssertionError("Pass schedule")
            z = net.logits(h[:, -1])[0]
            word = net.tok.decode([int(mx.argmax(z).item())])
            if word != expected:
                raise AssertionError((p, word))
            h2 = net.forward([ids + net.ids(" test")])
            compare("causal", h[0, -1], h2[0, len(ids) - 1], 0.08)
        print("max_error", max(scores), source.stats())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    check(p.parse_args().path)
