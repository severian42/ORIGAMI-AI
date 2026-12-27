"""Small frozen-backbone Engram and Evolve LoRA. MLX. Same suffix and loss."""

import math, random, unicodedata
from zlib import crc32
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from origami.evolve.apple import _adam


def addresses(tokens, tok):
    # Deterministic token compression, two hash heads for each order.
    dictionary = {}

    def code(i):
        if i not in dictionary:
            text = unicodedata.normalize("NFKC", tok.decode([int(i)])).casefold()
            dictionary[i] = crc32(text.encode())
        return dictionary[i]

    a = np.array([[code(i) for i in row] for row in tokens], dtype=np.uint64)
    features = []
    offset = 0
    for j, size in enumerate((4093, 4099, 4111, 4127, 4129, 4133)):
        k = 2 + j // 2
        x = np.zeros_like(a)
        for i in range(k):
            prev = np.pad(a, ((0, 0), (i, 0)))[:, : a.shape[1]]
            x ^= prev * np.uint64(1000003 + 971 * j + 97 * i + i * j * 17)
        features.append((x % size) + offset)
        offset += size
    return mx.array(np.stack(features, -1).astype(np.int32))


def init(d, seed):
    rng = np.random.default_rng(seed)

    def normal(shape, std):
        return mx.array(rng.normal(0, std, shape).astype(np.float32))

    return dict(
        table=normal((24692, 8), 0.025),
        key=normal((48, d), 1 / math.sqrt(48)),
        value=normal((48, d), 1 / math.sqrt(48)),
        conv=mx.zeros((4, d)),
        kn=mx.ones((d,)),
        qn=mx.ones((d,)),
        cn=mx.ones((d,)),
    )


def rms(x):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def engram(h, ids, p):
    e = p["table"][ids].reshape(*h.shape[:2], 48)
    q = rms(h.astype(mx.float32)) * p["qn"]
    k = rms(e @ p["key"]) * p["kn"]
    g = mx.sum(k * q, axis=-1, keepdims=True) / math.sqrt(h.shape[-1])
    g = mx.sigmoid(mx.sign(g) * mx.sqrt(mx.maximum(mx.abs(g), 1e-6)))
    v = g * (e @ p["value"])
    x = rms(v) * p["cn"]
    c = sum(
        mx.pad(x, [(0, 0), (4 * i, 0), (0, 0)])[:, : x.shape[1]] * p["conv"][i]
        for i in range(4)
    )
    return h + (v + nn.silu(c)).astype(h.dtype)


class Native:
    def __init__(self, receiver, method):
        self.n = receiver._net
        self.r = receiver
        self.m = self.n.net.model
        self.method = method
        self.head = mx.array(receiver._head)
        self.work = dict(prefix=0, suffix=0, updates=0)

    def cache(self, requests):
        rows = self.r._tokens(requests)
        width = max(17, max(map(len, rows)))
        ids = np.array([x + [0] * (width - len(x)) for x in rows], np.int32)
        values = []
        for i in range(0, len(ids), 16):
            h = self.m.embed_tokens(mx.array(ids[i : i + 16]))
            mask = create_attention_mask(h)
            for layer in self.m.layers[:-2]:
                h = layer(h, mask)
            mx.eval(h)
            values.append(h)
        self.work["prefix"] += ids.size
        bank = (
            mx.concatenate(values),
            mx.array([len(x) - 1 for x in rows]),
            (
                addresses(ids, self.n.tok)
                if self.method == "engram"
                else mx.zeros((len(rows), 1), mx.int32)
            ),
        )
        mx.eval(*bank)
        return bank

    def forward(self, p, bank):
        h, pos, gram = bank
        self.work["suffix"] += int(h.shape[0] * h.shape[1])
        if self.method == "engram":
            h = engram(h, gram, p)
        elif self.method == "lora":
            self.n.fold.assign(p)
        mask = create_attention_mask(h)
        for layer in self.m.layers[-2:]:
            h = layer(h, mask)
        t = self.m.norm(h[mx.arange(len(pos)), pos]).astype(mx.float32)
        z = t @ self.head.T
        return z[:, 0] - z[:, 1]

    def predict(self, p, bank):
        old = self.n.fold.params
        try:
            z = mx.concatenate(
                [
                    self.forward(p, tuple(v[i : i + 16] for v in bank))
                    for i in range(0, len(bank[0]), 16)
                ]
            )
            mx.eval(z)
            a = np.array(z, copy=True)
            if not np.isfinite(a).all():
                raise ValueError("Divergent prediction")
            return a
        finally:
            self.n.fold.assign(old)

    def train(self, train, dev, seed, lr, checkpoints=(8, 16, 32, 48), warm=None):
        old = self.n.fold.params
        rng = random.Random(seed)
        p = old if self.method == "lora" else init(self.head.shape[1], seed)
        if warm is not None:
            p = warm
        original = p
        state = dict(step=0, moments={})
        try:
            for step in range(1, max(checkpoints) + 1):
                pairs = rng.sample(range(len(train[0]) // 2), 8)
                ix = [j for i in pairs for j in (2 * i, 2 * i + 1)]
                rng.shuffle(ix)
                indices = mx.array(ix)
                batch = tuple(a[indices] for a in train)
                labels = mx.array([1 if j % 2 == 0 else -1 for j in ix])

                def loss(params):
                    return nn.softplus(-labels * self.forward(params, batch)).mean()

                cost, grads = mx.value_and_grad(loss)(p)
                p = _adam(p, grads, state, lr)
                self.work["updates"] += 1
                if step in checkpoints:
                    if not math.isfinite(cost.item()):
                        raise ValueError("Bad loss")
                    diff = {
                        k: float(mx.linalg.norm(p[k] - original[k]).item())
                        for k in p
                        if k in ("table", "key", "value", "conv")
                    }
                    if self.method == "lora":
                        self.n.fold.assign(p)
                        diff["lora"] = self.n.fold.relative()
                    if not all(np.isfinite(x) and x > 0 for x in diff.values()):
                        raise ValueError("No gradient")
                    yield step, p, self.predict(p, dev), diff
        finally:
            self.n.fold.assign(old)
