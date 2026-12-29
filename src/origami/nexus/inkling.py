"""Experimental short, unpadded Inkling2 Loop text forwards. No remote checkpoint code."""

from pathlib import Path
import json, math
import mlx.core as mx
from tokenizers import Tokenizer


def f(x):
    return x.astype(mx.float32)


def rms(x):
    x = f(x)
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def clip(x, limit):
    return x * mx.minimum(
        1.0, limit / (mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True)) + 1e-6)
    )


def read(states, q):
    v = rms(mx.stack(states, axis=-2))
    q = q.reshape(-1, v.shape[-1])
    scores = (v @ q.T).swapaxes(-1, -2) / math.sqrt(v.shape[-1])
    return mx.softmax(scores, axis=-1) @ v


def conv(x, w, dynamic=None):
    b, t, c = x.shape
    z = mx.pad(f(x), [(0, 0), (3, 0), (0, 0)])
    if dynamic is None:
        taps = f(w[:, :, 0]).T
        return (f(x) + sum(z[:, i : i + t] * taps[i] for i in range(4))) / math.sqrt(
            5.0
        )
    z = z.reshape(b, t + 3, 8, -1)
    taps = f(w).reshape(4, 8, -1)
    d = f(dynamic).reshape(b, t, 8, 4)
    out = sum(
        z[:, 3 - i : 3 - i + t] * (taps[i] + d[:, :, :, i : i + 1]) for i in range(4)
    )
    return (f(x) + out.reshape(x.shape)) / 3.0


def project(w, k, x):
    if k + ".scales" in w:
        return mx.quantized_matmul(
            x,
            w[k + ".weight"],
            w[k + ".scales"],
            w[k + ".biases"],
            bits=8,
            group_size=64,
        )
    return x @ w[k + ".weight"].astype(x.dtype).T


def expert(w, k, x, idx):
    if k + ".global_scale" not in w:
        return f(
            mx.gather_qmm(
                x,
                w[k + ".weight"],
                w[k + ".scales"],
                rhs_indices=idx,
                mode="mxfp8",
                group_size=32,
                bits=8,
            )
        )
    # Packed E2M1 with per-16 E4M3 blocks and a separate maximum for each expert.
    y = mx.gather_qmm(
        x,
        w[k + ".weight"],
        w[k + ".scales"],
        rhs_indices=idx,
        mode="nvfp4",
        group_size=16,
        bits=4,
    )
    return f(y) * (w[k + ".global_scale"][idx][..., None, None] / 2688.0)


def moe(w, x):
    logits = f(x) @ w["mlp.gate.weight"].T
    prob = mx.sigmoid(logits)
    idx = mx.argpartition(-(prob + w["mlp.gate.e_score_correction_bias"]), 7, axis=-1)[
        ..., :8
    ]
    p = mx.take_along_axis(prob, idx, axis=-1)
    p = 8 * p / (p.sum(axis=-1, keepdims=True) + 1e-20)
    up = expert(w, "mlp.experts.gate_up_proj", x[..., None, None, :], idx)
    a, b = up[..., ::2], up[..., 1::2]
    h = (4 * mx.tanh(a / 4) * mx.sigmoid(a)) * (25 * mx.tanh(b / 25))
    out = expert(w, "mlp.experts.down_proj", h.astype(x.dtype), idx)
    return (out[..., 0, :] * p[..., None]).sum(axis=-2)


def attention(w, inputs):
    x, k, v = inputs
    b, t, _ = x.shape

    def linear(name, h):
        return project(w, "self_attn." + name, h)

    def kv(kind, h):
        a = linear(kind + "_proj", h)
        key = kind + "_sconv"
        p = "self_attn." + key
        if p + ".static_weight" in w:
            a = conv(a, w[p + ".static_weight"], linear(key + ".weight_proj", h))
        else:
            a = conv(a, w[p + ".conv1d.weight"])
        a = a.reshape(b, t, 8, 128)
        a = clip(a, math.sqrt(512)) if kind == "k" else rms(a)
        return a.transpose(0, 2, 1, 3).astype(x.dtype)

    key, value = kv("k", k), kv("v", v)

    def scaled(kind, dim, limit):
        a = f(linear(kind + "_proj", x)).reshape(b, t, 24, dim)
        name = "q" if kind == "q" else "rel"
        return (
            clip(a * w["self_attn." + name + "_l2_clip.scale"], limit)
            .transpose(0, 2, 1, 3)
            .astype(x.dtype)
        )

    q = scaled("q", 128, math.sqrt(512))
    rel = scaled("r", 16, 8)
    d = mx.arange(t)
    distances = d[:, None] - d[None, :]
    table = w["self_attn.rel_logits_proj.proj"][:, :t]
    bias = mx.take_along_axis(
        rel @ table, mx.maximum(distances, 0)[None, None], axis=-1
    )
    scores = (q.reshape(b, 8, 3, t, 128) @ key[:, :, None].swapaxes(-1, -2)).reshape(
        b, 24, t, t
    ) / math.sqrt(128)
    sinks = linear("sink_proj", x).transpose(0, 2, 1)[..., None]
    z = mx.concatenate(
        [mx.where(distances >= 0, scores + bias, -mx.inf), sinks], axis=-1
    )
    p = mx.softmax(f(z), axis=-1)[..., :t].astype(x.dtype)
    y = (
        (p.reshape(b, 8, 3, t, t) @ value[:, :, None])
        .reshape(b, 24, t, 128)
        .transpose(0, 2, 1, 3)
        .reshape(b, t, -1)
    )
    gated = f(y) * mx.sigmoid(f(linear("gate_proj", x)))
    return linear("o_proj", gated.astype(x.dtype))


def block(w, x, blocks, i, msg=None):
    def norm(k, a):
        return (rms(a) * w[k + "layernorm.weight"]).astype(x.dtype)

    def mix(k, h, j):
        if msg is None:
            return h
        m = msg[..., j, :]
        base = k + "_message_gate."
        g = project(w, base + "down_proj", mx.concatenate([rms(h), rms(m)], axis=-1))
        return (1 - mx.tanh(project(w, base + "forget_gate_proj", g))) * h + mx.tanh(
            project(w, base + "message_gate_proj", g)
        ) * m

    if i == 0:
        h = f(x)[..., None, :]
    else:
        h = read([*blocks, x], w["attention_input.query"])
    multi = h.shape[-2] == 3
    inputs = [
        norm(
            (k + "_" if multi else "") + "input_",
            mix(k, h[..., j if multi else 0, :], j),
        )
        for j, k in enumerate(("q", "k", "v"))
    ]
    a = conv(
        attention(w, inputs), w["post_attention_convolution.conv1d.weight"]
    ).astype(x.dtype)
    if i % 6 == 0:
        blocks.append(x)
        residual = f(a)
    else:
        residual = f(x) + f(a)
    h = read([*blocks, residual], w["mlp_input.query"])[..., 0, :]
    m = moe(w, norm("post_attention_", mix("mlp", h, 3))).astype(x.dtype)
    return (residual + conv(m, w["post_mlp_convolution.conv1d.weight"])).astype(x.dtype)


class InklingText:
    """Only the 24-layer, three-pass, mixed-precision Mini checkpoint layout."""

    def __init__(self, path, check=lambda: None):
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        c = cfg["text_config"]
        if (
            cfg["model_type"] != "inkling2_loop"
            or [
                c[k]
                for k in (
                    "hidden_size",
                    "num_hidden_layers",
                    "n_routed_experts",
                    "num_experts_per_tok",
                    "n_layers_per_attn_res_block",
                )
            ]
            != [2304, 24, 128, 8, 6]
            or [c["loop_config"][k] for k in ("core_start", "core_end", "num_passes")]
            != [6, 18, 3]
            or c["loop_config"]["is_varloop"]
            or cfg["quantization"]["bits"] != 8
        ):
            raise ValueError("Unsupported Inkling configuration")
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.weights = {}
        src = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        prefix = "model.language_model."
        for name in sorted(set(src.values())):
            if (
                not name.startswith("model-")
                or Path(name).name != name
                or not name.endswith(".safetensors")
                or (path / name).is_symlink()
            ):
                raise ValueError("Unsafe shard")
            check()
            shard = mx.load(str(path / name))
            for k, v in shard.items():
                if src.get(k) != name:
                    raise ValueError("Mismatched shard")
                if k.startswith((prefix, "lm_head.")):
                    self.weights[k.removeprefix(prefix)] = v
            del shard
        if any(
            k.removeprefix(prefix) not in self.weights
            for k in src
            if k.startswith((prefix, "lm_head."))
        ):
            raise ValueError("Missing weights")
        self.layers = [
            {
                k.removeprefix(f"layers.{i}."): v
                for k, v in self.weights.items()
                if k.startswith(f"layers.{i}.")
            }
            for i in range(24)
        ]
        self.check = check

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def forward(self, ids, *, observe=None):
        if (
            not 0 < len(ids) <= 8
            or not 1 <= len(ids[0]) <= 256
            or len(ids) * len(ids[0]) > 512
            or any(
                len(a) != len(ids[0])
                or any(type(i) != int or not 0 <= i < 200058 for i in a)
                for a in ids
            )
        ):
            raise ValueError("Use equal-length short batches, at most 512 positions")
        w = self.weights
        x = mx.dequantize(
            *[
                w["embed_tokens." + k][mx.array(ids)]
                for k in ["weight", "scales", "biases"]
            ],
            group_size=64,
            bits=8,
        )
        x = (rms(x) * w["embed_norm.weight"]).astype(x.dtype)
        states = []
        for start, end, turn in [
            (0, 6, 0),
            (6, 18, 0),
            (6, 18, 1),
            (6, 18, 2),
            (18, 24, 0),
        ]:
            if start == 6 and turn == 0:
                saved = x, list(states)
            if start == 6 and turn:
                previous = [*states[len(saved[1]) + 1 :], x]
                x, states = saved[0], list(saved[1])
            for i in range(start, end):
                msg = (
                    read(previous, w["message_input.query"][i - start])
                    if turn
                    else None
                )
                x = block(self.layers[i], x, states, i, msg)
                if observe:
                    observe(i, turn, x)
                if i % 6 == 5:
                    mx.eval(x)
                    self.check()
        y = read([*states, x], w["final_input.query"])[..., 0, :]
        return (rms(y) * w["norm.weight"]).astype(x.dtype)

    def logits(self, h):
        return 30 * mx.tanh(f(project(self.weights, "lm_head", h)) / 30)
