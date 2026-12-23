"""Optional offline MLX reader for LiquidAI d1-omni-600M, text choice path only.
No checkpoint Python execution. Model and tokenizer supplied by caller. No generation.
"""

from pathlib import Path
import json
import re
import time
import mlx.core as mx
import mlx.nn as nn
from tokenizers import Tokenizer
import numpy as np


class D1Scorer:
    """Score short text choices on a local d1-omni-600M checkpoint. No model code is imported."""

    def __init__(self, path):
        root = Path(path)
        for name, limit in (
            ("config.json", 1000000),
            ("tokenizer.json", 20000000),
            ("model.safetensors", 3000000000),
        ):
            f = root / name
            if not f.is_file() or f.stat().st_size > limit:
                raise ValueError("Missing or oversized D1 checkpoint file: " + name)
        cfg = json.loads((root / "config.json").read_text())
        if (
            cfg["model_type"] != "d1_omni"
            or cfg["text_config"]["hidden_size"] != 1024
            or cfg["head_layers"] != 2
        ):
            raise ValueError("Expected d1-omni-600M")
        text = cfg["text_config"]
        layout = [
            "full_attention" if i in (2, 5, 8, 10, 12, 14) else "conv"
            for i in range(16)
        ]
        if (
            text["layer_types"] != layout
            or text["num_attention_heads"] != 16
            or text["num_key_value_heads"] != 8
            or cfg["bos_token_id"] != 1
            or cfg["pad_token_id"] != 0
        ):
            raise ValueError("Unexpected D1 architecture")
        self.cfg = cfg
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        markers = ["<|reserved_" + str(i) + "|>" for i in range(7, 12)] + ["<|mask|>"]
        ids = [self.tok.token_to_id(m) for m in markers]
        if None in ids or len(set(ids)) != len(markers):
            raise ValueError("Missing or ambiguous D1 tokenizer markers")
        self.w = {
            k: v
            for k, v in mx.load(str(root / "model.safetensors")).items()
            if k.startswith(("encoder.", "head."))
        }
        if sum(x.size for x in self.w.values()) != 380732161:
            raise ValueError("Unexpected D1 parameter count")
        mx.eval(self.w)
        self.work = dict(sequences=0, tokens=0, padded=0, wall=0.0)
        self.kinds = cfg["text_config"]["layer_types"]

    def encode(self, text, inst, opts):
        token = self.tok.token_to_id

        def ids(s):
            return self.tok.encode(
                re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", s), add_special_tokens=False
            ).ids

        if not isinstance(opts, dict) or not (2 <= len(opts) <= 8 and text and inst):
            raise ValueError("Use text, a question and 2–8 short choices")
        if (
            any(
                not isinstance(v, str) or len(v) > 32768
                for v in [text, inst, *opts, *opts.values()]
            )
            or not text.strip()
            or not inst.strip()
            or any(not k.strip() for k in opts)
        ):
            raise ValueError("Use plain text and named string choices")
        q = ids(inst)
        budget = max(96, 24 * len(opts) + 32)
        if len(q) >= budget:
            raise ValueError("Shorten decision question")
        x = [
            self.cfg["bos_token_id"],
            token("<|reserved_7|>"),
            *ids(text),
            token("<|reserved_8|>"),
            *q,
        ]
        marks = []
        for k, v in opts.items():
            seq = ids(" " + k + (": " + v if v else ""))
            if len(seq) > (budget - 3 * len(opts)) // len(opts):
                raise ValueError("Shorten option")
            marks.append(len(x) + 1)
            x.extend(
                [
                    token("<|reserved_9|>"),
                    token("<|mask|>"),
                    *seq,
                    token("<|reserved_10|>"),
                ]
            )
        x.append(token("<|reserved_11|>"))
        if len(x) > 1024:
            raise ValueError("Reader caps sequences at 1024. No truncation.")
        return x, marks

    def _step(self, items):
        b = len(items)
        n = max(len(x) for x, _ in items)
        w = self.w
        x = mx.array([x + [0] * (n - len(x)) for x, _ in items])
        valid = mx.arange(n)[None, :] < mx.array([len(x) for x, _ in items])[:, None]
        mask = mx.where(valid[:, None, None, :], 0.0, -1e9)
        h = w["encoder.embed_tokens.weight"][x]

        def rms(t, k):
            return mx.fast.rms_norm(t, w[k + ".weight"], 1e-5)

        def ln(t, k):
            return mx.fast.layer_norm(t, w[k + ".weight"], w[k + ".bias"], 1e-5)

        def linear(t, k):
            return (t @ w[k + ".weight"].T) + w.get(k + ".bias", 0.0)

        def split(t):
            return t.reshape(b, n, -1, 64).transpose(0, 2, 1, 3)

        def att(q, k, v):
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            return y.transpose(0, 2, 1, 3).reshape(b, n, 1024)

        def rot(t):
            return mx.fast.rope(
                t, 64, traditional=False, base=1000000.0, scale=1.0, offset=0
            )

        for i, kind in enumerate(self.kinds):
            p = f"encoder.layers.{i}."
            y = rms(h, p + "operator_norm")
            if kind == "conv":
                a, c, u = mx.split(
                    linear(y * valid[:, :, None], p + "conv.in_proj"), 3, axis=-1
                )
                a = mx.pad(a * u, [(0, 0), (1, 1), (0, 0)])
                coef = w[p + "conv.conv.weight"][:, 0, :]
                h = h + linear(
                    c * sum(a[:, j : j + n] * coef[:, j] for j in range(3)),
                    p + "conv.out_proj",
                )
            else:
                t = p + "self_attn."
                q, k = [
                    rot(
                        rms(
                            split(linear(y, t + letter + "_proj")),
                            t + letter + "_layernorm",
                        )
                    )
                    for letter in "qk"
                ]
                h = h + linear(
                    att(q, k, split(linear(y, t + "v_proj"))), t + "out_proj"
                )
            y = rms(h, p + "ffn_norm")
            ff = p + "feed_forward."
            h = h + linear(
                nn.silu(linear(y, ff + "w1")) * linear(y, ff + "w3"), ff + "w2"
            )
        h = rms(h, "encoder.embedding_norm") + w["head.type_emb.weight"][0]
        for i in range(2):
            p = f"head.head.layers.{i}."
            y = ln(h, p + "norm1")
            t = p + "self_attn."
            qkv = y @ w[t + "in_proj_weight"].T + w[t + "in_proj_bias"]
            h = h + linear(
                att(*[split(v) for v in mx.split(qkv, 3, axis=-1)]), t + "out_proj"
            )
            h = h + linear(
                nn.relu(linear(ln(h, p + "norm2"), p + "linear1")), p + "linear2"
            )
        positions = mx.array([k for _, k in items])
        h = h[mx.arange(b)[:, None], positions]
        z = linear(
            nn.gelu(linear(ln(h, "head.scorer.0"), "head.scorer.1")), "head.scorer.3"
        )[:, :, 0]
        scale = self.cfg["temperatures"][
            "choice:"
            + ("2" if z.shape[1] == 2 else "3-5" if z.shape[1] <= 5 else "6-10")
        ]
        if type(scale) not in (float, int) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid D1 temperature")
        probs = mx.softmax(z / scale, axis=-1)
        self.work["padded"] += b * n
        return np.asarray(probs)

    def read(self, texts, inst, options):
        if (
            not isinstance(texts, (list, tuple))
            or not 1 <= len(texts) <= 1024
            or not isinstance(options, dict)
        ):
            raise ValueError("Use 1 to 1024 texts and a dictionary of options")
        start = time.perf_counter()
        rows = [self.encode(t, inst, options) for t in texts]
        self.work["sequences"] += len(rows)
        self.work["tokens"] += sum(len(x) for x, _ in rows)
        out = np.vstack([self._step(rows[i : i + 8]) for i in range(0, len(rows), 8)])
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite D1 choice scores")
        self.work["wall"] += time.perf_counter() - start
        return out

    def score_pairs(self, states, instruction, choices):
        """Probability of the first semantic option, keyed by pair ID."""
        if (
            not isinstance(states, dict)
            or not isinstance(choices, dict)
            or len(choices) != 2
            or len(states) > 512
            or any(not isinstance(k, str) or not k.strip() for k in states)
        ):
            raise ValueError(
                "Use a mapping of pair IDs to states and two ordered choices"
            )
        out = self.read(list(states.values()), instruction, choices)
        return {k: float(p[0]) for k, p in zip(states, out, strict=True)}
