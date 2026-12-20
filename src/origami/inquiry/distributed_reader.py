"""G51 offline receiver. The optional proposal is not counted as a ninth vote."""

import json
from pathlib import Path
import numpy as np
from . import distributed_synthesis as ds, answer_synthesis as s
from .distributed_support import relevance, score
from .synthesis_reader import MiniEncoder, AnswerState
from .semantic_memory import _check


class DistributedAnswer(AnswerState):
    """Frozen answer cache and diagnostics. Reuse with different codebooks."""

    def __init__(self, reader, state, hidden, anchor, role, weights, delta):
        self._reader = reader
        self._state = state
        self.representation = hidden.copy()
        self.anchor = int(anchor)
        self.role = dict(zip(("most", "least", "latest"), role.tolist()))
        self.token_weights = weights.copy()
        self.weights = weights.mean(1).tolist()
        self.squared_displacement = delta.tolist()


def priority(assets, E, H, A, B, r, name):
    if name == "medoid":
        v = A[np.arange(len(A)), r.argmax(1)]
        support = (E @ E.swapaxes(1, 2)) @ (v / v.sum(1, keepdims=True).clip(1e-9))[
            :, :, None
        ]
        return np.column_stack(
            [v * (0.5 + 0.5 * support[:, :, 0]), np.full(len(A), -1e4)]
        )
    X, valid = relevance(E, H, A, B, r)
    params = {
        k[len(name) + 1 :]: v for k, v in assets.items() if k.startswith(name + "_")
    }
    return score(X[name], valid, params)


class DistributedMemory:
    def __init__(self, reader, messages, method):
        self.reader = reader
        self.spec = reader.settings[method]
        self.messages = [_check(x) for x in messages]
        if len(self.messages) != 8:
            raise ValueError("Eight short messages required")
        ds.tokenize(reader.tokenizer, [self.messages + [None]])
        self.p = s.m.observe(reader.model, reader.tokenizer, [self.messages])
        self.E = reader.embed(self.messages)[None]
        self.A = s.partition(self.p, reader.tools, self.E)
        self.B = s.partition(self.p, reader.tools, graph="standard")

    def ask(self, question, *, proposal=None):
        import mlx.core as mx

        r = self.reader
        prop = _check(proposal) if proposal is not None else None
        ids, lens = ds.tokenize(r.tokenizer, [self.messages + [prop]])
        H = r.embed([prop]) if prop else np.zeros_like(self.E[:, 0])
        q = s.m.extend(r.model, r.tokenizer, self.p, [_check(question)])
        route = s.routing(q, r.tools)
        c = self.spec
        z = priority(r.rank, self.E, H, self.A, self.B, route, c["source"])
        b = ds.prepare(r.model, r.tokenizer, ids, lens, z, c["temp"])
        method = c["method"]
        L = int(lens[0, b["idx"][0]])
        signal = None
        if method != "copy":
            params = {
                k.split("_")[-1]: mx.array(v)
                for k, v in r.learn[c["step"]].items()
                if k.startswith(method + "_")
            }
            signal = ds.mix(b, ds.kernel(r.model, b), params, method)
        state, h, delta = ds.process(r.model, b, signal, gain=c["gain"])
        if signal is None:
            w = np.zeros((9, L))
            w[b["idx"][0]] = 1.0
        else:
            w = np.asarray(signal[1])[0, :, :L]
        return DistributedAnswer(r, state, h[0], b["idx"][0], route[0], w, delta[0])


class DistributedReader:
    methods = ("copy", "orig", "standard")

    def __init__(self, model, tokenizer, folder, encoder_path=None):
        self.model = model
        self.tokenizer = tokenizer
        self._encoder = None
        self.path = encoder_path
        root = Path(folder)
        self.tools = dict(
            params=dict(np.load(root / "params.npz")),
            settings=json.loads((root / "choices.json").read_text()),
        )
        self.settings = json.loads((root / "selected.json").read_text())
        self.rank = dict(np.load(root / "rank.npz"))
        self.learn = {
            i: dict(np.load(root / f"learn{i}.npz"))
            for i in {c["step"] for c in self.settings.values()}
        }

    def embed(self, texts):
        if self._encoder is None:
            self._encoder = MiniEncoder(self.path)
        return self._encoder(texts)

    def compile(self, messages, method="copy"):
        if method not in self.methods:
            raise ValueError(self.methods)
        return DistributedMemory(self, messages, method)
