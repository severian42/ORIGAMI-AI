"""Local frozen receivers with small fitted G54 interventions."""
import json
from pathlib import Path
import numpy as np
from . import native_operator as op
from .counterfactual_geometry import evidence
from .frozen_write import FrozenWrite, ds
from .synthesis_reader import MiniEncoder
from .transformation_reader import Decision


class NativeReader:
    """Compile an edit without any candidate strings. Role is explicit."""

    methods = ("replace", "preserve", "signed", "standard", "transfer", "hard")

    def __init__(self, model, tokenizer, kind, folder, encoder_path=None):
        if kind not in ("smol", "lfm"):
            raise ValueError(kind)
        root = Path(folder)
        self.engine = FrozenWrite(model, tokenizer, kind, {})
        self.choices = json.loads((root / "choices.json").read_text())
        self.params = dict(np.load(root / "params.npz"))
        self.embed = MiniEncoder(encoder_path)
        self.config = json.loads((root / f"{kind}_plans.json").read_text())["reserve"]
        self.heads = {}
        for method in ("signed", "standard", "transfer"):
            c = self.config[method]
            path = root / f"{c['model']}_{c['step']}.npz"
            with np.load(path) as weights:
                self.heads[method] = {
                    k.split("_", 1)[1]: weights[k]
                    for k in weights if k.startswith(c["view"] + "_")
                }

    def plan(self, messages, proposal, *, role, method="replace"):
        import mlx.core as mx
        if role not in ("most", "least") or method not in self.methods:
            raise ValueError("Use most or least and a supported method")
        text = list(messages) + [proposal]
        if len(text) != 9 or not all(isinstance(x, str) and x.strip() for x in text):
            raise ValueError("Need eight requests and one short proposal")
        eng = self.engine
        ids, length = ds.tokenize(eng.t, [text])
        r = int(role == "least")
        profile = evidence(self.embed(text)[None], [[r, r]], self.params, self.choices)
        z = {k: v[:1] for k, v in profile.items()}
        idx = np.array([8])
        if method in ("preserve", "replace"):
            if method == "replace":
                idx = z["idx"]
            field = (mx.zeros((1, 14, 2048)),
                     None, mx.zeros((3,)), None)
            action = int(method == "replace")
            gain = 0.
        else:
            name = "signed" if method == "hard" else method
            c = self.config[name]
            p = {k: mx.array(v) for k, v in self.heads[name].items()}
            field = op.transform(op.prepare(eng, ids, length, z), p, c["view"])
            mx.eval(*field)
            action, gain = 3, c["gain"]
            if method == "hard":
                w = np.asarray(field[1])[0, :, :length[0, 8]]
                idx = np.array([w.sum(1).argmax()])
                gain = 0.
                action = int(idx[0] != 8)
        return Decision(eng, ids, length, idx, field, gain, action, None, role)
