"""Offline G53 reader. The decision object precedes any option strings."""

from pathlib import Path
import json
import numpy as np
from . import counterfactual_geometry as geometry
from .frozen_write import FrozenWrite, ds
from .synthesis_reader import MiniEncoder
from .adaptive_policy import predict

NAMES = ("preserve", "replace", "edit_representative", "edit_proposal")


class Decision:
    def __init__(self, engine, ids, length, idx, field, gain, action, score, role):
        self._engine = engine
        self._inputs = (ids, length, idx, field, gain)
        self.source = int(idx[0])
        self.gain = float(gain)
        self.action = NAMES[action]
        self.role = role
        self.predicted_effects = (
            None
            if score is None
            else dict(
                representative=float(score[2] - score[1]),
                proposal=float(score[3] - score[0]),
            )
        )

    def choose(self, options, *, digits=False):
        """Read one requested encoding from a two-code evaluation. Both are charged."""
        opts = list(options)
        if len(opts) != 3:
            raise ValueError("Expected three options")
        if len(set(opts)) < 3:
            raise ValueError("Expected distinct requests")
        for s in opts:
            if len(self._engine.t.encode(s, add_special_tokens=False).ids) > 48:
                raise ValueError("Use short English requests")
        scores, _, _ = self._engine.answer(*self._inputs, [[opts, opts]])
        z = scores[0, int(digits)]
        return dict(index=int(z.argmax()), logits=z.tolist())


class TransformationReader:
    methods = NAMES + (
        "signed",
        "conventional",
        "positive",
        "geometry",
        "evidence",
        "unsigned",
        "two",
    )

    def __init__(self, model, tokenizer, kind, folder, encoder_path=None):
        if kind not in ("smol", "lfm"):
            raise ValueError(kind)
        root = Path(folder)

        def read(k):
            return json.loads((root / f"{k}.json").read_text())

        self.engine = FrozenWrite(
            model, tokenizer, kind, dict(np.load(root / "learn32.npz"))
        )
        self.choices = read("choices")
        self.params = dict(np.load(root / "params.npz"))
        self.settings = read(kind + "_best")
        self.gain = read(kind + "_choice")["gain"]
        self.embed = MiniEncoder(encoder_path)
        self.gates = {
            k: dict(np.load(root / f"{kind}_gate_{k}.npz"))
            for k in self.methods
            if k not in NAMES
        }

    def plan(self, messages, proposal, *, role, method="replace"):
        if role not in ("most", "least"):
            raise ValueError("Need most or least")
        if method not in self.methods:
            raise ValueError(self.methods)
        text = list(messages) + [proposal]
        if len(text) != 9 or not isinstance(proposal, str):
            raise ValueError("Need eight messages and one proposed request")
        ids, L = ds.tokenize(self.engine.t, [text])
        E = self.embed(text)[None]
        r = int(role == "least")
        z = {
            k: v[:1]
            for k, v in geometry.evidence(
                E, [[r, r]], self.params, self.choices
            ).items()
        }
        eng = self.engine
        fields = {}
        features = []

        def make(idx):
            j = int(idx[0])
            if j not in fields:
                fields[j] = eng.field(ids, L, z["raw"], idx)
            return fields[j]

        p = None
        if method in NAMES:
            action = NAMES.index(method)
        else:
            cfg = self.settings[method]
            view = cfg["view"]
            if view == "evidence":
                x = geometry.columns(z, None, view)
            else:
                for pin in (False, True):
                    idx = np.array([8]) if pin else z["idx"]
                    pilot = eng.pilot(ids, L, idx, make(idx), 1.5 if pin else self.gain)
                    pilot["pinned"] = pin
                    f = geometry.columns(z, pilot, view)
                    features.append(f[:, 25:] if pin else f)
                x = np.column_stack(features)
            p = predict(self.gates[method], x)[0, :4]
            q = p.copy()
            q[2:] -= cfg["penalty"]
            action = int(q[: 2 if method == "two" else 4].argmax())
        idx = np.array([8]) if action in (0, 3) else z["idx"]
        gain = [0.0, 0.0, self.gain, 1.5][action]
        return Decision(eng, ids, L, idx, make(idx), gain, action, p, role)
