"""Offline G52 reader. The committed state is reusable across codebooks."""

from pathlib import Path
import json
import numpy as np
from . import adaptive_actions as ac
from . import adaptive_policy as policy
from .semantic_memory import _check
from .synthesis_reader import AnswerState, MiniEncoder


class CorrectionState(AnswerState):
    def __init__(self, reader, cache, stats, role, choice, forecast):
        self._reader = reader
        self._state = cache
        self.representation = stats["hidden"][0].copy()
        self.anchor = int(stats["index"][0])
        self.role = dict(zip(("most", "least"), role[:2].tolist()))
        self.action = ac.ACTIONS[choice]
        self.relative_scores = (
            None
            if forecast is None
            else dict(zip(ac.ACTIONS, (forecast - forecast[0]).tolist()))
        )
        self.squared_displacement = stats["delta"][0].tolist()


class AdaptiveMemory:
    def __init__(self, reader, messages):
        self.reader = reader
        self.messages = [_check(s) for s in messages]
        if len(self.messages) != 8:
            raise ValueError("Eight requests required")
        ac.ds.tokenize(reader.tokenizer, [self.messages + [None]])
        self.p = ac.s.m.observe(reader.model, reader.tokenizer, [self.messages])
        self.E = reader.embed(self.messages)[None]
        self.A = ac.s.partition(self.p, reader.tools, self.E)
        self.B = ac.s.partition(self.p, reader.tools, graph="standard")

    def ask(self, question, *, proposal=None, method="replace"):
        r = self.reader
        if method not in r.methods:
            raise ValueError(r.methods)
        if proposal is None and method != "replace":
            raise ValueError(
                "A proposal is required for adaptive correction. Use replace for missing proposals."
            )
        h = _check(proposal) if proposal is not None else self.messages[0]
        question = _check(question)
        ids, length = ac.ds.tokenize(r.tokenizer, [self.messages + [h]])
        q = ac.s.m.extend(r.model, r.tokenizer, self.p, [question])
        H = r.embed([h, question])
        l, m, route = ac.routes(r.tools, q, H[1:])
        Z = ac.priorities(r.rank, self.E, H[:1], self.A, self.B, route)
        data = dict(
            E=self.E, H=H[:1], A=self.A, B=self.B, length=length, l=l, m=m, r=route, **Z
        )
        forecast = None
        if method in ac.ACTIONS:
            action = np.array([ac.ACTIONS.index(method)])
        else:
            c = r.settings[method]
            X = policy.measurements(data, c["view"])
            scores = policy.predict(r.gates[method], X)
            action = policy.decision(scores, c["penalty"], method == "two")
            forecast = scores[0]
        cache, stats = ac.commit(r.model, r.tokenizer, ids, length, Z, r.learn, action)
        return CorrectionState(r, cache, stats, route[0], int(action[0]), forecast)


class AdaptiveReader:
    methods = ac.ACTIONS + ("signed", "conventional", "two", "unsigned")

    def __init__(self, model, tokenizer, folder, encoder_path=None):
        self.model = model
        self.tokenizer = tokenizer
        self._path = encoder_path
        self._embed = None
        root = Path(folder)
        self.settings = json.loads((root / "best.json").read_text())
        self.tools = dict(
            params=dict(np.load(root / "params.npz")),
            settings=json.loads((root / "choices.json").read_text()),
        )
        self.learn = dict(np.load(root / "learn32.npz"))
        self.rank = dict(np.load(root / "rank.npz"))
        self.gates = {
            k: dict(np.load(root / f"gate_{k}.npz"))
            for k in self.methods
            if k not in ac.ACTIONS
        }

    def embed(self, texts):
        if self._embed is None:
            self._embed = MiniEncoder(self._path)
        return self._embed(texts)

    def compile(self, messages):
        return AdaptiveMemory(self, messages)
