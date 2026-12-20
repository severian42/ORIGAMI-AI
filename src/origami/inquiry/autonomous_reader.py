"""Experimental reader for 8 chronological support messages and 3 types of questions."""

from pathlib import Path
import json
import numpy as np
from . import autonomous_memory as m
from .autonomous_graph import features, via_edges, route, select, contrast

TASKS = ("most frequent", "least frequent present", "most recent")


class Question:
    """A query-conditioned cache. No possible answers were provided to its constructor."""

    def __init__(self, reader, state, probabilities, gains, fallback):
        self.reader = reader
        self._state = state
        self.probabilities = probabilities
        self.gains = gains
        self.fallback = fallback

    def choose(self, options, digits=False):
        scores, top, codes, _, _ = m.decode(
            self.reader.model, self.reader.tokenizer, self._state, [options], digits
        )
        i = int(np.argmax(scores[0]))
        return dict(
            choice=i,
            code=self.reader.tokenizer.decode([int(codes[i])]),
            scores=scores[0].tolist(),
            unrestricted=self.reader.tokenizer.decode([int(top[0])]),
        )


class Memory:
    def __init__(self, reader, messages, method):
        self.reader = reader
        self.method = method
        self._p = m.observe(
            reader.model, reader.tokenizer, [messages], method != "native"
        )
        self.count = None
        self.profiles = None
        if method != "native":
            x = features(self._p["h"], reader.params["center"])
            self.profiles, k, _ = via_edges(
                x, reader.cfg["graph"][method], reader.params
            )
            self.count = {int(i): float(k[0, i]) for i in range(1, 9)}

    def ask(self, question, min_score=0.0):
        """Optional native fallback uses a heuristic threshold. The experiment used zero."""
        if not 0 <= min_score <= 1:
            raise ValueError("Bad threshold")
        rd = self.reader
        q = m.extend(
            rd.model, rd.tokenizer, self._p, [question], self.method != "native"
        )
        if self.method == "native":
            return Question(rd, m.bind(self._p, q), None, None, False)
        r = route(q["h"], rd.router, rd.cfg["role"]["tap"])
        probabilities = dict(zip(TASKS, map(float, r[0])))
        if r.max() < min_score:
            return Question(rd, m.bind(self._p, q), probabilities, None, True)
        mode, gain, rule = rd.grid.get(self.method, rd.grid["orig"])
        u = contrast(select(self.profiles, r, rule))
        return Question(
            rd, m.bind(self._p, q, u, mode, gain), probabilities, u[0].tolist(), False
        )


class AutonomousReader:
    methods = ("native", "standard", "orig", "plain", "uncentered")

    def __init__(self, model, tokenizer, assets):
        self.model, self.tokenizer = model, tokenizer
        assets = Path(assets)
        self.params = dict(np.load(assets / "params.npz"))
        self.router = {
            k[4:]: v for k, v in self.params.items() if k.startswith("tap_route")
        }
        self.cfg = json.loads((assets / "choices.json").read_text())
        self.grid = json.loads((assets / "settings.json").read_text())["grid"]

    def compile(self, messages, method="native"):
        if method not in self.methods:
            raise ValueError(self.methods)
        return Memory(self, messages, method)
