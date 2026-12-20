"""Experimental local LFM3 reader. One fixed memory, separate questions."""

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from . import semantic_memory as memory
from .semantic_partition import predict, signal, views


@dataclass(frozen=True)
class EvidenceMemory:
    _model: object
    _tokenizer: object
    _state: dict
    membership: tuple
    method: str

    def ask(self, group, options, *, categories=False, digits=False, minority=False):
        """Group 0 is Red and group 1 is Blue. A read does not change subsequent reads."""
        q = dict(
            group=group,
            kind=int(categories),
            code=int(digits),
            options=options,
            minor=minority,
        )
        scores, top, codes, _, _ = memory.answer(
            self._model, self._tokenizer, self._state, [q]
        )
        i = int(scores[0].argmax())
        return dict(
            choice=i,
            code=self._tokenizer.decode([int(codes[0, i])]),
            scores=scores[0].tolist(),
            unrestricted=self._tokenizer.decode([int(top[0])]),
        )

    def describe(self, group):
        """Free phrase completion, capped at ten generated tokens."""
        return memory.describe(self._model, self._tokenizer, self._state, group)[1][0]


class SemanticReader:
    """Only for two groups of five short requests, each with a 3:2 split."""

    methods = ("native", "standard", "orig", "direct", "raw", "prior")

    def __init__(self, model, tokenizer, assets):
        self.model, self.tokenizer = model, tokenizer
        assets = Path(assets)
        self.center = np.load(assets / "center.npy")
        self.fit = json.loads((assets / "fit.json").read_text())

    def compile(self, groups, method="native"):
        if method not in self.methods:
            raise ValueError(f"Unknown method. Choose from {self.methods}")
        p = memory.observe(self.model, self.tokenizer, [groups], method != "native")
        evidence = ()
        if method == "native":
            state = memory.write(p)
        else:
            spec = self.fit["picks"]["orig" if method == "prior" else method]
            X = views(p["h"], None if spec["view"] == "raw" else self.center)
            probs = predict(X, spec, self.fit["models"])
            evidence = tuple(tuple(map(float, row)) for row in probs[0])
            prior = method == "prior"
            state = memory.write(
                p, signal(probs), "prior" if prior else "value", 2 if prior else 1
            )
        return EvidenceMemory(self.model, self.tokenizer, state, evidence, method)
