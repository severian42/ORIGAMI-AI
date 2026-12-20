"""Offline reader for the G50 evidence compilation and answer-state experiment."""

from pathlib import Path
import numpy as np
import json
from . import answer_synthesis as s


class MiniEncoder:
    def __init__(self, path=None):
        from transformers import AutoModel, AutoTokenizer

        if path is None:
            path = (
                Path.home()
                / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
            )
        if not Path(path).is_dir():
            raise FileNotFoundError(
                f"Missing local all-MiniLM-L6-v2 snapshot at {path}"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.net = AutoModel.from_pretrained(str(path), local_files_only=True).eval()

    def __call__(self, texts):
        import torch

        with torch.inference_mode():
            batch = self.tokenizer(
                texts, truncation=True, max_length=64, padding=True, return_tensors="pt"
            )
            hidden = self.net(**batch).last_hidden_state
            valid = batch["attention_mask"].unsqueeze(-1)
            result = torch.nn.functional.normalize((hidden * valid).sum(1), dim=-1)
            return result.numpy().copy()


class AnswerState:
    """No references to any question options. Reusable across alternative output encodings."""

    def __init__(self, reader, state, stats, role, weights):
        self._reader = reader
        self._state = state
        self.direction = stats["direction"][0].copy()
        self.representation = stats["hidden"][0].copy() if stats["pads"] else None
        self.anchor = int(stats["index"][0]) if stats["index"][0] >= 0 else None
        self.role = role
        self.weights = weights

    def describe(self):
        return s.phrase(self._reader.model, self._reader.tokenizer, self._state)[1][0]

    def choose(self, options, *, digits=False):
        r = self._reader
        z, top, codes, _, _ = s.decode(
            r.model, r.tokenizer, self._state, [options], digits
        )
        idx = int(z[0].argmax())
        return dict(
            index=idx,
            symbol=r.tokenizer.decode([int(codes[idx])]),
            logits=z[0].tolist(),
            unrestricted=r.tokenizer.decode([int(top[0])]),
        )


class RequestMemory:
    def __init__(self, reader, messages, method):
        self.reader = reader
        self.spec = reader.settings[method]
        self.G = [list(messages)]
        vector = self.spec["op"] == "vector"
        self.p = s.m.observe(reader.model, reader.tokenizer, self.G, vector)
        self.bank = s.map_messages(self.p, reader.tools["fit"]) if vector else None
        self.sim = None
        self.profiles = None
        if method != "native":
            E = reader.embed(self.G[0])[None]
            self.sim = E @ E.swapaxes(1, 2)
            self.profiles = s.partition(self.p, reader.tools, E)

    def ask(self, question):
        r = self.reader
        q = s.m.extend(
            r.model, r.tokenizer, self.p, [question], self.profiles is not None
        )
        if self.profiles is not None:
            route = s.routing(q, r.tools)
            v = s.select(self.profiles, route, "hard")
            role = dict(zip(("most", "least", "latest"), route[0].tolist()))
        else:
            v = np.zeros((1, 8))
            role = None
        state, stats = s.build(
            r.model,
            r.tokenizer,
            self.p,
            q,
            self.G,
            v,
            self.sim,
            self.bank,
            r.tools["fit"],
            self.spec,
        )
        return AnswerState(r, state, stats, role, v[0].tolist())


class SynthesisReader:
    methods = ("native", "copy", "value", "orig", "orig_pure", "positive", "simple")

    def __init__(self, model, tokenizer, folder, encoder_path=None):
        self.model = model
        self.tokenizer = tokenizer
        self.tools = s.assets(folder)
        self.settings = json.loads((Path(folder) / "settings.json").read_text())
        self._path = encoder_path
        self._encoder = None

    def embed(self, texts):
        if self._encoder is None:
            self._encoder = MiniEncoder(self._path)
        return self._encoder(texts)

    def compile(self, messages, method="native"):
        if method not in self.methods:
            raise ValueError(self.methods)
        return RequestMemory(self, messages, method)
