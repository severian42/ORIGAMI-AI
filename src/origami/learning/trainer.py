"""Local fit, monitor and export for binary decision sequences."""

from dataclasses import asdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json, tempfile, os, unicodedata
import numpy as np
from .core import (
    Controller,
    Settings,
    Frame,
    receiver,
    capability_map,
    retention,
    metrics,
)
from .capture import Backbone, identity

SCHEMA = "origami.training.v1"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def questions(row):
    if not isinstance(row, dict) or set(row) != {"prompt", "choices", "answer"}:
        raise ValueError("Use prompt, choices and answer")
    a = row["answer"]
    choices = row["choices"]
    if (
        type(a) != int
        or a not in (0, 1)
        or not isinstance(choices, (list, tuple))
        or len(choices) != 2
    ):
        raise ValueError("Use two choices and a zero-based answer")
    if any(
        not isinstance(s, str) or len(s) > 8192 or not normalize(s)
        for s in [row["prompt"], *choices]
    ) or normalize(choices[0]) == normalize(choices[1]):
        raise ValueError("Use a nonempty prompt and distinct choices")
    return [
        row["prompt"] + f"\nA. {x}\nB. {y}\nAnswer:"
        for x, y in (choices, choices[::-1])
    ]


def report(settings, history, work):
    return deepcopy(
        dict(schema=SCHEMA, settings=asdict(settings), stages=history, work=work)
    )


def delta(module, a):
    w = receiver(module.head, module.scale)
    if a.shape != (module.down.in_features,) or not np.isfinite(a).all():
        raise ValueError("Invalid training vector")
    result = np.outer(w / (w @ w), a).astype("float32")
    if not np.isfinite(result).all():
        raise ValueError("Invalid update")
    return result


def consolidate(module, a, destination):
    """Export a standalone decoder. Restore the in-memory matrix even on failure."""
    import torch

    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    weight = module.down.weight
    with tempfile.TemporaryDirectory(dir=path.parent) as directory, torch.no_grad():
        old = weight.detach().clone()
        try:
            weight.add_(torch.as_tensor(delta(module, a), device=weight.device))
            if not torch.isfinite(weight).all():
                raise FloatingPointError("Non-finite merged weight")
            module.model.save_pretrained(directory, safe_serialization=True)
            module.tok.save_pretrained(directory)
        finally:
            weight.copy_(old)
            if not torch.equal(old, weight):
                raise RuntimeError("Weight restoration failed")
        # Publish only a complete directory. The caller owns the parent directory.
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        os.rename(directory, path)
    return path


class AdaptiveTrainer:
    """Single-owner training session. fit_task is sequential and intentionally bounded."""

    def __init__(self, model, *, settings=Settings(), device="auto", max_weight_gb=8):
        if not isinstance(settings, Settings):
            raise TypeError("Expected Settings")
        self._model = Backbone(model, device, max_weight_gb)
        self._controller = Controller(settings)
        self._seen = set()
        self._snapshots = []
        self._audit = None

    @property
    def _active(self):
        if self._model is None:
            raise RuntimeError("Closed training session")
        return self._model

    def __enter__(self):
        self._active
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._model = None
        self._controller = None
        self._seen.clear()
        self._snapshots.clear()
        self._audit = None

    def _prepare(self, rows, limit, seen):
        if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= limit:
            raise ValueError(f"Provide 1 to {limit} labeled rows")
        m = self._active
        items = []
        for row in rows:
            texts = questions(row)
            views = [m.encode(s) for s in texts]
            if any(not 0 < len(ids) <= m.limit for ids in views):
                raise ValueError(
                    "Prompt exceeds context budget. No truncation was applied"
                )
            if any(
                m.encode(s + letter) != ids + [token]
                for s, ids in zip(texts, views)
                for token, letter in zip(m.labels, (" A", " B"))
            ):
                raise ValueError("Incompatible answer tokenizer")
            fingerprints = {identity(z) for z in views}
            fingerprints.add(sha256(normalize(row["prompt"]).encode()).hexdigest())
            if len(fingerprints) != 3 or seen.intersection(fingerprints):
                raise ValueError(
                    "Duplicate input or overlap with fitting or monitoring rows"
                )
            seen.update(fingerprints)
            items.append(views)
        return items, [r["answer"] for r in rows]

    def _capture(self, data):
        m = self._active
        items, y = data
        x, h = m.capture(items)
        return Frame.from_hidden(x, h, y, m.head, m.scale, m.eps, m.profile)

    def protect(self, rows):
        """Require zero lost base-correct decisions on this disjoint monitor."""
        self._active
        c = self._controller
        if c.history or c._anchor is not None:
            raise RuntimeError("Call protect once before fit_task")
        seen = self._seen.copy()
        n = c.protect(self._capture(self._prepare(rows, 256, seen)))
        self._seen = seen
        return n

    def fit_task(self, name, train, monitor):
        """Admit one skill. Only training examples enter replay."""
        self._active
        c = self._controller
        if self._audit is not None:
            raise RuntimeError("Final audit seals training")
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 80
            or name in c.bank
            or len(c.bank) >= min(c.cfg.memory, 16)
        ):
            raise ValueError("Check skill name, duplication and skill budget")
        seen = self._seen.copy()
        fit = self._prepare(train, 512, seen)
        gate = self._prepare(monitor, 256, seen)
        record = c.advance(name, self._capture(fit), self._capture(gate))
        self._snapshots.append(c.a.copy())
        self._seen = seen
        return deepcopy(record)

    def evaluate(self, rows):
        """Score both orderings independently. Never changes the controller."""
        f = self._capture(self._prepare(rows, 512, self._seen.copy()))
        a = self._controller.a
        return capability_map(f, np.zeros(f.width) if a is None else a)

    def audit(self, held_out):
        """Seal training, then inspect every checkpoint on disjoint inputs once."""
        self._active
        if self._audit is not None:
            raise RuntimeError("Session is already sealed")
        names = list(self._controller.monitor)
        if not names or not isinstance(held_out, dict) or set(held_out) != set(names):
            raise ValueError("Provide held-out rows for each trained skill")
        seen = self._seen.copy()
        tests = {k: self._prepare(held_out[k], 1024, seen) for k in names}
        results = {}
        for i, k in enumerate(names, 1):
            frame = self._capture(tests[k])
            scores = [frame.score(a) for a in [np.zeros(frame.width), *self._snapshots]]
            results[k] = audit_skill(scores, frame.y, i)
        self._audit = results
        return deepcopy(results)

    def report(self):
        m = self._active
        data = report(self._controller.cfg, self._controller.history, m.work)
        if self._audit is not None:
            data["audit"] = deepcopy(self._audit)
        return data

    def save_report(self, path):
        obj = self.report()
        if not obj["stages"]:
            raise RuntimeError("Fit a skill before export")
        with Path(path).open("x", encoding="utf8") as f:
            json.dump(obj, f, allow_nan=False)
        return Path(path)

    def _weights(self):
        m = self._active
        if self._controller.a is None:
            raise RuntimeError("Fit a skill before export")
        return m, self._controller.a

    def save_update(self, path):
        """Data-only deployment vector. Contains no replay bank or optimizer state."""
        from safetensors.numpy import save

        m, a = self._weights()
        raw = save(
            {"update": a},
            metadata={
                "format": SCHEMA,
                "profile": m.profile,
                "sha256": sha256(a.tobytes()).hexdigest(),
            },
        )
        with Path(path).open("xb") as f:
            f.write(raw)
        return Path(path)

    def save_pretrained(self, directory):
        return consolidate(*self._weights(), directory)


def export_update(model, update, directory, *, max_weight_gb=8):
    """Apply an exported training vector only to the exact original checkpoint."""
    from safetensors import safe_open

    path = Path(update)
    if path.stat().st_size > 2_000_000:
        raise ValueError("Oversized update")
    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        if meta.get("format") != SCHEMA or f.keys() != ["update"]:
            raise ValueError("Wrong update format")
        a = f.get_tensor("update")
        if (
            a.dtype != np.float64
            or meta.get("sha256") != sha256(a.tobytes()).hexdigest()
        ):
            raise ValueError("Invalid update checksum")
    m = Backbone(model, "cpu", max_weight_gb)
    if m.profile != meta.get("profile"):
        raise ValueError("Wrong base checkpoint")
    return consolidate(m, a, directory)


def audit_skill(scores, y, stage):
    history = [metrics(v, y) for v in scores]
    acc = np.array([r["accuracy"] for r in history])
    post = acc[stage:]
    return dict(
        history=history,
        acquisition=float(post[0] - acc[0]),
        forgetting=float(post.max() - post[-1]),
        worst_drop=float((np.maximum.accumulate(post) - post).max()),
        retention=retention(scores[stage], scores[-1], y),
    )
