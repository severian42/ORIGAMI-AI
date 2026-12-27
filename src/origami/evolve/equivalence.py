"""Opt-in supervised comparison of asymmetric statements, using a frozen local decoder."""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import json, os
import numpy as np
from .engine import Evolve, EvolveConfig
from .semantic_reader import (
    RelationCase,
    LABELS,
    DEFAULT,
    banks,
    fit_policy,
    evaluate,
    describe,
    measure,
)
from .job import _key


class SemanticEquivalence:
    """Compare two-party statements using paired changes to participant bindings."""

    def __init__(
        self,
        model,
        *,
        backend="auto",
        device="auto",
        max_weight_gb=4,
        anchors=("Alice", "Bob"),
        answers=("Yes", "No"),
    ):
        for p in (anchors, answers):
            if (
                not isinstance(p, (tuple, list))
                or len(p) != 2
                or any(
                    not isinstance(s, str) or not s.isalpha() or len(s) > 40 for s in p
                )
            ):
                raise ValueError("Choose two words")
        self._engine = n = Evolve(
            model,
            backend=backend,
            device=device,
            max_weight_gb=max_weight_gb,
            config=EvolveConfig(depth=2, rank=8, tokens=2, candidates=0),
        )
        try:
            self._names = tuple(anchors)
            ids = [
                n.tok.encode(" " + s, add_special_tokens=False)
                for s in (*anchors, *answers)
            ]
            if (
                any(
                    len(i) != 1
                    or i[0]
                    in (getattr(n.tok, "unk_token_id", None), n.tok.eos_token_id)
                    for i in ids
                )
                or len({i[0] for i in ids}) != 4
            ):
                raise ValueError(
                    "Choose four distinct single-token anchor and answer words"
                )
            self._ids = [t[0] for t in ids]
            self._binding = dict(
                schema="origami.equivalence/1",
                backend=n.backend,
                model=n.profile,
                names=list(anchors),
                answers=list(answers),
            )
            self._current = None
            self._last = None
        except BaseException:
            n.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._engine is not None:
            self._engine.close()
        self._current = self._last = self._engine = None

    @property
    def report(self):
        return deepcopy(self._current["report"]) if self._current else None

    @property
    def positions(self):
        if self._engine is None:
            raise RuntimeError("Closed receiver")
        return self._engine.work["fit_positions"]

    def _rows(self, cases):
        if self._engine is None:
            raise RuntimeError("Closed receiver")
        if (
            not isinstance(cases, (tuple, list))
            or not 1 <= len(cases) <= 256
            or any(not isinstance(c, RelationCase) for c in cases)
        ):
            raise ValueError("Use 1–256 RelationCase objects")
        return [row for c in cases for row in c.render(self._names)]

    def _read(self, rows):
        return measure(self._engine, rows, self._ids, self._names)

    def _prepare(self, teach, calibrate):
        """Teaching and calibration must have disjoint normalized statement orbits."""
        seen = set()

        def validate(items):
            if not isinstance(items, (tuple, list)) or not 3 <= len(items) <= 256:
                raise ValueError("Supply 3–256 checked examples per split")
            if any(
                not isinstance(r, (tuple, list))
                or len(r) != 2
                or not isinstance(r[0], RelationCase)
                or r[1] not in LABELS
                for r in items
            ):
                raise ValueError("Expected (RelationCase, label) pairs")
            cases, labels = zip(*items)
            if set(labels) != set(LABELS):
                raise ValueError("Include all three judgments in both splits")
            rows = self._rows(cases)
            for i in range(0, len(rows), 4):
                key = tuple(
                    sorted(
                        tuple(sorted(" ".join(s.casefold().split()) for s in p))
                        for p in rows[i : i + 4]
                    )
                )
                if key in seen:
                    raise ValueError("Duplicate or overlapping case orbit")
                seen.add(key)
            return rows, np.array([LABELS.index(y) for y in labels])

        a, y = validate(teach)
        b, z = validate(calibrate)
        return a, b, y, z

    def fit(self, teach, *, calibrate):
        """Fit a new reversible reader from externally labeled examples."""
        teach, calibrate = deepcopy((teach, calibrate))
        a, b, y, z = self._prepare(teach, calibrate)
        start = self.positions
        x = self._read(a)
        val = self._read(b)
        choice = fit_policy(banks(x, x), banks(val, x), y, z, DEFAULT)
        report = dict(
            teach=len(y),
            calibrate=len(z),
            positions=self.positions - start,
            **describe(choice),
        )
        self._last = self._current
        self._current = dict(
            view=x, reader=choice, report=report, teach=teach, calibrate=calibrate
        )
        return self

    def rollback(self):
        if self._current is None:
            raise ValueError("No active reader")
        self._current, self._last = self._last, None
        return self

    def predict(self, cases, *, trace=False, min_margin=0.0, isolated=True):
        """Return same, reversed, other or review. Margins are uncalibrated scores."""
        if not self._current:
            raise RuntimeError("Fit or restore a reader first")
        if type(min_margin) not in (float, int) or not 0 <= min_margin <= 10:
            raise ValueError("Choose a margin from 0 to 10")
        rows = self._rows(cases)
        if type(isolated) is not bool:
            raise ValueError("isolated must be boolean")
        query = measure(self._engine, rows, self._ids, self._names, isolated=isolated)
        g, d = evaluate(
            self._current["reader"], banks(query, self._current["view"]), DEFAULT
        )
        results = []
        for i, (s, r) in enumerate(zip(g, d)):
            label = "other" if s < 0 else "same" if r > 0 else "reversed"
            margin = abs(s) if s < 0 else min(abs(s), abs(r))
            if margin <= min_margin:
                label = "review"
            if trace:
                results.append(
                    dict(
                        label=label,
                        scope=float(s),
                        direction=float(r),
                        margin=float(margin),
                        responses=query.responses[i].tolist(),
                        interaction=(
                            np.array([1.0, -1.0, -1.0, 1.0]) @ query.responses[i] / 4
                        ).tolist(),
                    )
                )
            else:
                results.append(label)
        return results

    def compare(
        self, reference, statement, *, first, second, trace=False, min_margin=0.0
    ):
        return self.predict(
            [RelationCase(reference, statement, first, second)],
            trace=trace,
            min_margin=min_margin,
        )[0]

    def save(self, path):
        """Save private labeled replay inputs, never decoder weights."""
        if not self._current:
            raise RuntimeError("Fit first")
        data = dict(binding=self._binding)
        for name in ("teach", "calibrate"):
            data[name] = [[vars(c), l] for c, l in self._current[name]]
        blob = json.dumps(
            dict(data=data, digest=_key(data)), ensure_ascii=False
        ).encode()
        with os.fdopen(
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
        ) as f:
            f.write(blob)
        return Path(path)

    def restore(self, path):
        """Recompute a trusted local history. Its checksum detects accidental changes."""
        with Path(path).open("rb") as f:
            payload = f.read(8388609)
        if len(payload) > 8388608:
            raise ValueError("Oversized replay")
        obj = json.loads(payload)
        data = obj["data"]
        if data["binding"] != self._binding or obj["digest"] != _key(data):
            raise ValueError("Incompatible replay")

        def unpack(k):
            return [(RelationCase(**r), l) for r, l in data[k]]

        return self.fit(unpack("teach"), calibrate=unpack("calibrate"))

    def align_values(self, original, revised, *, min_margin=0.0, trace=False):
        """Match two pairs of supplied values, conditional on a known bijection.

        No fitting required. A positive cosine between directed embedding
        differences favors the original order. This does not verify that
        the values refer to the same attribute or that a bijection exists.
        """
        if self._engine is None:
            raise RuntimeError("Closed receiver")
        if type(min_margin) not in (int, float) or not 0 <= min_margin <= 1:
            raise ValueError("Use a margin from 0 to 1")
        if any(
            not isinstance(p, (list, tuple)) or len(p) != 2 for p in (original, revised)
        ):
            raise ValueError("Supply two ordered value pairs")
        n = self._engine
        tokens = []
        for s in (*original, *revised):
            if not isinstance(s, str) or not s.strip() or len(s) > 256:
                raise ValueError("Use nonempty value strings")
            ids = n.tok.encode(" " + s.strip(), add_special_tokens=False)
            if not 1 <= len(ids) <= 32 or any(
                i in (n.tok.eos_token_id, getattr(n.tok, "unk_token_id", None))
                for i in ids
            ):
                raise ValueError("Use values with 1–32 known tokens")
            tokens.append(ids)
        width = max(map(len, tokens))
        idx = [t + [0] * (width - len(t)) for t in tokens]
        layer = n.net.model.embed_tokens
        if n.backend == "mlx":
            import mlx.core as mx

            values = np.asarray(layer(mx.array(idx)).astype(mx.float32))
        else:
            import torch

            with torch.inference_mode():
                values = layer(torch.tensor(idx, device=n.device)).float().cpu().numpy()
        n.work["embedding_positions"] += 4 * width
        vectors = np.stack(
            [values[j, : len(t)].mean(0) for j, t in enumerate(tokens)]
        ).astype(float)
        if not np.isfinite(vectors).all():
            raise ValueError("Invalid embeddings")
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        x, y = vectors[0] - vectors[1], vectors[2] - vectors[3]
        denom = np.linalg.norm(x) * np.linalg.norm(y)
        d = float(np.clip((x @ y) / denom, -1.0, 1.0)) if denom > 1e-10 else 0.0
        decision = (
            "review" if abs(d) <= min_margin else ("same" if d > 0 else "reversed")
        )
        if not trace:
            return decision
        return dict(
            label=decision,
            margin=d,
            similarities=(vectors[:2] @ vectors[2:].T).tolist(),
            embedding_positions=4 * width,
        )
