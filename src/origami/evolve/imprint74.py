"""A rank-one write to Evolve's final MLP. No lookup or routing at inference."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
import numpy as np
from .artifacts import write_once
from .engine import Evolve, EvolveConfig
from .engram import _finite
from .job import _key
from .consolidation_backend import matrix


def _fit(features, residual, axis, targets, guards, margin, ridge):
    """Dual ridge in the orthogonal complement of the protected feature rows."""
    x = _finite(np.asarray(features, float))
    h = _finite(np.asarray(residual, float))
    norm = np.linalg.norm(axis)
    direction = axis / norm
    scale = np.maximum(1e-10, np.linalg.norm(x, axis=1))
    y = (
        targets * margin * np.sqrt(np.mean(h**2, axis=1)) / norm - h @ direction
    ) / scale
    x = x / scale[:, None]
    if len(guards):
        g = np.asarray(guards, float)
        # The thin SVD handles collinear protected prompts.
        _, s, v = np.linalg.svd(g, full_matrices=False)
        basis = v[s > max(1e-10, s[0] * 1e-9)]
        x = x - (x @ basis.T) @ basis
    return _finite(x.T @ np.linalg.solve(x @ x.T + ridge * np.eye(len(x)), y)).astype(
        np.float32
    )


class EvidenceSkill:
    """Train, test and roll back a native Evolve down-projection. One task, two label tokens."""

    def __init__(
        self, model, *, labels, backend="auto", device="auto", max_weight_gb=6
    ):
        if (
            not isinstance(labels, (tuple, list))
            or len(labels) != 2
            or not all(isinstance(a, str) and a.strip() for a in labels)
        ):
            raise ValueError("Two distinct single-token answers required")
        self.labels = tuple(labels)
        self._net = n = Evolve(
            model,
            config=EvolveConfig(rank=1, depth=1, candidates=0, tokens=2),
            backend=backend,
            device=device,
            max_weight_gb=max_weight_gb,
        )
        try:
            self._apple = n.backend == "mlx"
            m = n.net.model
            self._block = b = m.layers[-1].mlp.down_proj
            self._head = head = getattr(n.net, "lm_head", m.embed_tokens)
            if (
                "rmsnorm" not in type(m.norm).__name__.lower()
                or getattr(head, "bias", None) is not None
                or hasattr(head, "scales")
                or hasattr(b.base, "scales")
                or not all(hasattr(l, "self_attn") for l in m.layers)
            ):
                raise ValueError(
                    "Use a dense RMSNorm causal decoder with bias-free readout"
                )
            ids = [n.tok.encode(s, add_special_tokens=False) for s in labels]
            if ids[0] == ids[1] or any(
                len(i) != 1
                or i[0] in (n.tok.eos_token_id, getattr(n.tok, "unk_token_id", None))
                for i in ids
            ):
                raise ValueError("Use distinct single-token labels")
            self.ids = tuple(i[0] for i in ids)
            rows = [self._array(head.weight[i]) for i in self.ids]
            self._axis = _finite((rows[0] - rows[1]) * self._array(m.norm.weight))
            self._norm = float(np.linalg.norm(self._axis))
            if self._norm < 1e-7:
                raise ValueError("Degenerate answer direction")
            self._size = float(np.linalg.norm(self._array(b.base.weight)))
            self._binding = _key(
                dict(
                    schema="origami.imprint/1",
                    base=n.profile,
                    backend=n.backend,
                    labels=self.labels,
                    ids=self.ids,
                )
            )
            self._active = self._approved = None
            self.tokens = 0
            self.positions = 0
            self.retries = 0
        except BaseException:
            n.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._net is not None:
            self._net.close()
            self._net = self._block = self._head = self._active = self._approved = None

    def _array(self, x):
        if self._apple:
            import mlx.core as mx

            return np.array(x.astype(mx.float32), copy=True)
        return x.detach().float().cpu().numpy().copy()

    @contextmanager
    def _write(self, vector):
        b = self._block
        with self._net._original():
            if vector is None:
                yield
                return
            # Evolve computes 2 B A. Retain just the input vector and derive B from the frozen head.
            direction = (self._axis / (2 * self._norm))[:, None]
            if self._apple:
                import mlx.core as mx

                old = b.A, b.B
                b.A, b.B = mx.array(vector[None]), mx.array(direction)
            else:
                import torch

                with torch.no_grad():
                    old = b.A.clone(), b.B.clone()
                    b.A.copy_(torch.as_tensor(vector[None], device=b.A.device))
                    b.B.copy_(torch.as_tensor(direction, device=b.B.device))
            b.enabled = True
            try:
                yield
            finally:
                b.enabled = False
                if self._apple:
                    b.A, b.B = old
                else:
                    with torch.no_grad():
                        b.A.copy_(old[0])
                        b.B.copy_(old[1])

    def _batch(self, ids, capture):
        a = matrix(ids)
        self.positions += a.size
        self.tokens += sum(map(len, ids))
        n = self._net
        m = n.net.model
        cols = [len(t) - 1 for t in ids]
        store = []
        if self._apple:
            import mlx.core as mx
            import mlx.nn as nn

            idx = mx.arange(len(ids)), mx.array(cols)

            class Tap(nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner

                def __call__(self, x):
                    store.append(x[idx])
                    return self.inner(x)

            mlp = m.layers[-1].mlp
            orig = mlp.down_proj, m.norm
            try:
                if capture:
                    mlp.down_proj, m.norm = Tap(orig[0]), Tap(orig[1])
                hidden = m(mx.array(a))[idx]
            finally:
                if capture:
                    mlp.down_proj, m.norm = orig
            logits = (
                self._head.as_linear(hidden)
                if self._head is m.embed_tokens
                else self._head(hidden)
            ).astype(mx.float32)
            mx.eval(logits, *store)
            output = self._array(logits)
        else:
            import torch

            idx = torch.arange(len(ids), device=n.device), torch.tensor(
                cols, device=n.device
            )
            handles = []
            with torch.inference_mode():
                try:
                    if capture:
                        for mod in (self._block, m.norm):
                            handles.append(
                                mod.register_forward_pre_hook(
                                    lambda mod, args: store.append(args[0][idx])
                                )
                            )
                    hidden = m(
                        input_ids=torch.tensor(a, dtype=torch.long, device=n.device),
                        use_cache=False,
                    ).last_hidden_state[idx]
                    output = self._array(self._head(hidden))
                finally:
                    for hook in handles:
                        hook.remove()
        if capture and len(store) != 2:
            raise ValueError("Unsupported MLP or norm")
        values = [self._array(x) for x in store]
        return self._checked(ids, capture, output, values)

    def _checked(self, ids, capture, output, values):
        # Some fp16 backends overflow on mixed-length batches even when every
        # unpadded row is finite. Retry the complete batch once as singletons.
        if len(ids) > 1 and not all(np.isfinite(v).all() for v in [output, *values]):
            self.retries += 1
            splits = [self._batch([row], capture) for row in ids]
            return np.vstack([s[0] for s in splits]), [
                np.vstack(columns) for columns in zip(*(s[1] for s in splits))
            ]
        return _finite(output), [_finite(v) for v in values]

    def _run(self, prompts, vector=None, *, capture=False, seen=None):
        if self._net is None:
            raise RuntimeError("Closed skill")
        ids = [r[0] for r in self._net._prompts(prompts, seen)]
        out = []
        x = []
        h = []
        with self._write(vector):
            for i in range(0, len(ids), 12):
                logits, values = self._batch(ids[i : i + 12], capture)
                if capture:
                    x.append(values[0])
                    h.append(values[1])
                for row in logits:
                    gap = float(row[self.ids[0]] - row[self.ids[1]])
                    top = int(row.argmax())
                    out.append(
                        dict(
                            answer=self.labels[int(gap < 0)],
                            gap=gap,
                            top_id=top,
                            top=self._net.tok.decode([top]),
                        )
                    )
        if capture:
            return np.vstack(x), np.vstack(h), out
        return out

    def predict(self, prompts, *, original=False):
        """Return the constrained decision and unrestricted native next token."""
        return self._run(prompts, None if original else self._active)

    def _candidate(self, train, anchors, *, margin, ridge, seen):
        x, h, _ = self._run(list(train), capture=True, seen=seen)
        guards = (
            np.vstack([self._run(a, capture=True, seen=seen)[0] for a in anchors if a])
            if any(anchors)
            else []
        )
        v = _fit(
            x,
            h,
            self._axis,
            np.array([1 if a == self.labels[0] else -1 for a in train.values()]),
            guards,
            margin,
            ridge,
        )
        return v, float(np.linalg.norm(v) / self._size)

    def _validate(self, v):
        if (
            v.dtype != np.float32
            or v.shape != (self._block.A.shape[1],)
            or not np.isfinite(v).all()
            or np.linalg.norm(v) > 0.25 * self._size
        ):
            raise ValueError("Invalid or oversized weight update")

    def fit(
        self,
        inquiry,
        render,
        *,
        checks,
        protected,
        verify,
        anchors=(),
        margin=14.0,
        ridge=0.001,
    ):
        """Refit all repeated discoveries. Keep the current skill on failed validation.

        checks maps fresh prompts to verified label tokens. Protected prompts must
        preserve both their native first token and their two-way decision.
        """
        from .internalize74 import EvidenceInquiry

        if not isinstance(inquiry, EvidenceInquiry):
            raise ValueError("Use an EvidenceInquiry")
        if (
            type(margin) not in (float, int)
            or not 0 < margin <= 32
            or type(ridge) not in (float, int)
            or not 1e-7 <= ridge <= 1
        ):
            raise ValueError("Invalid solve settings")
        if (
            not isinstance(checks, dict)
            or not 2 <= len(checks) <= 512
            or set(checks.values()) != set(self.labels)
        ):
            raise ValueError("Include independent checks for both answers")
        if (
            not isinstance(protected, (tuple, list))
            or not 1 <= len(protected) <= 512
            or not isinstance(anchors, (tuple, list))
            or len(anchors) > 512
        ):
            raise ValueError(
                "Require 1 to 512 protected prompts and at most 512 anchors"
            )
        rows = inquiry.lessons(render)
        if set(rows.values()) != set(self.labels):
            raise ValueError("Insufficient verified examples of both labels")
        seen = set()
        self._net._prompts(list(checks), seen)
        for p, a in checks.items():
            if verify(p, a) is not True:
                raise ValueError("Unverified check")
        v, ratio = self._candidate(
            rows, [protected, anchors], margin=margin, ridge=ridge, seen=seen
        )
        result = dict(
            retained=False,
            relative=ratio,
            lessons=len(rows),
            checks=len(checks),
            protected=len(protected),
        )
        if ratio > 0.25:
            return dict(result, reason="weight limit")
        self._validate(v)
        before = self.predict(list(checks)) + self.predict(list(protected))
        after = self._run(list(checks), v) + self._run(list(protected), v)
        accepted, stats = _gate(before, after, list(checks.values()))
        result.update(stats)
        if accepted:
            self._active = v
            self._approved = _key(
                [
                    self._binding,
                    inquiry.snapshot,
                    rows,
                    checks,
                    list(protected),
                    result,
                    v.tolist(),
                ]
            )
            return dict(result, retained=True, reason="verified")
        return dict(result, reason="insufficient gain or interference")

    def recall(self, subject, *, render, authorize, minimum=5.0):
        """Query a stable preference only on an explicitly authorized task.

        Authorize against trusted scope, operation, version and subject metadata.
        Supply two to four independent renderings. No raw instruction is rewritten.
        A missing skill, denial, or disagreement returns no answer.
        """
        from .internalize74 import _text

        subject = _text(subject)
        if type(minimum) not in (float, int) or not 0 < minimum <= 100:
            raise ValueError("Use a positive native logit-gap floor")
        if self._net is None:
            raise RuntimeError("Closed skill")
        if self._active is None:
            return dict(action="investigate", answer=None, reads=[])
        binding = self._approved
        if authorize(subject, binding) is not True:
            return dict(action="preserve", answer=None, reads=[])
        prompts = render(subject)
        if not isinstance(prompts, (tuple, list)) or not 2 <= len(prompts) <= 4:
            raise ValueError("Use two to four distinct probes")
        if self._approved != binding:
            raise RuntimeError("Skill changed during authorization")
        reads = self._run(prompts, self._active, seen=set())
        if (
            len({r["answer"] for r in reads}) != 1
            or min(abs(r["gap"]) for r in reads) < minimum
        ):
            return dict(action="investigate", answer=None, reads=reads)
        return dict(action="recall", answer=reads[0]["answer"], reads=reads)

    @property
    def receipt(self):
        """Identifier of the active skill's validation record, or None."""
        return self._approved

    def rollback(self):
        """Detach the current update and return to the base model."""
        self._active = self._approved = None

    def save(self, path):
        """Write one validated numeric skill without records or prompts. Return its SHA-256."""
        from safetensors.numpy import save

        if self._approved is None or Path(path).suffix != ".safetensors":
            raise ValueError("Need a retained skill and a .safetensors filename")
        self._validate(self._active)
        data = save(
            {"A": self._active},
            metadata={"binding": self._binding, "receipt": self._approved},
        )
        write_once(path, data)
        return hashlib.sha256(data).hexdigest()

    def load(self, path, *, sha256):
        """Restore using a separately trusted file digest on the same model, backend and label pair."""
        from safetensors import deserialize
        import json

        with Path(path).open("rb") as f:
            raw = f.read(1048577)
        if len(raw) > 1048576 or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Changed or oversized skill")
        contents = deserialize(raw)
        meta = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")])[
            "__metadata__"
        ]
        if (
            meta.get("binding") != self._binding
            or len(meta.get("receipt", "")) != 64
            or len(contents) != 1
        ):
            raise ValueError("Skill does not match this receiver")
        name, item = contents[0]
        if (
            name != "A"
            or item["dtype"] != "F32"
            or item["shape"] != [self._block.A.shape[1]]
        ):
            raise ValueError("Invalid skill shape")
        v = np.frombuffer(item["data"], dtype="<f4").copy()
        self._validate(v)
        self._active, self._approved = v, meta["receipt"]


def _gate(before, after, answers):
    old = [z["answer"] == a for a, z in zip(answers, before)]
    new = [z["answer"] == a for a, z in zip(answers, after)]
    lost = sum(a and not b for a, b in zip(old, new))
    damage = sum(
        (a["top_id"], a["answer"]) != (b["top_id"], b["answer"])
        for a, b in list(zip(before, after))[len(answers) :]
    )
    return sum(new) > sum(old) and not lost and not damage, dict(
        before=sum(old), after=sum(new), lost=lost, changed=damage
    )
