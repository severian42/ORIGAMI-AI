"""Test an output bottleneck, then fit a reversible one-row change on separate evidence."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from ..evolve.artifacts import write_once
from ..learning.trainer import normalize
from .geometry import decoder


def _keys(net, texts):
    if isinstance(texts, str) or not 1 <= len(texts) <= 512:
        raise ValueError("Use 1 to 512 prompts per split")
    items = net._prompts(texts, set())
    return frozenset([normalize(q) for q in texts] + [tuple(r[0]) for r in items])


def _tasks(tasks, *, token_tasks=()):
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("Name each verification panel")
    rows = []
    for name, items in tasks.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(items, (list, tuple))
            or not items
        ):
            raise ValueError("Use named, nonempty checks")
        for item in items:
            if (
                len(rows) >= 512
                or not isinstance(item, dict)
                or set(item) != {"prompt", "answer"}
                or not all(
                    isinstance(v, str) and v.strip() and len(v) <= 32768
                    for v in item.values()
                )
            ):
                raise ValueError("Use at most 512 prompt/answer checks")
            expected = item["answer"] if name in token_tasks else item["answer"].strip()
            rows.append((name, item["prompt"], expected))
    return rows


def _id(net, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Choose a visible token")
    ids = net.tok.encode(text, add_special_tokens=False)
    if len(ids) != 1 or ids[0] == net.tok.eos_token_id:
        raise ValueError(
            "Choose one non-stop token including its prefix space if needed"
        )
    return ids[0]


def _forward(net, ids, *, features=False, mask=None):
    """One unpadded pass. All vocabulary entries compete except a named diagnostic ablation."""
    if net.backend == "mlx":
        import mlx.core as mx

        h = net.net.model(mx.array([ids]))[0, -1]
        if features:
            return np.asarray(h.astype(mx.float32))
        z = net._project(h[None, :])[0]
        if not mx.all(mx.isfinite(z)).item():
            raise FloatingPointError("Invalid logits")
        if mask is not None:
            z[mask] = -float("inf")
        return int(mx.argmax(z).item())
    import torch

    with torch.inference_mode():
        h = net.net.model(
            input_ids=torch.tensor([ids], device=net.device), use_cache=False
        ).last_hidden_state[0, -1]
        if features:
            return h.float().cpu().numpy()
        z = net.net.get_output_embeddings()(h[None, :])[0]
        if not torch.isfinite(z).all().item():
            raise FloatingPointError("Invalid logits")
        if mask is not None:
            z[mask] = -float("inf")
        return int(z.argmax().item())


def _read(net, text, readout):
    if readout == "line":
        return _generate(net, text)
    if readout != "token":
        raise ValueError("Choose line or token readout")
    prefix = net.tok.encode(text, add_special_tokens=False)
    k = _forward(net, prefix)
    return None if k == net.tok.eos_token_id else net.tok.decode([k])


def _generate(net, text, mask=None):
    prefix = net.tok.encode(text, add_special_tokens=False)
    out = []
    for _ in range(net.cfg.tokens):
        value = _forward(net, prefix + out, mask=mask)
        if value == net.tok.eos_token_id:
            return net.tok.decode(out).strip()
        out.append(value)
        line = net.tok.decode(out)
        if "\n" in line:
            return line.partition("\n")[0].strip()
    return None


@dataclass(frozen=True)
class DiagnosisReport:
    """Contains private responses. Use summary() for aggregate counts."""

    profile: str
    revision: str | None
    backend: str
    skill: str | None
    token: str
    placebo: str
    weight_gb: float
    tokens: int
    seen: frozenset
    cases: tuple

    def summary(self):
        result = {}
        for task, _, gold, old, now, blocked, control in self.cases:
            counts = result.setdefault(
                task,
                dict(
                    n=0,
                    before=0,
                    after=0,
                    lost=0,
                    fixed=0,
                    recovered=0,
                    placebo=0,
                    specific=0,
                ),
            )
            lost = old == gold and now != gold
            counts["n"] += 1
            counts["before"] += old == gold
            counts["after"] += now == gold
            counts["lost"] += lost
            counts["fixed"] += old != gold and now == gold
            counts["recovered"] += lost and blocked == gold
            counts["placebo"] += lost and control == gold
            counts["specific"] += lost and blocked == gold and control != gold
        return result


def diagnose(
    model, reference, tasks, *, token, placebo, skill=None, tokens=16, weight_gb=10
):
    """Compare to a separate checkpoint or the frozen base. Never suppress tokens while serving."""
    from .session import LocalModel

    rows = _tasks(tasks)
    if type(tokens) is not int or not 2 <= tokens <= 64:
        raise ValueError("Use 2–64 generated tokens")
    texts = [r[1] for r in rows]
    ref = (
        reference
        if isinstance(reference, LocalModel)
        else LocalModel(reference, backend=model.backend, directory=model.directory)
    )
    with decoder(model, skill=skill, weight_gb=weight_gb, tokens=tokens) as (net, key):
        if net.cfg.stop != "line" or net.cfg.tokens > 64:
            raise ValueError("Requires line stopping and a maximum of 64 tokens")
        actual = net.cfg.tokens
        seen = _keys(net, texts)
        target = _id(net, token)
        control = _id(net, placebo)
        if target == control:
            raise ValueError("Choose distinct control and test tokens")
        profile, backend = net.profile, net.backend
        cases = [
            tuple(_generate(net, q, mask) for mask in (None, target, control))
            for q in texts
        ]
    with decoder(ref, weight_gb=weight_gb, tokens=actual) as (net, _):
        _keys(net, texts)
        old = [_generate(net, q) for q in texts]
    return DiagnosisReport(
        profile,
        key,
        backend,
        skill,
        token,
        placebo,
        weight_gb,
        actual,
        seen,
        tuple((*r, o, *a) for r, o, a in zip(rows, old, cases, strict=True)),
    )


def _fit(x, count, strength, ridge):
    """Ridge regression in final-normalization coordinates. Protect the trailing rows."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not 0 < count < len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid activation bank")
    scale = max(1e-8, np.median(np.linalg.norm(x, axis=1)))
    y = np.zeros(len(x))
    y[:count] = -strength
    w = np.ones(len(x))
    w[count:] = np.sqrt(20.0)
    a = x * (w[:, None] / scale)
    coeff = a.T @ np.linalg.solve(a @ a.T + ridge * np.eye(len(x)), y * w)
    delta = coeff / scale
    if not np.isfinite(delta).all():
        raise FloatingPointError("Nonfinite row")
    return delta.astype(np.float32)


def _head(net):
    if net.backend == "mlx":
        import mlx.nn as nn

        head = getattr(net.net, "lm_head", None)
        head = net.net.model.embed_tokens if head is None else head
        if hasattr(head, "scales") or not isinstance(head, (nn.Embedding, nn.Linear)):
            raise ValueError("Row repair requires a dense decoder head")
    else:
        head = net.net.get_output_embeddings()
        if head is None or not head.weight.is_floating_point():
            raise ValueError("Requires a dense output layer")
    if len(head.weight.shape) != 2:
        raise ValueError("Use a dense two-dimensional output layer")
    return head


@contextmanager
def _apply(net, index, delta):
    head = _head(net)
    weight = head.weight
    if (
        not 0 <= index < weight.shape[0]
        or delta.shape != (weight.shape[1],)
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Incompatible output update")
    if net.backend == "mlx":
        import mlx.core as mx

        row = (weight[index].astype(mx.float32) + mx.array(delta)).astype(weight.dtype)
        if not mx.all(mx.isfinite(row)).item():
            raise ValueError("Overflow in output row")
        try:
            head.weight = mx.concatenate(
                (weight[:index], row[None, :], weight[index + 1 :])
            )
            mx.eval(head.weight)
            yield
        finally:
            head.weight = weight
    else:
        import torch

        with torch.no_grad():
            original = weight[index].clone()
            row = (original.float() + torch.tensor(delta, device=weight.device)).to(
                weight.dtype
            )
            if not torch.isfinite(row).all().item():
                raise ValueError("Overflow in output row")
        try:
            with torch.no_grad():
                weight[index].copy_(row)
            yield
        finally:
            with torch.no_grad():
                weight[index].copy_(original)


@contextmanager
def _bound(model, meta):
    with decoder(
        model, skill=meta["skill"], weight_gb=meta["weight_gb"], tokens=meta["tokens"]
    ) as (net, key):
        if (net.profile, key, net.backend, net.cfg.tokens, net.cfg.stop) != (
            meta["profile"],
            meta["revision"],
            meta["backend"],
            meta["tokens"],
            "line",
        ):
            raise ValueError("Use the exact checkpoint, active skill and backend")
        yield net, _id(net, meta["token"])


@contextmanager
def _serve(model, meta, delta):
    with _bound(model, meta) as (net, index), _apply(net, index, delta):
        active = True

        def generate(prompt, *, readout="line"):
            if not active:
                raise RuntimeError("Closed repair session")
            _keys(net, [prompt])
            return _read(net, prompt, readout)

        try:
            yield generate
        finally:
            active = False


def _bytes(meta, delta):
    return json.dumps(
        dict(schema="origami.row/1", binding=meta, delta=delta.tolist()),
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


class Repair:
    """A single candidate. Qualification is one-shot. It cannot alter the base on disk."""

    def __init__(self, model, meta, delta, seen):
        self._model = model
        self._meta = meta
        self._delta = delta
        self._seen = seen
        self._tried = False
        self._approved = None

    def verify(self, *, target, protected, token_tasks=()):
        """Score complete lines unless a named protected capability is a first-token decision."""
        if self._tried:
            raise RuntimeError("This repair has already been audited")
        if not isinstance(token_tasks, (tuple, list)) or not all(
            isinstance(k, str) for k in token_tasks
        ):
            raise ValueError("Name protected first-token decisions explicitly")
        a, b = _tasks(target), _tasks(protected, token_tasks=token_tasks)
        if not set(token_tasks) <= set(protected) or set(token_tasks) & set(target):
            raise ValueError(
                "Only distinct protected capabilities can use first-token decisions"
            )
        rows = a + b
        with _bound(self._model, self._meta) as (net, index):
            if self._seen & _keys(net, [r[1] for r in rows]):
                raise ValueError("Hold out new prompts for verification")
            for task, _, expected in b:
                if task in token_tasks:
                    identifier = _id(net, expected)
                    if net.tok.decode([identifier]) != expected:
                        raise ValueError("Expected first token must round-trip exactly")

            def probe():
                return [
                    _read(net, q, "token" if task in token_tasks else "line")
                    for task, q, _ in rows
                ]

            self._tried = True
            old = probe()
            with _apply(net, index, self._delta):
                new = probe()
            if old != probe():
                raise RuntimeError("Failed restoration")
        from .evidence import compare_outcomes

        result = compare_outcomes(
            (
                "target" if i < len(a) else "protected",
                task,
                before == answer,
                after == answer,
            )
            for i, ((task, _, answer), before, after) in enumerate(
                zip(rows, old, new, strict=True)
            )
        )
        if result["passed"]:
            self._approved = _bytes(self._meta, self._delta)
        return result

    def save_verified(self, destination):
        if not self._approved or self._approved != _bytes(self._meta, self._delta):
            raise ValueError("Unverified or changed repair")
        write_once(destination, self._approved)
        return hashlib.sha256(self._approved).hexdigest()

    def serve(self):
        if not self._approved or self._approved != _bytes(self._meta, self._delta):
            raise ValueError("Unverified or changed repair")
        return _serve(self._model, dict(self._meta), self._delta.copy())


def open_repair(model, path, *, sha256):
    """Load a trusted local patch using the digest stored separately at qualification."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2**20:
        raise ValueError("Invalid repair file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Changed repair file")
    record = json.loads(raw)
    if record["schema"] != "origami.row/1":
        raise ValueError("Unknown repair format")
    return _serve(
        model, record["binding"], np.asarray(record["delta"], dtype=np.float32)
    )


def repair(model, report, *, reduce_on, preserve_on, strength=12.0, ridge=0.05):
    """Fit a candidate only when the named ablation recovered a previously correct response."""
    if not isinstance(report, DiagnosisReport) or not any(
        t["specific"] for t in report.summary().values()
    ):
        raise ValueError("Need a specific recovery against the placebo")
    if (
        not all(type(v) in (float, int) for v in (strength, ridge))
        or not 0 < strength <= 50
        or not 1e-6 <= ridge <= 100
    ):
        raise ValueError("Out of range repair settings")
    if not all(isinstance(v, (list, tuple)) and v for v in (reduce_on, preserve_on)):
        raise ValueError("Provide two nonempty prompt panels")
    prompts = [*reduce_on, *preserve_on]
    meta = {
        k: getattr(report, k)
        for k in (
            "profile",
            "revision",
            "backend",
            "skill",
            "token",
            "weight_gb",
            "tokens",
        )
    }
    with _bound(model, meta) as (net, index):
        _head(net)
        seen = _keys(net, prompts)
        if seen & report.seen:
            raise ValueError("Use disjoint fitting prompts")
        x = [
            _forward(net, net.tok.encode(q, add_special_tokens=False), features=True)
            for q in prompts
        ]
        delta = _fit(x, len(reduce_on), strength, ridge)
    return Repair(model, meta, delta, seen | report.seen)
