"""Independently fitted continuous skills, joined only by the receiver's attention."""

from dataclasses import dataclass
import hashlib, json, os
from pathlib import Path
from threading import RLock
import numpy as np
from .engine import Evolve, EvolveConfig
from .engram import _rows, _finite
from .engram_memory import unit
from .job import _key
from .attention70 import Receiver, features


@dataclass(frozen=True)
class _Skill:
    center: np.ndarray
    axes: np.ndarray

    def project(self, x):
        z = _finite((x - self.center) @ self.axes)
        if np.any(np.linalg.norm(z, axis=1) < 1e-8):
            raise ValueError("No recoverable direction for a source")
        return unit(z)


def fit_axes(x, width, ridge, method="linked"):
    """Regularized paired covariance in the observed sample span. No class prototypes."""
    x = _finite(np.asarray(x, dtype=np.float64))
    if (
        x.ndim != 2
        or len(x) % 2
        or not 4 <= len(x) <= 512
        or not 1 <= width <= 128
        or not 1e-5 <= ridge <= 100
    ):
        raise ValueError("Invalid skill fit")
    center = x.mean(0)
    z = x - center
    d, u = np.linalg.eigh(z @ z.T)
    keep = d > max(1e-9, d[-1] * 1e-8)
    d, u = d[keep], u[:, keep]
    if len(d) < 2:
        raise ValueError("Insufficient independent language variation")
    if method == "pca":
        j = min(width, len(d))
        axes = z.T @ (u[:, -j:] / np.sqrt(d[-j:]))
        spectrum = d[-j:][::-1]
    elif method == "linked":
        whiten = u * np.sqrt(d / (d + ridge))
        coupling = whiten.T @ whiten[np.arange(len(x)) ^ 1]
        val, v = np.linalg.eigh((coupling + coupling.T) / 2)
        j = min(width, int((val > 1e-6).sum()))
        if j < 2:
            raise ValueError("No supported paired subspace")
        spectrum = val[-j:][::-1]
        axes = z.T @ ((u / np.sqrt(d * (d + ridge))) @ v[:, -j:])
    else:
        raise ValueError("Unknown fitting rule")
    axes = np.pad(axes, ((0, 0), (0, width - j)))
    return _Skill(center.astype("f"), _finite(axes.astype("f"))), spectrum.tolist()


def _packed(parts, width):
    """Concatenate equal-norm field vectors, without comparing requests to records."""
    block = np.concatenate(parts, axis=-1) / np.sqrt(len(parts))
    if block.shape[-1] > width - 1:
        raise ValueError("Not enough attention coordinates")
    return np.pad(
        block, [(0, 0)] * (block.ndim - 1) + [(0, width - 1 - block.shape[-1])]
    ).astype("f")


def _fingerprint(arrays, info):
    return _key(
        [info, {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}]
    )


class LatentComposer:
    """Teach independent text relationships and bind them to dynamic one-token outputs."""

    def __init__(
        self,
        model,
        *,
        backend="auto",
        device="auto",
        rank=None,
        ridge=0.03,
        max_weight_gb=6,
    ):
        if type(ridge) not in (float, int) or not 1e-5 <= ridge <= 100:
            raise ValueError("Invalid regularization")
        self._lock = RLock()
        self._n = Evolve(
            model,
            config=EvolveConfig(depth=2, rank=8, tokens=2, candidates=0),
            backend=backend,
            device=device,
            max_weight_gb=max_weight_gb,
        )
        try:
            self._r = Receiver(self._n)
            size = (self._r.width - 1) // 2
            if rank is None:
                rank = size
            if type(rank) is not int or not 2 <= rank <= size:
                raise ValueError("Invalid per-skill rank")
            self._rank = rank
            self._ridge = ridge
            self._skills = {}
            self._sites = ()
            self._identity = dict(
                schema="origami.latent/1",
                model=self._n.profile,
                backend=self._n.backend,
                rank=rank,
                width=self._r.width,
            )
        except BaseException:
            self._n.close()
            raise

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *args):
        self.close()

    def _open(self):
        if self._r is None:
            raise RuntimeError("Closed composer")

    def close(self):
        with self._lock:
            if self._r is not None:
                self._skills.clear()
                self._n.close()
                self._r = None

    @property
    def skills(self):
        return tuple(self._skills)

    def _inputs(self, texts, seen=None):
        ids = [t[0] for t in self._n._prompts(texts, seen)]
        if max(map(len, ids)) > 192:
            raise ValueError("Source exceeds 192 tokens")
        return ids

    def _check_name(self, name):
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 64
            or name in self._skills
            or len(self._skills) >= 8
        ):
            raise ValueError("Choose a new skill name within the eight-skill budget")

    def fit(self, name, pairs, *, verify):
        """Fit one skill using independent, verified same-meaning examples."""
        with self._lock:
            self._open()
            self._check_name(name)
            rows = _rows(pairs)
            if len(rows) < 16 or not callable(verify):
                raise ValueError("Need 8..256 pairs and an independent predicate")
            ids = self._inputs(rows, set())
            if not all(verify(a, b) is True for a, b in zip(rows[::2], rows[1::2])):
                raise ValueError("Unverified pair")
            skill, spectrum = fit_axes(features(self._n, ids), self._rank, self._ridge)
            self._open()
            self._check_name(name)
            self._skills[name] = skill
            return dict(
                skill=name,
                rank=len(spectrum),
                spectrum=spectrum,
                pairs=len(rows) // 2,
                bytes=skill.axes.nbytes + skill.center.nbytes,
            )

    def remove(self, name):
        with self._lock:
            self._open()
            if name not in self._skills:
                raise ValueError("Unknown skill")
            del self._skills[name]

    def encode(self, name, texts):
        """Return independent continuous vectors. No text is persisted."""
        with self._lock:
            self._open()
            if (
                name not in self._skills
                or not isinstance(texts, (list, tuple))
                or not 1 <= len(texts) <= 512
            ):
                raise ValueError("Supply a fitted skill and 1..512 texts")
            return self._skills[name].project(features(self._n, self._inputs(texts)))

    def calibrate(
        self, *, probe_names=(" John", " Mary", " David", " Sarah"), seed=701
    ):
        """Locate layers with measurable causal copy behavior. No task examples."""
        with self._lock:
            self._open()
            if not isinstance(probe_names, (tuple, list)) or len(probe_names) != 4:
                raise ValueError("Supply four calibration names")
            self._sites = ()
            rng = np.random.default_rng(seed)
            width = self._r.width - 1
            noise = rng.normal(size=(24, 4, width))
            k = noise / np.linalg.norm(noise, axis=-1, keepdims=True)
            y = rng.permutation(np.arange(24) % 4)
            q = k[np.arange(24), y, :] + 0.08 * rng.normal(size=(24, width))
            q = unit(q)
            depth = len(self._r.m.layers)
            attempts = []
            best = None
            for start, size in (
                (4, 4),
                (6, 4),
                (6, 6),
                (8, 6),
                (10, 6),
                (12, 6),
                (6, 3),
                (10, 8),
                (8, 8),
            ):
                if start > depth:
                    continue
                sites = tuple(range(depth - start, depth - start + size))
                trace, _ = self._r.read(probe_names, q, k, sites)
                right = sum(
                    ans == probe_names[i] for i, ans in zip(y, trace["answers"])
                )
                logits = np.asarray(trace["candidate_logits"])
                true = logits[np.arange(len(q)), y].copy()
                logits[np.arange(len(q)), y] = -np.inf
                margin = float(np.mean(true - logits.max(axis=1)))
                attempts.append(
                    dict(
                        sites=list(sites),
                        correct=right,
                        margin=margin,
                        positions=trace["positions"],
                    )
                )
                score = right, margin, -size
                if right >= 18 and (best is None or score > best):
                    best = score
                    selected = sites
            if best:
                self._sites = selected
            return dict(
                action="ready" if best else "abstain",
                sites=list(self._sites),
                attempts=attempts,
            )

    def compose(self, request, records, *, min_gap=0.0):
        """Pass two independent fields into native attention. Keep off-list generations visible."""
        with self._lock:
            self._open()
            if (
                not isinstance(request, dict)
                or len(request) != 2
                or not set(request) <= set(self._skills)
            ):
                raise ValueError("Supply two fitted fields")
            if (
                not isinstance(records, dict)
                or not 2 <= len(records) <= 8
                or any(
                    not isinstance(t, dict) or set(t) != set(request)
                    for t in records.values()
                )
            ):
                raise ValueError("Supply 2..8 named records with the same fields")
            if type(min_gap) not in (float, int) or not 0 <= min_gap < float("inf"):
                raise ValueError("Invalid margin")
            if not self._sites:
                return dict(
                    action="abstain", answer=None, reason="uncalibrated receiver"
                )
            names = list(records)
            fields = sorted(request)
            parts = [
                self.encode(
                    field,
                    [request[field]] + [record[field] for record in records.values()],
                )
                for field in fields
            ]
            z = _packed(parts, self._r.width)
            trace, _ = self._r.read(names, z[:1], z[None, 1:], self._sites)
            token = trace["answers"][0]
            scores = sorted(trace["candidate_logits"][0])
            gap = scores[-1] - scores[-2]
            reason = (
                "off list"
                if token not in names
                else ("weak margin" if gap <= min_gap else None)
            )
            return dict(
                action="abstain" if reason else "answer",
                answer=None if reason else token,
                reason=reason,
                gap=gap,
                fields=fields,
                trace=trace,
            )

    def match(self, request, records, *, min_gap=0.0):
        """Cheaper external control. Use role-wise cosine, skipping the decoder route."""
        with self._lock:
            self._open()
            if (
                not isinstance(request, dict)
                or len(request) != 2
                or not set(request) <= set(self._skills)
            ):
                raise ValueError("Supply two fitted fields")
            if (
                not isinstance(records, dict)
                or not 2 <= len(records) <= 8
                or any(
                    not isinstance(k, str)
                    or not k.strip()
                    or len(k) > 128
                    or not isinstance(v, dict)
                    or set(v) != set(request)
                    for k, v in records.items()
                )
            ):
                raise ValueError("Supply 2..8 named records with the same fields")
            if type(min_gap) not in (float, int) or not 0 <= min_gap < float("inf"):
                raise ValueError("Invalid minimum cosine difference")
            by_field = {}
            for field in sorted(request):
                rows = self.encode(
                    field,
                    [request[field]] + [record[field] for record in records.values()],
                )
                by_field[field] = np.einsum("ij,j->i", rows[1:], rows[0])
            scores = sum(by_field.values()) / len(by_field)
            order = np.argsort(scores)
            gap = float(scores[order[-1]] - scores[order[-2]])
            return dict(
                action="match" if gap > min_gap else "abstain",
                answer=list(records)[order[-1]] if gap > min_gap else None,
                gap=gap,
                similarity=dict(zip(records, scores.tolist())),
                fields={
                    field: dict(zip(records, value.tolist()))
                    for field, value in by_field.items()
                },
            )

    def save_skill(self, name, path):
        """Save one fitted map. The receiver must calibrate separately."""
        from safetensors.numpy import save

        with self._lock:
            self._open()
            if name not in self._skills:
                raise ValueError("Unknown skill")
            skill = self._skills[name]
            arrays = dict(center=skill.center, axes=skill.axes)
            tag = _fingerprint(arrays, self._identity)
            buf = save(arrays, metadata=dict(identity=_key(self._identity), digest=tag))
            with os.fdopen(
                os.open(path, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600), "wb"
            ) as f:
                f.write(buf)
            return tag

    def load_skill(self, name, path):
        """Load a trusted local skill fitted on the same model, backend and rank."""
        from safetensors import safe_open

        with self._lock:
            self._open()
            self._check_name(name)
            p = Path(path)
            d = 3 * self._r.hidden
            if not p.is_file() or p.stat().st_size > d * (self._rank + 1) * 4 + 4096:
                raise ValueError("Invalid skill file size")
            with safe_open(str(p), framework="np") as f:
                if set(f.keys()) != {"center", "axes"}:
                    raise ValueError("Invalid skill schema")
                arrays = {k: _finite(f.get_tensor(k)) for k in f.keys()}
                metadata = f.metadata()
            if (
                arrays["center"].shape != (d,)
                or arrays["axes"].shape != (d, self._rank)
                or any(t.dtype != np.float32 for t in arrays.values())
            ):
                raise ValueError("Invalid skill dimensions")
            tag = _fingerprint(arrays, self._identity)
            if metadata != dict(identity=_key(self._identity), digest=tag):
                raise ValueError("Wrong model, backend or map")
            self._skills[name] = _Skill(**arrays)
            return tag
