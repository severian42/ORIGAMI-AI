"""Response-guided operators over two frozen skill maps and a third outcome space."""

from pathlib import Path
import os
import numpy as np
from .engram import _finite
from .latent70 import LatentComposer, _fingerprint
from .job import _key


def _matrix(x):
    x = _finite(np.asarray(x, dtype=np.float64))
    if (
        x.ndim != 2
        or not 1 <= x.shape[1] <= 64
        or not 1 <= len(x) <= 4096
        or np.max(np.abs(x)) > 2
    ):
        raise ValueError("Expected bounded rows with at most 64 coordinates")
    return x


def _center(x, shrink):
    mu = x.mean(0)
    x = x - mu
    d, u = np.linalg.eigh((x.T @ x) / len(x))
    keep = d > max(1e-10, 1e-7 * d[-1])
    if not keep.any():
        raise ValueError("No variation in this input skill")
    w = u[:, keep] / np.sqrt(d[keep] + shrink * d[-1])
    return mu, x @ w, w


def _leading(tensor, rank):
    v = tensor.reshape(len(tensor), -1)
    d, u = np.linalg.eigh(v @ v.T)
    keep = min(rank, int((d > max(1e-14, 1e-9 * d[-1])).sum()))
    return u[:, ::-1][:, :keep], np.sqrt(np.maximum(0, d[::-1]))


def _blocks(state, x, z):
    x = x - state["x0"]
    z = z - state["z0"]
    a = x @ state["left"]
    b = z @ state["right"]
    crossed = (a[:, :, None] * b[:, None, :]).reshape(len(x), -1)
    columns = [x, z, crossed]
    if int(state["aligned"][0]):
        columns.extend((x * z, abs(x - z), np.sum(x * z, axis=1, keepdims=True)))
    return np.column_stack(columns)


def _ridge(x, y, ridge):
    # Penalty relative to the average feature energy, with an unpenalized intercept.
    x0 = x.mean(0)
    y0 = y.mean(0)
    x = x - x0
    y = y - y0
    reg = max(1e-10, ridge * np.sum(x * x) / x.shape[1])
    if x.shape[1] <= len(x):
        mat = x.T @ x
        mat.flat[:: len(mat) + 1] += reg
        w = np.linalg.solve(mat, x.T @ y)
    else:
        mat = x @ x.T
        mat.flat[:: len(mat) + 1] += reg
        w = x.T @ np.linalg.solve(mat, y)
    return _finite(w), _finite(y0 - x0 @ w)


def _fit(x, z, y, *, rank=3, ridge=0.1, shrink=0.1, aligned=False, refine=0):
    x, z, y = map(_matrix, (x, z, y))
    if (
        len(x) != len(z)
        or len(x) != len(y)
        or len(x) < 8
        or x.shape != z.shape
        or x.shape != y.shape
        or type(rank) != int
        or not 1 <= rank <= min(x.shape[1], 32)
        or type(ridge) not in (int, float)
        or not 1e-7 <= ridge <= 1e4
        or type(shrink) not in (int, float)
        or not 0 <= shrink <= 100
        or type(aligned) != bool
        or type(refine) != int
        or not 0 <= refine <= 6
    ):
        raise ValueError("Invalid operator dimensions or regularization")
    x0, a, wa = _center(x, shrink)
    z0, b, wb = _center(z, shrink)
    c = y - y.mean(0)
    scale = c.std(0)
    if scale.max() < 1e-7:
        raise ValueError("Outcomes must vary")
    c = c / np.maximum(scale, scale.max() * 1e-3)
    # Answer-weighted cross moments. Unfolding only happens on the fitting split.
    t = np.einsum("ni,nj,nk->ijk", a, b, c, optimize=True) / len(x)
    l, ls = _leading(t, rank)
    r, rs = _leading(t.swapaxes(0, 1), rank)
    # Alternately constrain the other input to its supported response directions.
    for _ in range(refine):
        if not (l.size and r.size):
            break
        l, _ = _leading(np.einsum("ijk,jh->ihk", t, r, optimize=True), rank)
        r, _ = _leading(np.einsum("ijk,ih->jhk", t, l, optimize=True), rank)
    state = dict(
        x0=x0, z0=z0, left=wa @ l, right=wb @ r, aligned=np.array([float(aligned)])
    )
    # Normalize entire blocks so that either main effect can survive a weak interaction.
    d = _blocks(state, x, z)
    sizes = [x.shape[1], z.shape[1], l.shape[1] * r.shape[1]]
    if aligned:
        sizes.extend([x.shape[1], x.shape[1], 1])
    div = []
    for v in np.split(d, np.cumsum(sizes)[:-1], axis=1):
        div.extend([max(1e-7, float(np.sqrt(np.var(v, axis=0).sum())))] * v.shape[1])
    w, offset = _ridge(d / np.asarray(div), y, ridge)
    state.update(w=w / np.asarray(div)[:, None], offset=offset)
    return {k: _finite(v.astype("float64")) for k, v in state.items()}, dict(
        rows=len(x),
        dimensions=sizes,
        rank=[l.shape[1], r.shape[1]],
        spectra=[ls.tolist(), rs.tolist()],
    )


def _predict(state, x, z, interaction=True):
    x, z = map(_matrix, (x, z))
    if x.shape != z.shape or x.shape[1] != len(state["x0"]):
        raise ValueError("Wrong operator inputs")
    d = _blocks(state, x, z)
    if not interaction:
        d[:, 2 * x.shape[1] :] = 0
    return _finite(d @ state["w"] + state["offset"])


def _pad(x, width):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < 1e-9):
        raise ValueError("Undefined outcome direction")
    return np.pad(
        x / n, [(0, 0)] * (x.ndim - 1) + [(0, width - 1 - x.shape[-1])]
    ).astype("f")


def _route(m, names, queries, keys):
    if not m._sites:
        raise ValueError("Calibrate the receiver before routing")
    args = (_pad(queries, m._r.width), _pad(keys, m._r.width))
    return m._r.read(names, *args, m._sites)


class RelationalOperator:
    """Fit (left text, context text) to outcome text. The composer owns the frozen skills."""

    def __init__(self, composer, left, right, outcome):
        if not isinstance(composer, LatentComposer):
            raise TypeError("Expected an open LatentComposer")
        self._m = composer
        self._names = (left, right, outcome)
        self._state = None
        with composer._lock:
            self._id = self._identity()

    def _identity(self):
        m = self._m
        m._open()
        if m._rank > 64 or not all(
            isinstance(k, str) and k in m._skills for k in self._names
        ):
            raise ValueError("Supply three fitted skill references of width at most 64")
        tags = [
            _fingerprint(
                dict(center=m._skills[k].center, axes=m._skills[k].axes), m._identity
            )
            for k in self._names
        ]
        return dict(
            schema="origami.operator/1", scope=m._identity, names=self._names, maps=tags
        )

    def _check(self, fitted=True):
        if self._id != self._identity():
            raise ValueError("Bound skill changed")
        if fitted and self._state is None:
            raise RuntimeError("Fit or load the operator first")

    def fit(
        self, triples, *, verify, rank=3, ridge=0.1, shrink=0.1, aligned=False, refine=0
    ):
        """Accept 8..4096 verified (input, context, outcome) triples, no candidate names."""
        m = self._m
        with m._lock:
            self._check(False)
            if (
                not isinstance(triples, (list, tuple))
                or not 8 <= len(triples) <= 4096
                or not callable(verify)
                or (aligned and self._names[0] != self._names[1])
            ):
                raise ValueError(
                    "Require a verifier, bounded data and compatible views"
                )
            if any(
                not isinstance(t, (list, tuple))
                or len(t) != 3
                or any(
                    not isinstance(v, str) or not v.strip() or len(v) > 32768 for v in t
                )
                for t in triples
            ):
                raise ValueError("Supply three nonempty texts per observation")
            rows = list(map(tuple, triples))
            if len(set(rows)) != len(rows):
                raise ValueError("Duplicate teaching triple")
            if not all(verify(*t) is True for t in rows):
                raise ValueError("Unverified operator example")
            self._check(False)
            parts = []
            for name, column in zip(self._names, zip(*rows)):
                unique = list(dict.fromkeys(column))
                if len(unique) > 4096:
                    raise ValueError("Too many texts")
                idx = {v: i for i, v in enumerate(unique)}
                feats = np.vstack(
                    [
                        m.encode(name, unique[j : j + 512])
                        for j in range(0, len(unique), 512)
                    ]
                )
                parts.append(feats[[idx[v] for v in column]])
            state, info = _fit(
                *parts,
                rank=rank,
                ridge=ridge,
                shrink=shrink,
                aligned=aligned,
                refine=refine,
            )
            self._state = state
            return dict(
                info,
                bytes=sum(v.nbytes for v in state.values()),
                digest=_fingerprint(state, self._id),
            )

    def predict(self, left, right):
        """Synthesize the raw outcome vector before consulting any candidate description."""
        with self._m._lock:
            self._check()
            x, z = [self._m.encode(k, [v]) for k, v in zip(self._names, (left, right))]
            return _predict(self._state, x, z)[0]

    def _decide(self, left, right, records, min_gap, native):
        m = self._m
        with m._lock:
            self._check()
            if (
                not isinstance(records, dict)
                or not 2 <= len(records) <= 8
                or any(
                    not isinstance(k, str) or not k.strip() or len(k) > 128
                    for k in records
                )
                or type(min_gap) not in (float, int)
                or not 0 <= min_gap < float("inf")
            ):
                raise ValueError(
                    "Require 2..8 named records and a finite nonnegative gap"
                )
            if native and not m._sites:
                return dict(
                    action="abstain", answer=None, reason="uncalibrated receiver"
                )
            q = self.predict(left, right)[None]
            if np.linalg.norm(q) < 1e-9:
                return dict(action="abstain", answer=None, reason="undefined direction")
            k = m.encode(self._names[-1], list(records.values()))
            if np.unique(k, axis=0).shape[0] != len(k):
                return dict(action="abstain", answer=None, reason="duplicate outcome")
            names = list(records)
            if native:
                trace, _ = _route(m, names, q, k[None])
                token = trace["answers"][0]
                scores = trace["candidate_logits"][0]
            else:
                scores = (k @ (q[0] / np.linalg.norm(q))).tolist()
                token = names[int(np.argmax(scores))]
                trace = dict(cosines=dict(zip(names, scores)))
            order = sorted(scores)
            gap = float(order[-1] - order[-2])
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
                trace=trace,
            )

    def match(self, left, right, records, *, min_gap=0.0):
        """Use direct cosine comparison, allowing multi-token names."""
        return self._decide(left, right, records, min_gap, False)

    def compose(self, left, right, records, *, min_gap=0.0):
        """Write the continuous prediction and outcome keys into calibrated attention sites."""
        return self._decide(left, right, records, min_gap, True)

    def save(self, path):
        """Write a new trusted local file, including a binding to each fitted map."""
        from safetensors.numpy import save

        with self._m._lock:
            self._check()
            tag = _fingerprint(self._state, self._id)
            buf = save(self._state, metadata=dict(identity=_key(self._id), digest=tag))
            with os.fdopen(
                os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
            ) as f:
                f.write(buf)
            return tag

    def load(self, path):
        """Load only after validating the model, ordered skill maps, shapes and checksum."""
        from safetensors import safe_open

        with self._m._lock:
            self._check(False)
            d = self._m._rank
            p = Path(path)
            if not p.is_file() or p.stat().st_size > 1024 * 1024:
                raise ValueError("Invalid operator file size")
            with safe_open(str(p), framework="np") as f:
                weights = {k: _finite(f.get_tensor(k)) for k in f.keys()}
                meta = f.metadata()
            shapes = {k: v.shape for k, v in weights.items()}
            if (
                any(
                    weights.get(key, np.array([])).ndim != 2
                    for key in ("left", "right")
                )
                or shapes.get("aligned") != (1,)
                or weights["aligned"][0] not in (0, 1)
            ):
                raise ValueError("Bad operator metadata")
            a, b = [shapes[k][1] for k in ("left", "right")]
            k = int(weights["aligned"][0])
            expected = dict(
                left=(d, a),
                right=(d, b),
                x0=(d,),
                z0=(d,),
                offset=(d,),
                aligned=(1,),
                w=(2 * d + a * b + k * (2 * d + 1), d),
            )
            if (
                max(a, b) > min(d, 32)
                or (k and self._names[0] != self._names[1])
                or shapes != expected
                or any(v.dtype != np.float64 for v in weights.values())
            ):
                raise ValueError("Invalid operator shape or dtype")
            tag = _fingerprint(weights, self._id)
            if meta != dict(identity=_key(self._id), digest=tag):
                raise ValueError("Wrong model, skill maps or operator")
            self._state = weights
            return tag
