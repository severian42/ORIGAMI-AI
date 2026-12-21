"""Offline, receiver-weighted product quantization. Never replaces a model cache."""

from dataclasses import dataclass
import hashlib
import numpy as np


def _matrix(value, width=None):
    x = np.asarray(value, dtype=np.float64)
    if (
        x.ndim != 2
        or not x.size
        or (width is not None and x.shape[1] != width)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Need a nonempty finite matrix of the expected width")
    return x


def _nearest(x, centers):
    # Bound distance workspace even on long contexts. Preserve first-index ties.
    labels = np.empty(len(x), dtype=np.uint8)
    costs = np.empty(len(x))
    for start in range(0, len(x), 2048):
        rows = x[start : start + 2048]
        d = (rows**2).sum(1)[:, None] + (centers**2).sum(1) - 2 * (rows @ centers.T)
        if not np.isfinite(d).all():
            raise ValueError("Distance overflow")
        labels[start : start + len(rows)] = d.argmin(1)
        costs[start : start + len(rows)] = np.maximum(0, d.min(1))
    return labels, costs


@dataclass(frozen=True)
class PackedCodes:
    rows: int
    codebook_id: str
    payload: bytes


class SalienceQuantizer:
    """Weighted k-means per subspace with optional, best-effort cell repair.

    bits is per subspace index. fit() stores float32 codebooks. Queries used to
    compute salience must be separate from evaluation queries for a transfer test.
    """

    def __init__(
        self, *, bits=3, n_subspaces=2, min_cell_mass=0.0, max_iter=20, seed=0
    ):
        if not all(
            type(v) is int and 1 <= v <= n
            for v, n in ((bits, 8), (n_subspaces, 512), (max_iter, 500))
        ):
            raise ValueError("Use 1–8 bits, 1–512 subspaces and 1–500 iterations")
        if (
            type(seed) is not int
            or seed < 0
            or type(min_cell_mass) not in (int, float)
            or not 0 <= min_cell_mass <= 1 / (1 << bits)
        ):
            raise ValueError("Invalid seed or infeasible minimum cell mass")
        self._bits = bits
        self._parts = n_subspaces
        self.min_cell_mass = min_cell_mass
        self.max_iter = max_iter
        self.seed = seed
        self._books = None

    @property
    def bits(self):
        return self._bits

    @property
    def n_subspaces(self):
        return self._parts

    @property
    def codebook_bytes(self):
        self._require()
        return self._books.nbytes

    def _require(self):
        if self._books is None:
            raise ValueError("Fit codebooks first")

    def _fit(self, x, w, rng):
        k = 1 << self.bits
        n = len(x)
        centers = np.empty((k, x.shape[1]))
        best = np.full(n, np.inf)
        for i in range(k):
            prob = w if not i else best * w
            total = prob.sum()
            centers[i] = x[rng.choice(n, p=prob / total if total else None)]
            best = np.minimum(best, ((x - centers[i]) ** 2).sum(1))
        minimum = int(np.ceil(n * self.min_cell_mass))
        for _ in range(self.max_iter):
            label, cost = _nearest(x, centers)
            if minimum:
                counts = np.bincount(label, minlength=k)
                for c in np.flatnonzero(counts < minimum):
                    available = np.flatnonzero(counts >= 2 * minimum)
                    if not available.size:
                        break
                    error = np.bincount(label, weights=w * cost, minlength=k)
                    donor = available[error[available].argmax()]
                    ids = np.flatnonzero(label == donor)
                    cloud = x[ids] - x[ids].mean(0)
                    far = cloud[(cloud**2).sum(1).argmax()]
                    move = ids[np.argsort(cloud @ far, kind="stable")[len(ids) // 2 :]]
                    label[move] = c
                    counts[c] += len(move)
                    counts[donor] -= len(move)
            proposal = centers.copy()
            for c in range(k):
                mask = label == c
                if mask.any():
                    proposal[c] = np.average(x[mask], weights=w[mask], axis=0)
            if np.array_equal(proposal, centers):
                break
            centers = proposal
        return centers.astype("<f4")

    def fit(self, keys, salience=None):
        x = _matrix(keys)
        n, d = x.shape
        if d % self.n_subspaces or n < 1 << self.bits:
            raise ValueError("Need divisible width and at least one row per centroid")
        if np.max(np.abs(x)) > np.finfo("f").max:
            raise ValueError("Keys exceed float32 range")
        w = np.ones(n) if salience is None else np.asarray(salience, float)
        if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or w.max() <= 0:
            raise ValueError(
                "Use one finite nonnegative weight per row with positive total"
            )
        w = np.maximum(w / w.max(), 1e-12)
        rng = np.random.default_rng(self.seed)
        parts = np.hsplit(x, self.n_subspaces)
        books = np.stack([self._fit(part, w, rng) for part in parts])
        counts = [
            np.bincount(_nearest(part, book.astype(float))[0], minlength=len(book))
            for part, book in zip(parts, books)
        ]
        self._books = books
        self._id = hashlib.sha256(
            str(books.shape).encode() + books.tobytes()
        ).hexdigest()
        self.width = d
        self.min_observed_cell_mass = float(np.min(counts) / n)
        self.mass_target_met = self.min_observed_cell_mass >= self.min_cell_mass
        return self

    def encode(self, keys):
        self._require()
        parts = np.hsplit(_matrix(keys, self.width), self.n_subspaces)
        return np.column_stack(
            [_nearest(x, c.astype(float))[0] for x, c in zip(parts, self._books)]
        )

    def decode(self, codes):
        self._require()
        codes = np.asarray(codes)
        if (
            codes.ndim != 2
            or not codes.size
            or codes.shape[1] != self.n_subspaces
            or codes.dtype.kind not in "iu"
            or codes.min() < 0
            or codes.max() >= 1 << self.bits
        ):
            raise ValueError("Invalid code indices")
        return np.hstack([c[t] for c, t in zip(self._books, codes.T)])

    def pack(self, keys):
        codes = self.encode(keys)
        bits = (codes.reshape(-1, 1) >> np.arange(self.bits, dtype="u1")) & 1
        return PackedCodes(
            len(codes), self._id, np.packbits(bits, bitorder="little").tobytes()
        )

    def _codes(self, packed):
        self._require()
        if (
            not isinstance(packed, PackedCodes)
            or packed.codebook_id != self._id
            or type(packed.rows) is not int
            or packed.rows < 1
            or type(packed.payload) is not bytes
        ):
            raise ValueError("Invalid packet or different codebooks")
        count = packed.rows * self.n_subspaces * self.bits
        if len(packed.payload) != (count + 7) // 8:
            raise ValueError("Wrong payload length")
        bits = np.unpackbits(
            np.frombuffer(packed.payload, dtype="u1"), bitorder="little"
        )
        if bits[count:].any():
            raise ValueError("Nonzero padding")
        codes = (
            bits[:count].reshape(-1, self.bits) << np.arange(self.bits, dtype="u1")
        ).sum(1)
        return codes.reshape(-1, self.n_subspaces).astype(np.uint8)

    def unpack(self, packed):
        return self.decode(self._codes(packed))

    def scores(self, queries, packed):
        """Compute Q K_hat^T by centroid lookup without expanding the keys."""
        codes = self._codes(packed)
        q = _matrix(queries, self.width)
        result = np.zeros((len(q), packed.rows))
        for x, book, indices in zip(
            np.hsplit(q, self.n_subspaces), self._books, codes.T
        ):
            lut = x @ book.T
            result += lut[:, indices]
        return result

    def quantize_dequantize(self, keys):
        return self.decode(self.encode(keys))

    def evaluate_functional_vs_geometric(self, queries, keys, *, values=None):
        self._require()
        q, k = _matrix(queries, self.width), _matrix(keys, self.width)
        v = None if values is None else _matrix(values)
        if v is not None and len(v) != len(k):
            raise ValueError("Keys and values must have the same row count")
        packed = self.pack(k)
        approx = self.unpack(packed)
        errors = variance = mean = out_error = out_norm = 0.0
        count = hits = ties = first = 0
        fractional = other = 0.0

        def attend(scores):
            x = np.exp((scores - scores.max(1, keepdims=True)) / np.sqrt(self.width))
            return (x / x.sum(1, keepdims=True)) @ v

        batch = max(1, 2**19 // len(k))
        for i in range(0, len(q), batch):
            truth = q[i : i + batch] @ k.T
            est = q[i : i + batch] @ approx.T
            if not np.isfinite(truth).all() or not np.isfinite(est).all():
                raise ValueError("Score overflow")
            errors += np.sum((truth - est) ** 2)
            delta = truth.mean() - mean
            variance += truth.var() * truth.size + delta**2 * count * truth.size / (
                count + truth.size
            )
            count += truth.size
            mean += delta * truth.size / count
            winner = truth.argmax(1)
            maxima = est == est.max(1, keepdims=True)
            size = maxima.sum(1)
            credit = maxima[np.arange(len(winner)), winner] / size
            hits += int(np.sum(winner == est.argmax(1)))
            ties += int(np.sum(size > 1))
            first += int(np.sum(winner == 0))
            fractional += float(credit.sum())
            other += float(credit[winner != 0].sum())
            if v is not None:
                out = attend(truth)
                out_error += np.sum((out - attend(est)) ** 2)
                out_norm += np.sum(out**2)
        return dict(
            bits_total=self.bits * self.n_subspaces,
            codebook_bytes=self.codebook_bytes,
            payload_bytes=len(packed.payload),
            min_observed_cell_mass=self.min_observed_cell_mass,
            mass_target_met=self.mass_target_met,
            queries=len(q),
            tied_maxima=ties,
            first_key_share=first / len(q),
            top1_fractional=fractional / len(q),
            other_queries=len(q) - first,
            other_top1_fractional=other / (len(q) - first) if len(q) > first else None,
            functional_top1_retrieval=hits / len(q),
            geometric_dot_r2=float(1 - errors / variance) if variance else None,
            relative_output_error=(
                float(np.sqrt(out_error / out_norm)) if out_norm else None
            ),
        )
