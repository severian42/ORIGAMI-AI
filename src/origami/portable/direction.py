"""Immutable directions learned from paired language, with explicit protected spans."""

from dataclasses import dataclass, field
from pathlib import Path
import hashlib, os, tempfile, json, re, base64
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def projected(pairs, protect):
    """Unit mean of paired directions projected off an observed nuisance subspace."""
    diff = unit(pairs[:, 1]) - unit(pairs[:, 0])
    result = unit(diff).mean(0).astype(np.float64)
    if len(protect):
        changes = unit(protect[:, 1]) - unit(protect[:, 0])
        for i in range(len(result)):
            _, s, b = np.linalg.svd(changes[:, i].astype(float), full_matrices=False)
            basis = b[s > max(1e-6, s[0] * 1e-5)]
            result[i] -= (basis @ result[i]) @ basis
    norms = np.linalg.norm(result, axis=1)
    if (norms < 1e-5).any():
        raise ValueError(
            "Relationship is indistinguishable or conflicts with the protected changes"
        )
    return unit(result).astype("<f4"), tuple(map(float, norms))


@dataclass(frozen=True)
class Transform:
    profile: str
    layers: tuple[int, ...]
    width: int
    payload: bytes = field(repr=False)
    examples: int
    protected: int
    coherence: tuple[float, ...]
    # T1 files predating these counts have unknown multiplicities.
    unique_examples: int | None = None
    unique_protected: int | None = None

    def __post_init__(self):
        if not isinstance(self.profile, str) or not re.fullmatch(
            "[a-f0-9]{64}", self.profile
        ):
            raise ValueError("Invalid profile")
        if (
            type(self.width) != int
            or not 1 <= self.width <= 65536
            or type(self.layers) != tuple
            or len(self.layers) != 3
            or any(type(i) != int or i < 1 for i in self.layers)
            or tuple(sorted(set(self.layers))) != self.layers
        ):
            raise ValueError("Invalid transform shape")
        if (
            type(self.payload) != bytes
            or len(self.payload) != 12 * self.width
            or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5)
        ):
            raise ValueError("Expected three finite unit directions")
        if (
            type(self.coherence) != tuple
            or len(self.coherence) != 3
            or not all(
                type(v) in (int, float) and 0 < v <= 1.00001 for v in self.coherence
            )
            or type(self.examples) != int
            or not 1 <= self.examples <= 64
            or type(self.protected) != int
            or not 0 <= self.protected <= 64
        ):
            raise ValueError("Bad transform metadata")
        for unique, total in (
            (self.unique_examples, self.examples),
            (self.unique_protected, self.protected),
        ):
            if unique is not None and (
                type(unique) is not int or not int(total > 0) <= unique <= total
            ):
                raise ValueError("Invalid distinct pair count")

    @property
    def vectors(self):
        return np.frombuffer(self.payload, dtype="<f4").reshape(3, self.width)

    def require_compatible(self, profile, layers, width):
        """Check the checkpoint and activation interface before reading a vector."""
        if (self.profile, self.layers, self.width) != (profile, layers, width):
            raise ValueError("Transformation belongs to another checkpoint or runtime")
        return self

    def reverse(self):
        from dataclasses import replace

        return replace(self, payload=(-self.vectors).astype("<f4").tobytes())

    def save(self, path):
        """Write once. No prompts, tokenizer files or model parameters."""
        data = dict(vars(self), payload=base64.b64encode(self.payload).decode())
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        blob = b"ORIGAMI-T1\n" + hashlib.sha256(raw).hexdigest().encode() + b"\n" + raw
        p = Path(path)
        fd, name = tempfile.mkstemp(dir=p.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.link(name, p)
        finally:
            Path(name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as f:
            blob = f.read(2**21)
        try:
            version, check, raw = blob.split(b"\n", 2)
            if (
                len(blob) >= 2**21
                or version != b"ORIGAMI-T1"
                or check != hashlib.sha256(raw).hexdigest().encode()
            ):
                raise ValueError
            data = json.loads(raw)
            data["payload"] = base64.b64decode(data["payload"], validate=True)
            for k in ["layers", "coherence"]:
                data[k] = tuple(data[k])
            return cls(**data)
        except (ValueError, TypeError, KeyError, RecursionError, OverflowError) as exc:
            raise ValueError("Invalid transform file") from exc
