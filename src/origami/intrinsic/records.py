"""Immutable, profile-scoped memory for individual graded relationships."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import re
import tempfile

from .continuous import RelationPage


def address(key):
    if (
        not isinstance(key, str)
        or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", key) is None
    ):
        raise ValueError(
            "Use an alphanumeric record name with optional dots, dashes or underscores"
        )
    return key


@dataclass(frozen=True)
class Relation:
    profile: str
    curve: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.profile, str) or not re.fullmatch(
            "[a-f0-9]{64}", self.profile
        ):
            raise ValueError("Invalid profile ID")
        c = self.curve
        if (
            type(c) != tuple
            or len(c) != 16
            or not all(type(x) in (int, float) and 0 <= x <= 1 for x in c)
            or any(a < b for a, b in zip(c, c[1:]))
        ):
            raise ValueError(
                "Expected sixteen non-increasing finite responses in [0,1]"
            )

    @property
    def score(self):
        """Similarity on the reader's 0–9 scale."""
        return 9 * math.fsum(self.curve) / 16

    @classmethod
    def from_page(cls, page, index):
        if (
            not isinstance(page, RelationPage)
            or type(index) != int
            or index not in (0, 1)
        ):
            raise ValueError("Select index 0 or 1 of a RelationPage")
        return cls(page.profile, page.curves[index])


def _encode(rows):
    return json.dumps(
        rows, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


@dataclass(frozen=True)
class RelationMemory:
    """Persistent snapshots. Values are derived data and can still be sensitive."""

    records: tuple[tuple[str, Relation], ...] = ()

    def __post_init__(self):
        if (
            type(self.records) != tuple
            or len(self.records) > 4096
            or any(
                type(r) != tuple or len(r) != 2 or not isinstance(r[1], Relation)
                for r in self.records
            )
        ):
            raise ValueError("Expected at most 4096 immutable records")
        if len({address(k) for k, v in self.records}) != len(self.records):
            raise ValueError("Duplicate address")
        if len({v.profile for k, v in self.records}) > 1:
            raise ValueError("Incompatible profiles")

    def put(self, key, value, *, replace=False):
        rows = dict(self.records)
        if address(key) in rows and not replace:
            raise KeyError(
                "Record exists. Specify replace=True to update this snapshot"
            )
        rows[key] = value
        return RelationMemory(tuple(rows.items()))

    def without(self, key):
        rows = dict(self.records)
        del rows[address(key)]
        return RelationMemory(tuple(rows.items()))

    def get(self, key):
        return dict(self.records).get(address(key))

    def save(self, path, *, replace=False):
        """Install a complete snapshot atomically. Default to refusing replacement."""
        path = Path(path)
        payload = {
            "schema": 1,
            "rows": [(k, r.profile, r.curve) for k, r in self.records],
        }
        raw = _encode(
            dict(payload=payload, sha256=hashlib.sha256(_encode(payload)).hexdigest())
        )
        fd, name = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            if replace:
                os.replace(name, path)
            else:
                os.link(name, path)
        finally:
            Path(name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as f:
            raw = f.read(4194305)
        if len(raw) > 4194304:
            raise ValueError("Oversized memory file")
        try:
            obj = json.loads(raw)
            data = obj["payload"]
            if (
                set(obj) != {"payload", "sha256"}
                or set(data) != {"rows", "schema"}
                or type(data["schema"]) != int
                or data["schema"] != 1
                or type(data["rows"]) != list
                or hashlib.sha256(_encode(data)).hexdigest() != obj["sha256"]
            ):
                raise ValueError("Invalid schema or damaged memory")
            return cls(tuple((k, Relation(p, tuple(c))) for k, p, c in data["rows"]))
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise ValueError("Invalid relation memory file") from exc
