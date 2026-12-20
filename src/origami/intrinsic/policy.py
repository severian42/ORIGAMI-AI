"""Scope, operational feedback and lifecycle of addressable evidence."""

from dataclasses import dataclass
from .native import Desk


@dataclass(frozen=True)
class Evidence:
    """Persistent value semantics. Only explicitly addressed records can enter a frame."""

    records: tuple[tuple[str, Desk], ...] = ()

    def __post_init__(self):
        if type(self.records) != tuple or any(
            type(item) != tuple or len(item) != 2 for item in self.records
        ):
            raise TypeError("Use immutable records")
        if len(dict(self.records)) != len(self.records):
            raise ValueError("Duplicate address")
        for k, v in self.records:
            if (
                not isinstance(k, str)
                or not k.strip()
                or not isinstance(v, Desk)
                or not all(isinstance(s, str) for s in v.texts())
            ):
                raise ValueError("Each address requires a desk with three strings")

    def put(self, address, desk):
        items = dict(self.records)
        items[address] = desk
        return Evidence(tuple(items.items()))

    def without(self, address):
        items = dict(self.records)
        del items[address]
        return Evidence(tuple(items.items()))

    def resolve(self, key):
        if isinstance(key, Desk):
            return key
        if not isinstance(key, str):
            raise TypeError("Supply a Desk or an evidence address")
        return dict(self.records).get(key)


@dataclass(frozen=True)
class Observation:
    path: str
    form: int
    words: tuple[str, str]
    margins: tuple[float, float]

    @property
    def consistent(self):
        return tuple(t.strip().casefold() for t in self.words) in (
            ("yes", "no"),
            ("no", "yes"),
        )

    @property
    def reliable_form(self):
        return (
            self.consistent
            and min(map(abs, self.margins)) >= 1.0
            and all(
                (x > 0) == (t.strip().casefold() == "yes")
                for t, x in zip(self.words, self.margins)
            )
        )


@dataclass(frozen=True)
class Response:
    answer: str | None
    action: str
    trace: tuple[Observation, ...]
    projections: tuple[float, ...]
    work: dict
    seconds: float
    retrieved: tuple[str, ...]
