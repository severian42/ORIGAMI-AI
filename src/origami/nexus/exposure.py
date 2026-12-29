"""Private, monotone exposure history, independent of reversible model events."""

from functools import wraps
from .experience import digest, key


def identities(rows):
    return {key(g["group"]) for g in rows} | {
        key(c["prompt"]) for g in rows for c in g["cases"]
    }


def exclusive(method):
    """Prevent callbacks from rewinding or checkpointing a partial operation."""

    @wraps(method)
    def locked(self, *args, **kwargs):
        if self._reviewing:
            raise ValueError("Review in progress")
        self._reviewing = True
        try:
            return method(self, *args, **kwargs)
        finally:
            self._reviewing = False

    return locked


class Exposure:
    """A transaction binds normalized identities to the revision that saw them.

    An explicit checkpoint persists this history. A trusted pin is still required.
    Successful events can be replayed, but failed work must never be replayed just
    to reconstruct which identities it consumed.
    """

    def __init__(self):
        self.keys = set()
        self.entries = []
        self.complete = True

    def record(self, operation, revision, keys):
        if not keys or not self.keys.isdisjoint(keys):
            raise ValueError("Evidence overlaps previously exposed data")
        entry = dict(operation=operation, revision=revision, keys=sorted(keys))
        previous = self.entries[-1]["id"] if self.entries else None
        entry["id"] = digest([previous, entry])
        self.entries.append(entry)
        self.keys.update(keys)

    def export(self):
        return dict(entries=self.entries, complete=self.complete)

    @classmethod
    def restore(cls, data, replayed):
        """Reconcile live event identities with the journal's full exposure set."""
        reserved = data.get("reserved", [])
        if not isinstance(reserved, list) or not all(_valid(k) for k in reserved):
            raise ValueError("Invalid reserved evidence")
        if reserved != sorted(set(reserved) - replayed.keys):
            raise ValueError("Inconsistent reserved evidence")
        if "exposure" not in data:
            # Earlier journals omitted undone ordinary lessons. Never upgrade
            # their provenance by resaving them in a newer process.
            if reserved:
                replayed.record("legacy", None, set(reserved))
            replayed.complete = False
            return replayed
        saved = data["exposure"]
        log = cls()
        if (
            not isinstance(saved, dict)
            or type(saved.get("complete")) is not bool
            or not isinstance(saved.get("entries"), list)
        ):
            raise ValueError("Invalid exposure history")
        log.complete = saved["complete"]
        for entry in saved["entries"]:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("operation"), str)
                or "revision" not in entry
                or (entry["revision"] is not None and not _valid(entry["revision"]))
                or not isinstance(entry.get("keys"), list)
                or not all(_valid(k) for k in entry["keys"])
            ):
                raise ValueError("Invalid exposure entry")
            log.record(entry["operation"], entry["revision"], set(entry["keys"]))
            if entry != log.entries[-1]:
                raise ValueError("Inconsistent exposure entry")
        if log.keys != replayed.keys | set(reserved):
            raise ValueError("Exposure history differs from replay")
        return log


def _valid(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )
