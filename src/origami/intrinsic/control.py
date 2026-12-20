"""A bounded, inspectable policy for structured comparisons."""

from dataclasses import dataclass
import math
from time import perf_counter

from .records import address, RelationMemory


@dataclass(frozen=True)
class Question:
    left: str
    right: str | int

    def __post_init__(self):
        address(self.left)
        if type(self.right) == str:
            address(self.right)
            if self.left == self.right:
                raise ValueError("A comparison requires two distinct records")
        elif type(self.right) != int or not 1 <= self.right <= 8:
            raise ValueError(
                "Compare against a record or an integer cutoff from 1 to 8"
            )

    @property
    def keys(self):
        return (self.left, self.right) if type(self.right) == str else (self.left,)

    @property
    def prompts(self):
        rhs = "B" if len(self.keys) == 2 else self.right
        return f"Is A greater than {rhs}?", f"Is A less than {rhs}?"


@dataclass(frozen=True)
class Budget:
    """Limits apply to one decision. Each attempt uses two emissions."""

    attempts: int = 3
    min_gap: float = 0.5
    min_margin: float = 1.0
    check_text: bool = True

    def __post_init__(self):
        if (
            type(self.attempts) != int
            or not 0 <= self.attempts <= 3
            or type(self.check_text) != bool
        ):
            raise ValueError("Expected 0–3 attempts and a Boolean check_text flag")
        for x in (self.min_gap, self.min_margin):
            if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
                raise ValueError("Expected nonnegative finite thresholds")


@dataclass(frozen=True)
class Attempt:
    mode: str
    words: tuple[str, str]
    margins: tuple[float, float]
    reason: str


@dataclass(frozen=True)
class Decision:
    action: str
    answer: str | None
    reason: str
    trace: tuple[Attempt, ...]
    addresses: tuple[str, ...]
    work: dict
    seconds: float


def evaluate(words, margins, minimum, expected):
    if len(words) != 2 or len(margins) != 2:
        raise ValueError("A paired read is required")
    if any(w not in ("Yes", "No") for w in words):
        return "invalid_token"
    if words[0] == words[1]:
        return "contradiction"
    if not all(
        math.isfinite(x) and x != 0 and abs(x) >= minimum and (x > 0) == (w == "Yes")
        for w, x in zip(words, margins)
    ):
        return "weak_read"
    if words[0] != expected:
        return "score_conflict"
    return "consistent"


def decide(book, question, profile, budget, read):
    """Check the receiver against the stored score, never substitute the arithmetic answer."""
    if (
        not isinstance(book, RelationMemory)
        or not isinstance(question, Question)
        or not isinstance(budget, Budget)
    ):
        raise TypeError("Expected RelationMemory, Question and Budget")
    t = perf_counter()
    trace = []
    work = dict(encoder=0, reader=0, suffix=0, emissions=0)

    def finish(action, reason, answer=None):
        return Decision(
            action,
            answer,
            reason,
            tuple(trace),
            question.keys,
            work.copy(),
            perf_counter() - t,
        )

    rows = tuple(book.get(k) for k in question.keys)
    if any(r is None for r in rows):
        return finish("need_evidence", "missing_record")
    if any(r.profile != profile for r in rows):
        raise ValueError("Checkpoint profile mismatch")
    values = tuple(r.score for r in rows)
    gap = values[0] - (values[1] if len(rows) == 2 else question.right)
    if abs(gap) <= max(1e-9, budget.min_gap):
        return finish("need_evidence", "ambiguous_score")
    expected = "Yes" if gap > 0 else "No"
    modes = ["mixed", "local"] if len(rows) == 2 else ["local", "mixed"]
    if budget.check_text:
        modes.insert(0, "text")
    for mode in modes[: budget.attempts]:
        result = read(values, question.prompts, mode)
        if result.work["emissions"] != 2:
            raise RuntimeError("Reader violated the paired read budget")
        for k in work:
            work[k] += result.work[k]
        words = tuple(w.strip().capitalize() for w in result.words)
        reason = evaluate(words, result.margins, budget.min_margin, expected)
        trace.append(Attempt(mode, words, result.margins, reason))
        if reason == "consistent":
            action = (
                "preserve"
                if mode == "text"
                else ("retry" if mode == modes[-1] else "reconstruct")
            )
            return finish(action, reason, words[0])
    return finish(
        "abstain", "budget_exhausted" if len(trace) < len(modes) else "unverified"
    )
