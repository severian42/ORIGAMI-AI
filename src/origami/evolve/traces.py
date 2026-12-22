"""Verification, trace screening and sampling. No execution of generated code."""

import re
from collections import Counter
from decimal import Decimal
import numpy as np


_NUMBER = re.compile(r"^[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?$")


def numeric_answer(text):
    """Parse one explicit final answer or an entire numeric response. No last-number guess."""
    if not isinstance(text, str) or not text.strip() or len(text) > 32768:
        return None
    lines = text.strip().splitlines()
    marker = re.compile(r"^(?:####\s*|(?:final )?answer:\s*|\\boxed\{)", re.I)
    if len(lines) > 1 and not marker.match(lines[-1].strip()):
        return None
    if any(marker.match(x.strip()) for x in lines[:-1]):
        return None
    v = lines[-1].strip()
    if v.lower().startswith("\\boxed{") and not v.endswith("}"):
        return None
    if v.lower().startswith("\\boxed{"):
        v = v[:-1]
    v = marker.sub("", v)
    if len(v) > 96 or not _NUMBER.fullmatch(v):
        return None
    return Decimal(v.replace(",", ""))


def repeated(text):
    words = text.lower().split()
    if not words or len(text) > 32768 or re.search(r"(.)\1{10}", text):
        return True
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if len(lines) >= 4 and max(Counter(lines).values()) > len(lines) / 2:
        return True
    if len(words) < 10:
        return False
    return (
        len(set(zip(words, words[1:], words[2:]))) / (len(words) - 2) < 0.55
        or len(set(words)) / len(words) < 0.28
        or max(Counter(words).values()) / len(words) > 0.32
    )


def unit(h):
    x = np.asarray(h, dtype=float)
    if not np.isfinite(x).all():
        raise FloatingPointError("Invalid trace")
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class Prism:
    """Fit on reference completions, calibrate residuals on different examples."""

    def __init__(self, hidden, seed):
        h = unit(hidden)
        if h.ndim != 2 or len(h) < 12:
            raise ValueError("Use at least 12 calibration examples")
        h = h[np.random.default_rng(seed).permutation(len(h))]
        fit, cal = np.split(h, [len(h) * 2 // 3])
        self.center = fit.mean(0)
        _, _, v = np.linalg.svd(fit - self.center, full_matrices=False)
        self.basis = v[: min(12, len(fit) // 2)]
        errors = self.error(cal)
        self.mean = errors.mean()
        self.std = max(0.001, errors.std())

    def error(self, x):
        h = unit(x) - self.center
        return np.linalg.norm(h - (h @ self.basis.T) @ self.basis, axis=-1)

    def score(self, x):
        return (self.error(x) - self.mean) / self.std
