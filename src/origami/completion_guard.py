"""Optional validity rule for this single-token completion task only."""

import re
import numpy as np

EXCLUDED = set(
    "and the but for with are out from over into its that this off after before will".split()
)


def eligible(word, prefix):
    return bool(
        re.fullmatch(" [A-Za-z]{3,}", word)
    ) and word.strip().lower() not in EXCLUDED.union(
        re.findall("[a-z]+", prefix.lower())
    )


def guard(old, replacement, permitted):
    """Keep a valid answer. Call only with a task-guaranteed necessary condition."""
    return np.where(permitted, old, replacement)
