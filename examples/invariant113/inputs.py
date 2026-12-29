"""Reuse the locked first-path receiver and the study's application adapter."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "active112"))
from fit import classifier
from evidence import (
    get,
    check,
    open_study,
    measure,
    MODELS,
    load,
    write,
    file_hash,
    verify_file,
    read_bank,
    predict,
)

__all__ = [
    "get",
    "check",
    "measure",
    "MODELS",
    "load",
    "write",
    "file_hash",
    "verify_file",
    "read_bank",
    "predict",
    "classifier",
    "setup",
    "correct",
]


def setup(root, fresh, name):
    model, make, pool, answers, read, truth, meta = open_study(
        root, fresh, name, reads=2048
    )
    groups = get(fresh, "views")
    check(
        len(groups) == 216
        and [p for v in groups for p in v] == pool
        and all(len(g) == 3 for g in groups)
    )
    return model, make, groups, answers, read, truth, meta


def correct(scores, y):
    return np.sign(scores) == np.asarray(y)
