"""Editable memory with explicit two-source routing and four-symbol calibration.

Support identification assumes the four-symbol sum (bitwise XOR). It is separate
from the neural value receiver. Each probe returns one symbol per query address.
"""

from dataclasses import dataclass
from itertools import combinations
import numpy as np


def symbols(a):
    x = np.asarray(a)
    if x.dtype.kind not in "iu" or np.any(x > 3) or np.any(x < 0):
        raise ValueError("Use integer symbols 0 through 3")
    return x.astype(np.int32)


def probes(width, correct_one=False):
    if width not in (4, 8):
        raise ValueError("Use four or eight registers")
    # Greedy column labels with distinct unordered pair sums.
    labels = np.array([0, 1, 2, 4, 8, 15, 16, 32][:width], np.int32)
    digits = np.array([(labels >> (2 * j)) & 3 for j in range(2 if width == 4 else 3)])
    if not correct_one:
        return digits
    # Two parity coordinates. Any two columns of the parity check are independent over GF(4).
    times = np.array([[0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], np.int32)
    return np.vstack(
        [
            digits,
            np.bitwise_xor.reduce(digits, axis=0),
            np.bitwise_xor.reduce([times[i, x] for i, x in enumerate(digits)], axis=0),
        ]
    )


def signatures(design):
    x = symbols(design)
    if x.ndim != 2 or x.shape[1] not in (4, 8) or not len(x):
        raise ValueError("Invalid probe design")
    pairs = np.array(list(combinations(range(x.shape[1]), 2)))
    return pairs, (x[:, pairs[:, 0]] ^ x[:, pairs[:, 1]]).T


def calibrate(design, responses, errors=0):
    pairs, book = signatures(design)
    y = symbols(responses)
    if y.shape != (len(design), 4) or errors not in (0, 1):
        raise ValueError(
            "Expected a four-address profile per probe and error radius 0 or 1"
        )
    within = (y.T[:, None, :] != book).sum(2) <= errors
    if not np.all(within.sum(1) == 1):
        raise ValueError("Missing or ambiguous response profile")
    return tuple(map(tuple, pairs[within.argmax(1)].tolist()))


def layout(width, routes):
    a = np.asarray(routes)
    if (
        width not in (4, 8)
        or a.shape != (4, 2)
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a >= width).any()
        or (a[:, 0] >= a[:, 1]).any()
    ):
        raise ValueError("Expected four sorted pairs of distinct in-range registers")
    return np.array(
        [list(pair) + [i for i in range(width) if i not in pair][:2] for pair in a],
        np.int32,
    )


@dataclass(frozen=True)
class Page:
    values: tuple
    routes: tuple

    def __post_init__(self):
        x = symbols(self.values)
        if x.ndim != 1:
            raise ValueError("One page at a time")
        a = layout(len(x), self.routes)
        object.__setattr__(self, "values", tuple(x.tolist()))
        object.__setattr__(self, "routes", tuple(map(tuple, a[:, :2].tolist())))

    @classmethod
    def measure(cls, values, query, *, correct_one=False):
        design = probes(len(values), correct_one)
        return cls(
            values,
            calibrate(
                design, [query(tuple(row.tolist())) for row in design], int(correct_one)
            ),
        )

    def replace(self, i, value):
        if type(i) != int or not 0 <= i < len(self.values):
            raise IndexError(i)
        return Page(self.values[:i] + (value,) + self.values[i + 1 :], self.routes)

    def operands(self, q):
        if type(q) != int or not 0 <= q < 4:
            raise IndexError(q)
        return tuple(self.values[i] for i in self.routes[q])

    def read(self, q):
        a, b = self.operands(q)
        return a ^ b


def follow(pages, start):
    trace = []
    for page in pages:
        start = page.read(start)
        trace.append(start)
    return trace
