from itertools import combinations, product
import numpy as np
import pytest
from origami.inquiry.protected import Page, follow, probes, signatures, calibrate


@pytest.mark.parametrize("n", [4, 8])
@pytest.mark.parametrize("robust", [False, True])
def test_probe(n, robust):
    x = probes(n, robust)
    p, book = signatures(x)
    assert 4 ** (len(x) - 1 - 2 * robust) < len(p)
    assert min((a != b).sum() for a, b in combinations(book, 2)) == 1 + 2 * robust
    for pair, y in zip(p, book):
        for j, d in product(range(len(x)), range(4 if robust else 1)):
            z = y.copy()
            z[j] ^= d
            assert (
                calibrate(x, np.tile(z[:, None], (1, 4)), int(robust))
                == (tuple(pair),) * 4
            )


def test_commit():
    def query(x):
        return [x[i] ^ x[7] for i in range(4)]

    a = Page.measure(range_values := [0, 1, 2, 3, 1, 2, 3, 0], query)
    range_values[0] = 1
    b = a.replace(0, 3)
    assert follow([a, b, a], 0) == [0, 3, 3]
    assert b.replace(0, 0) == a
    assert all(a.read(i) == b.read(i) for i in range(1, 4))
    with pytest.raises(ValueError):
        b.replace(0, 4)
    with pytest.raises(IndexError):
        a.read(-1)
    with pytest.raises(ValueError):
        calibrate(np.zeros((1, 4), int), np.zeros((1, 4), int))
    with pytest.raises(ValueError):
        Page([0, 1, 2, 3], [(2, 2)] * 4)


from origami.inquiry.edit_certificate import UncertainPage, certify


def test_change_certificate():
    a = (0, 1, 2, 3)
    hidden = UncertainPage.infer(a, a, [], [])
    assert certify([hidden], 0).verdict == "safe"
    assert len(certify([hidden], 0).possible) > 1
    assert certify([hidden], 0, coupled=False).verdict == "unknown"
    b = (1, 1, 2, 3)
    assert certify([UncertainPage.infer(a, b, [], [])], 0).verdict == "unknown"
    known = UncertainPage.infer(a, b, [[1, 0, 0, 0]], [[1] * 4])
    assert certify([known], 0).verdict == "changes"
    assert certify([known, hidden], 0).verdict == "unknown"
    with pytest.raises(ValueError):
        UncertainPage.infer(a, b, [[0] * 4], [[1] * 4])


def test_membership_screen():
    from origami.inquiry.edit_certificate import screen_edit

    def query(x):
        return [x[i] ^ x[7] for i in range(4)]

    page = Page.measure([3, 2, 1, 0, 0, 0, 0, 0], query)
    assert screen_edit([], 8, 0, query) == ("unknown", "safe", "safe", "safe")
    assert screen_edit([page], 8, 0, query) == ("safe", "safe", "safe", "unknown")
    assert screen_edit([page], 8, 7, query) == ("unknown",) * 4
    with pytest.raises(ValueError):
        screen_edit([], 8, 0, lambda x: [2, 2, 2, 2])
