import inspect
import numpy as np
import pytest
from origami.inquiry.distributed_support import relevance, score
from origami.inquiry.distributed_synthesis import tokenize
from origami.inquiry.distributed_reader import (
    DistributedMemory,
    priority,
    DistributedReader,
)


def problem():
    rng = np.random.default_rng(1051)
    E = rng.normal(size=(3, 8, 16))
    E /= np.linalg.norm(E, axis=-1, keepdims=True)
    H = E[:, 2].copy()
    H[1] = 0
    return E, H, rng.random((3, 3, 8)), rng.random((3, 3, 8)), np.eye(3)


def test_no_options_at_construction():
    assert list(inspect.signature(DistributedMemory.ask).parameters) == [
        "self",
        "question",
        "proposal",
    ]
    assert (
        inspect.signature(DistributedReader.compile).parameters["method"].default
        == "copy"
    )


def test_rank_permutation():
    E, H, A, B, r = problem()
    p = [5, 0, 3, 7, 1, 2, 4, 6]
    order = p + [8]
    x, u = relevance(E, H, A, B, r)
    y, v = relevance(E[:, p], H, A[:, :, p], B[:, :, p], r)
    assert np.array_equal(u[:, order], v)
    for method in x:
        assert x[method].shape == (3, 9, 35)
        np.testing.assert_allclose(x[method][:, order], y[method], atol=2e-6)
    med = priority({}, E, H, A, B, r, "medoid")
    other = priority({}, E[:, p], H, A[:, :, p], B[:, :, p], r, "medoid")
    np.testing.assert_allclose(med[:, order], other)


def test_missing_proposal_mask():
    E, H, A, B, r = problem()
    x, u = relevance(E, H, A, B, r)
    assert u[:, 8].tolist() == [True, False, True]
    par = dict(mu=0, sd=1, w1=np.zeros((35, 32)), w2=np.ones((32, 1)), b1=0, b2=0)
    z = score(x["orig"], u, par)
    assert z[1, 8] == -1e4 and z[0, 8] == 0
    assert (priority({}, E, H, A, B, r, "medoid")[:, 8] == -1e4).all()


def test_message_contract():
    class T:
        def encode(self, text, add_special_tokens):
            return type("Token", (), {"ids": [5] * len(text.split())})

    for msg in ["a " * 15, " ", "<|im_end|>"]:
        with pytest.raises(ValueError):
            tokenize(T(), [["text"] * 8 + [msg]])
    ids, lens = tokenize(T(), [["one word"] * 8 + [None]])
    assert ids.shape == (1, 9, 14) and lens[0, -1] == 0 and lens[0, 0] == 2
