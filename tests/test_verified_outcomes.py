"""Controls for bounded investigation, grading after removal and linkage."""

from itertools import repeat

import numpy as np
import pytest

from origami.evolve import consequence_loss, consequence_profile, find_witness


def _rules(v):
    return len(v), sum(v)


def _independent(v):
    return sum(1 for _ in v), sum(int(x) for x in v)


def search(cases, **changes):
    settings = dict(predict=_rules, verify=_independent, cost=len, budget=3)
    return find_witness(cases, **(settings | changes))


def test_no_peeking_and_cheapest():
    def trials():
        yield (1, 1)
        yield (1, 2, 3)
        yield (1, 2)
        pytest.fail("exhausted trial budget")

    case = search(trials())
    assert case.index == 2 and case.checked == 3
    assert case.cost == 2 and case.outcomes == (2, 3)
    assert case.resolve(3) == 1 and case.resolve(0) is None
    assert case.resolve(np.int32(2)) == 0
    assert search([(3, 4), (3, 9)]).index == 0
    assert search(trials(), budget=1) is None
    assert search([]) is None
    assert search([(1,), (1, 1)]) is None


def test_partial_separation_is_insufficient():
    both = lambda v: [1, 1, 2]
    assert search([(4,)], predict=both, verify=both) is None


@pytest.mark.parametrize("v", [0, -2, True, 2.0, 65537])
def test_bad_budget(v):
    with pytest.raises(ValueError):
        search([(1, 2)], budget=v)


@pytest.mark.parametrize("v", [-1, np.inf, np.nan, True, "1"])
def test_bad_cost(v):
    with pytest.raises(ValueError):
        search([(1, 2)], cost=lambda x: v)


@pytest.mark.parametrize("v", [True, 2.0, "2", 2**31, -1])
def test_outcome_id_rejected(v):
    with pytest.raises(ValueError):
        search([(1, 2)], predict=lambda x: [v, 1])
    with pytest.raises(ValueError):
        search([(1, 2)]).resolve(v)


def test_verification_fails_closed():
    with pytest.raises(ValueError, match="disagree"):
        search([(1, 2)], verify=lambda x: [2, 9])
    with pytest.raises(ValueError):
        search([(1, 2)], predict=lambda x: repeat(1))
    with pytest.raises(ValueError):
        search([(1, 2)], verify=lambda x: [1])
    rules = lambda v: range(len(v))
    with pytest.raises(ValueError, match="count changed"):
        search([(1, 2), (1, 2, 3)], predict=rules, verify=rules)


def test_copied_first_verdict():
    buffer = [1, 2]

    def checker(_):
        buffer[0] = 2
        return buffer

    with pytest.raises(ValueError, match="disagree"):
        search([(1, 2)], predict=lambda _: buffer, verify=checker)


OP = np.array([[[[1, 0], [1, 0]], [[0, 1], [0, 1]]]])
RESULT = np.array([[[0, 2, 0], [2, 0, 0]]])


def assess(**changes):
    case = dict(
        before_actions=OP * 0,
        after_actions=OP,
        before_results=RESULT * 0,
        after_results=RESULT,
        answers=[[0, 1]],
        outcomes=[[1, 0]],
    )
    return consequence_profile(**(case | changes))[0]


def test_requires_execution_and_novelty():
    assert assess().acquired and assess().gained_results == 2
    failed = assess(after_results=RESULT[:, ::-1])
    assert failed.recovered_order and not failed.mastered
    same = assess(before_actions=OP)
    assert same.mastered and not same.missing and not same.acquired
    assert not assess(after_actions=OP * 0).mastered
    tied = RESULT.copy()
    tied[0, 0, 2] = 2
    assert not assess(after_results=tied).mastered
    lost = assess(before_results=RESULT, after_results=tied)
    assert lost.lost_results == 1 and lost.gained_results == 0


def test_preservation_counts_both_directions():
    a = OP.copy()
    b = OP.copy()
    a[:, 0, 0] *= 0
    b[:, 1, 1] *= 0
    row = assess(before_actions=a, after_actions=b)
    assert row.gained_actions == row.lost_actions == 1
    assert row.correct_actions == 3 and not row.acquired


@pytest.mark.parametrize(
    "changes",
    [
        dict(outcomes=[[0, 0]]),
        dict(outcomes=[[3, 0]]),
        dict(outcomes=[[1.0, 0]]),
        dict(answers=[[1, 1]]),
        dict(before_results=RESULT * np.nan),
        dict(before_actions=OP * np.nan),
        dict(after_actions=OP[:, :1]),
        dict(before_results=RESULT[:, :, :2]),
    ],
)
def test_bad_alignment(changes):
    with pytest.raises(ValueError):
        assess(**changes)


@pytest.mark.parametrize("mapping", [[[0, 0]], [[1, 4]], [[-1, 2]], [[2.0, 1]], [1, 0]])
def test_invalid_loss_grid(mapping):
    with pytest.raises(ValueError):
        consequence_loss(np.zeros((1, 2)), np.zeros((1, 4)), mapping, backend="torch")


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_linkage_and_gradients(backend):
    a = [[2.0, 0.0], [0.0, 2.0]]
    y = [[0.0, 2.0, -4.0], [0.0, 2.0, -4.0]]

    def objective(x, z):
        return consequence_loss(x, z, [[0, 1], [0, 1]], backend=backend)

    if backend == "torch":
        torch = pytest.importorskip("torch")
        x = torch.tensor(a, requires_grad=True)
        z = torch.tensor(y, requires_grad=True)
        loss = objective(x, z)
        loss.backward()
        g, h = x.grad, z.grad
    else:
        mx = pytest.importorskip("mlx.core")
        x, z = mx.array(a), mx.array(y)
        loss, (g, h) = mx.value_and_grad(objective, argnums=(0, 1))(x, z)

    assert loss.item() == pytest.approx(np.tanh(1), rel=1e-5)
    assert g[0, 0].item() > 0 and h[0, 0].item() < 0
    assert g[1, 0].item() == 0 and h[0, 2].item() == 0
    assert objective(x - g * 0.1, z - h * 0.1).item() < loss.item()
    assert consequence_loss(x, z, [[1, 0], [0, 1]], backend=backend).item() == 0
