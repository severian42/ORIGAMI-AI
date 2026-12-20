import numpy as np
from origami.sequential_inquiry import identity, revise, solve, second_request
from origami.language_memory import match


def boards():
    docs = np.arange(24).reshape(1, 4, 6)
    return dict(
        docs=docs,
        score=np.zeros((1, 4, 4)),
        p=np.full((1, 4, 4), 0.25),
        u=np.full((1, 4, 4), 0.25),
        old=np.arange(4)[None] + 30,
        route=np.zeros((1, 4, 4, 2)),
    )


def test_reconstruct_inverse_of_revealed_exchange():
    ob = boards()
    j = np.array([0])
    packet = dict(valid=np.array([True]), docs=ob["docs"][:, 2])
    dest, swap = identity(ob["docs"], packet, j)
    assert swap.item() and dest.item() == 2
    link = dict(mean=0, scale=1, weight=np.ones(1), offset=0)
    f = dict(valid=packet["valid"], swap=swap, dest=dest, features=np.array([[3.0]]))
    mp, change = revise(ob, j, j, f, link)
    assert mp.tolist() == [[2, 1, 0, 3]]
    assert change[0, 0, 2] > 0.60 and change[0, 1, 2] < 0
    np.testing.assert_allclose(change.sum(1), 0, atol=1e-12)
    np.testing.assert_allclose(change.sum(2), 0, atol=1e-12)
    np.testing.assert_allclose(match(ob["score"]), ob["p"])


def test_retry_requires_feedback_and_protects_first_answer():
    ob = boards()
    ob["route"][0, 0, 0, 0] = 0.9
    ob["route"][0, 0, 2, 0] = 0.8
    ob["route"][0, 1, 1, 0] = 0.6
    link = dict(mean=0, scale=1, weight=np.zeros(1), offset=0)
    config = dict(blend=0, plan="map", weight=0, penalty=1, retry=0.025, verify="gate")

    def run(ok):
        calls = []

        def receive(row, col):
            calls.append((row.item(), col.item()))
            valid = ok or len(calls) == 2
            return dict(
                valid=np.array([valid]),
                features=np.zeros((1, 1)),
                swap=np.array([False]),
                dest=col,
                pointer=np.array([55]),
                gain=np.array([0.5]),
                harm=np.array([0.0]),
            )

        return solve(ob, dict(link=link), config, scored=receive), calls

    repaired, seq = run(False)
    assert seq == [(0, 0), (0, 2)] and repaired["answer"].tolist() == [[55, 31, 32, 33]]
    kept, seq = run(True)
    assert seq == [(0, 0), (1, 1)] and kept["answer"].tolist() == [[55, 55, 32, 33]]
    config["plan"] = "static"
    assert run(True)[1] == run(False)[1]


def test_misdirected_preview_changes_second_slot():
    obs = boards()
    s = np.zeros((1, 4, 4))
    s[0, 2, 0] = 1
    first = dict(
        valid=np.array([True]),
        swap=np.array([True]),
        dest=np.array([2]),
        features=np.zeros((1, 1)),
    )
    link = dict(mean=0, scale=1, weight=np.zeros(1), offset=0)
    cfg = dict(plan="map", weight=0, retry=0.0)
    q = second_request(
        obs, cfg, first, np.array([0]), np.array([0]), s, np.zeros(1), link
    )
    assert (q[0].item(), q[1].item()) == (2, 2)
