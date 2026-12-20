import numpy as np
import pytest
from origami.semantic import (
    pair_bank,
    gram,
    demonstration_bank,
    exemplars,
    top,
    combine,
)


def example():
    r = dict(
        question="The parcel is missing",
        choices=["p", "q", "r"],
        examples=[
            "lost parcel",
            "missing package",
            "replace card",
            "renew card",
            "coffee",
            "tea",
        ],
        labels=[0, 0, 1, 1, 2, 2],
    )
    return r, np.eye(3)[[0, 0, 0, 1, 1, 2, 2]]


def test_label_equivariance():
    r, x = example()
    a = demonstration_bank(r, x)
    b = demonstration_bank(dict(r, labels=[(i + 1) % 3 for i in r["labels"]]), x)
    for k, (v, d) in a.items():
        assert v.argmax() == 0
        np.testing.assert_allclose(np.roll(v, 1), b[k][0], atol=1.0e-8)
        assert exemplars(r, a, k)[0] in [0, 1]


def test_rotation_invariance():
    r, x = example()
    Q = np.linalg.qr(np.random.default_rng(24).normal(size=(3, 3)))[0]
    for k, (v, d) in demonstration_bank(r, x).items():
        w, e = demonstration_bank(r, x @ Q)[k]
        np.testing.assert_allclose(v, w, atol=1.0e-8)
        np.testing.assert_allclose(d, e, atol=1.0e-8)


def test_bad_demo():
    r, x = example()
    with pytest.raises(ValueError):
        demonstration_bank(dict(r, labels=[0] * 6), x)
    with pytest.raises(ValueError):
        gram(x * 0, 6)
    with pytest.raises(ValueError):
        combine([1, 0], [0, 1], 1.8)


def test_answer_blind():
    r = dict(
        question="Which city is the library in?",
        docs=[
            dict(
                title="Library" if i == 0 else str(i),
                sentences=["Library is in Vancouver." if i == 0 else "A park."],
            )
            for i in range(10)
        ],
    )
    x = np.random.default_rng(0).normal(size=(11, 32))
    a = pair_bank(r, x)
    for v, w in zip(a, pair_bank(dict(r, answer="F", choices=["one", "two"]), x)):
        np.testing.assert_array_equal(v, w)
    assert top(a[3])[0] == 0 and np.isfinite(a[2]).all()


def test_redundancy():
    r = dict(question="name", docs=[dict(title="", sentences=["same"])] * 10)
    assert all(np.isfinite(v).all() for v in pair_bank(r, np.ones((11, 3))))
    assert combine([1, 2], [2, 1], 0).argmax() == 1


def test_api_route():
    from origami.semantic_workflow import SemanticWorkflow

    r, x = example()
    flow = SemanticWorkflow(lambda t: x)
    examples = list(zip(r["examples"], r["labels"]))
    assert flow.route("parcel", examples, r["choices"])["answer"] == "p"
    assert (
        flow.route("parcel", examples, r["choices"], method="within0.1")["answer"]
        == "p"
    )
    with pytest.raises(ValueError):
        flow.route("parcel", examples, r["choices"], weight=0.25)


def test_teaching():
    from itertools import product
    from origami.event_geometry import infer_rules, recover, separate, consensus

    actors = "ABC"
    pairs = ["AB", "BC", "AC"]

    def source(edges, dest):
        v = {a: a for a in actors}
        for a, b in edges:
            v[a], v[b] = v[b], v[a]
        return v[dest]

    data = [(e, d, source(e, d)) for e in product(pairs, repeat=3) for d in actors]
    candidates, _ = infer_rules(data)
    assert len(candidates) == 2
    edges, target = separate(candidates, actors)
    assert len(edges) == 2 and consensus(edges, target, candidates) is None
    rules, _ = infer_rules(data + [(edges, target, source(edges, target))])
    assert len(rules) == 1 and separate(rules, actors) is None
    assert recover(["AB", "AD", "DE"], "E", rules[0])[0] == "B"
