"""Executable counterexamples and labelled single-token decoder checks."""

import json
import numpy as np
import pytest
from origami import RelationCase, SemanticEquivalence
from origami.evolve.semantic_reader import (
    partition,
    banks,
    Measurements,
    pair_features,
    fit_policy,
    evaluate,
    DEFAULT,
)


def test_names_are_bound_once_and_collision_checked():
    c = RelationCase("Jo met Joan", "Joan met Jo", "Jo", "Joan")
    assert c.render(("Alice", "Bob")) == [
        ("Alice met Bob", "Bob met Alice"),
        ("Alice met Bob", "Alice met Bob"),
        ("Bob met Alice", "Bob met Alice"),
        ("Bob met Alice", "Alice met Bob"),
    ]
    for a, b, x, y in [
        ("A A B", "A B", "A", "B"),
        ("A B", "AA B", "A", "B"),
        ("Alice A B", "A B", "A", "B"),
        ("A B", "B A", "A", "a"),
        ("New York", "New York", "New York", "York"),
    ]:
        with pytest.raises(ValueError):
            RelationCase(a, b, x, y).render(("Alice", "Bob"))


def test_signed_component_removes_both_main_effects():
    rng = np.random.default_rng(6553)
    k = rng.normal(size=(7, 4, 8, 4))
    g, d = partition(k)
    for p, s in [([1, 0, 3, 2], -1), ([2, 3, 0, 1], -1), ([3, 2, 1, 0], 1)]:
        go, do = partition(k[:, p])
        np.testing.assert_allclose(go, g, atol=1e-12)
        np.testing.assert_allclose(do, d * s, atol=1e-12)
    x = rng.normal(size=(7, 2, 1, 8, 4)) + rng.normal(size=(7, 1, 2, 8, 4))
    np.testing.assert_allclose(partition(x.reshape(k.shape))[1], 0.0, atol=1e-12)


def test_reader_predictions_are_equivariant():
    rng = np.random.default_rng(651)

    def random_view(n):
        rows = [
            (
                "Alice " + str(i) + " Bob",
                ("Bob " + str(i) + " Alice") if i % 2 else ("Alice " + str(i) + " Bob"),
            )
            for i in range(n * 4)
        ]
        keys, lex, order = pair_features(rows)
        return Measurements(
            keys,
            lex,
            tuple(rng.normal(size=(n, 4, 7)) for _ in range(4)),
            rng.normal(size=(n, 4, 3)),
            order,
        )

    x, y = random_view(12), random_view(6)
    p = [1, 0, 3, 2]
    z = Measurements(
        tuple(y.keys[i + j] for i in range(0, 24, 4) for j in p),
        y.surface[:, p],
        tuple(h[:, p] for h in y.hidden),
        y.responses[:, p],
        -y.order,
    )
    bx, by, bz = banks(x, x), banks(y, x), banks(z, x)
    for name in DEFAULT:
        for (a, b), (g, d) in zip(by[name], bz[name]):
            np.testing.assert_allclose(a, g, atol=1e-7)
            np.testing.assert_allclose(b, -d, atol=1e-7)
    q = fit_policy(bx, by, np.tile(np.arange(3), 4), np.tile(np.arange(3), 2), DEFAULT)
    a, b = evaluate(q, by, DEFAULT)
    g, d = evaluate(q, bz, DEFAULT)
    np.testing.assert_allclose(a, g, atol=1e-6)
    np.testing.assert_allclose(b, -d, atol=1e-6)


def test_real_decoder_and_transaction(tmp_path):
    from test_generative import tiny

    model = tiny(tmp_path)

    def open_reader():
        return SemanticEquivalence(
            model,
            backend="hf",
            device="cpu",
            anchors=("red", "blue"),
            answers=("answer", "more"),
        )

    def sample(j):
        return [
            (
                RelationCase(f"M {i} N", f"N {i+1} M", "M", "N"),
                ("same", "reversed", "other")[i % 3],
            )
            for i in range(j, j + 6)
        ]

    teach = sample(0)
    val = sample(10)
    query = [RelationCase("M 29 N", s, "M", "N") for s in ("M 28 N", "N 28 M")]
    with open_reader() as reader:
        with pytest.raises(RuntimeError):
            reader.predict(query)
        with pytest.raises(ValueError):
            reader.fit(teach, calibrate=teach)
        with pytest.raises(ValueError):
            reader.fit(teach, calibrate=val[:1])
        assert reader.align_values(("red", "blue"), ("blue", "red")) == "reversed"
        assert reader.align_values(("red", "red"), ("blue", "red")) == "review"
        assert reader.align_values(("red", "blue"), ("red", "blue")) == "same"
        with pytest.raises(ValueError):
            reader.align_values(("red", "green"), ("blue", ""))
        reader.fit(teach, calibrate=val)
        assert reader.report["teach"] == 6
        first = reader.predict(query, trace=True)
        assert len(first[0]["interaction"]) == 3
        assert reader.predict(query, isolated=False) == reader.predict(query)
        assert (
            reader.compare("M 29 N", "M 28 N", first="M", second="N")
            == first[0]["label"]
        )
        assert first[0]["scope"] == pytest.approx(first[1]["scope"], abs=1e-5)
        assert first[0]["direction"] == pytest.approx(-first[1]["direction"], abs=1e-5)
        assert len(first[0]["responses"]) == 4
        path = reader.save(tmp_path / "private.json")
        assert not path.stat().st_mode & 0o077
        with pytest.raises(FileExistsError):
            reader.save(path)
        with pytest.raises(ValueError):
            reader.predict(query, min_margin=float("nan"))
        with pytest.raises(ValueError):
            reader.fit(val, calibrate=val)
        assert reader.predict(query, trace=True) == first
        reader.fit(val, calibrate=teach)
        reader.rollback()
        assert reader.predict(query, trace=True) == first
    with open_reader() as reader:
        reader.restore(path)
        assert reader.predict(query, trace=True) == first
        edited = json.loads(path.read_text())
        edited["data"]["teach"][0][1] = "other"
        path.write_text(json.dumps(edited))
        with pytest.raises(ValueError):
            reader.restore(path)
        assert reader.predict(query, trace=True) == first
        reader.rollback()
        with pytest.raises(RuntimeError):
            reader.predict(query)
