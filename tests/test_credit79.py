"""Credit assignment on nonmonotone profiles, isolated serving and durable receipts."""

from itertools import product
import hashlib, json
import numpy as np
import pytest
from origami import CreditPolicy, repair_credit
from origami.evolve.credit79 import _minimal, _run

KEYS = ("head", "probe", "asset")


def model(receiver="local"):
    return CreditPolicy(KEYS, features=["a", "b"], receiver=receiver)


def test_exhaustive_minimality():
    rows = list(product([False, True], repeat=8))
    least = _minimal(np.array(rows))
    for row, mask in zip(rows, least):
        d = repair_credit(KEYS, row)
        paths = [
            frozenset(k for j, k in enumerate(KEYS) if i & (1 << j))
            for i, z in enumerate(row)
            if z
        ]
        expect = {x for x in paths if not any(y < x for y in paths)}
        assert set(map(frozenset, d.alternatives)) == expect
        assert set(d.necessary) == (
            set.intersection(*(set(t) for t in paths)) if paths else set()
        )
        assert sum(mask) == len(expect)
        assert d.status == (
            "preserve"
            if row[0]
            else (
                "unresolved"
                if not paths
                else (
                    "ambiguous"
                    if len(expect) > 1
                    else "joint" if len(next(iter(expect))) > 1 else "single"
                )
            )
        )


def test_nonmonotone():
    d = repair_credit(KEYS, [False, True, False, False, False, False, False, True])
    assert d.alternatives == (("head",),)
    assert (("head",), "asset") in d.reversals
    assert repair_credit(KEYS, [True, None] + [False] * 6).status == "incomplete"


@pytest.mark.parametrize("names", [(), ["a", "A"], list("abcdef"), [" b"]])
def test_names(names):
    with pytest.raises(ValueError):
        repair_credit(names, [])


@pytest.mark.parametrize("values", [[True], (0, 1), [None, 1.0]])
def test_truth(values):
    with pytest.raises(ValueError):
        repair_credit(["x"], values)


def fake(monkeypatch, choice):
    p = model()
    monkeypatch.setattr(p, "predict", lambda x: [choice])
    return p


@pytest.mark.parametrize(
    "verdict,expected",
    [(True, "preserve"), (False, "repair"), (None, "investigate"), (1, "investigate")],
)
def test_bound(monkeypatch, verdict, expected):
    calls = []

    def test(change):
        calls.append(change)
        return len(calls)

    r = fake(monkeypatch, 5).repair(
        [1, 2], attempt=test, verify=lambda a: verdict if a == 1 else True
    )
    assert calls == ([(), ("head", "asset")] if expected == "repair" else [()])
    assert r["action"] == expected
    if expected == "investigate":
        assert r["value"] is None


def test_reject_and_reentrant_authority(monkeypatch):
    calls = []
    r = fake(monkeypatch, 4).repair(
        [1, 1], attempt=lambda x: calls.append(x), verify=lambda _: False
    )
    assert len(calls) == 2 and r["value"] is None
    calls.clear()
    fake(monkeypatch, 0).repair(
        [1, 1], attempt=lambda x: calls.append(x), verify=lambda _: False
    )
    assert calls == [()]
    with pytest.raises(PermissionError):
        fake(monkeypatch, 2).repair(
            [1, 1],
            attempt=lambda _: (_ for _ in ()).throw(PermissionError()),
            verify=lambda _: True,
        )


def course():
    x = np.tile(np.array([[1, 1], [0, 1], [0, 0], [1, 0]]), (20, 1))
    y = np.array([[bool(i & 5 == 5) if a else i == 0 for i in range(8)] for a, b in x])
    return x, y


def test_fit_persist_and_falsify(tmp_path):
    pytest.importorskip("sklearn")
    p = model()
    x, y = course()
    p.fit(x, y, groups=["lesson"] * 80, checks=(x, y, ["dev"] * 80))
    assert np.all(p.predict(x) == 5 * x[:, 0])
    assert not (p.predict(x, singles=True) == 5).any()
    assert p.audit(x, y)["accepted"] and not p.audit(x, ~y)["accepted"]
    file = tmp_path / "policy.json"
    digest = p.save(file)
    with pytest.raises(FileExistsError):
        p.save(file)
    q = model()
    q.load(file, sha256=digest)
    assert np.array_equal(p.predict(x), q.predict(x))
    with pytest.raises(ValueError):
        model("other").load(file, sha256=digest)
    with pytest.raises(ValueError):
        q.load(file, sha256="mismatch")
    raw = json.loads(file.read_text())
    raw["trees"][0][0][0] = 0
    file.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        q.load(file, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    assert np.array_equal(p.predict(x), q.predict(x))
    with pytest.raises(ValueError):
        p.predict([[1, float("nan")]])


def test_native_tree_equivalence():
    ensemble = pytest.importorskip("sklearn.ensemble")
    x, y = course()
    f = ensemble.ExtraTreesRegressor(n_estimators=4, max_depth=8, random_state=1).fit(
        x, y
    )
    trees = [
        (t.children_left, t.children_right, t.feature, t.threshold, t.value[:, :, 0])
        for t in [e.tree_ for e in f.estimators_]
    ]
    z = np.random.default_rng(77).random((200, 2)).astype("f")
    assert np.allclose(_run(trees, z), f.predict(z))


def test_bounds():
    p = model()
    x, y = course()
    with pytest.raises(RuntimeError):
        p.predict(x)
    with pytest.raises(ValueError):
        p.fit(x, y, groups=["learn"] * 80, checks=(x, y, ["learn"] * 80))
    with pytest.raises(ValueError):
        p.fit(x, y.astype(int), groups=["learn"] * 80, checks=(x, y, ["test"] * 80))
    with pytest.raises(ValueError):
        p.subset(-1)
    with pytest.raises(ValueError):
        p.subset(8)
    with pytest.raises(ValueError):
        CreditPolicy(KEYS, features=["a", "a"], receiver="local")
    with pytest.raises(ValueError):
        CreditPolicy(KEYS, features=["a"], receiver="local", costs=[0, 1, 2])
