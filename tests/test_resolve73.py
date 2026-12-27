"""Counterfactual response planning, source authority and scoped replay."""

import json
import numpy as np
import pytest
from origami import ConceptResolver, ResolutionProbe, LatentComposer, RelationalOperator
from origami.evolve.resolve73 import (
    _plan,
    _probe,
    _partitions,
    _update,
    _replay,
    _direct,
    _batch,
    _limits,
    _eligible,
)


def toy():
    response = np.zeros((3, 3, 2))
    for i in range(3):
        for j in range(3):
            response[i, j, (i % 2) ^ (j % 2)] = 1
    active, cuts, keys = _partitions(response, ([2], [2]))
    return dict(table=response[:2, :2], active=active, cuts=cuts, keys=keys)


def test_query_when_a_bit_matters_and_skip_free_certainty():
    table = toy()
    p = [np.array([0.6, 0.4]), np.array([0.99, 0.01]), np.eye(2)]
    test = _plan(table, p)
    assert test.slot == 0 and test.first == 0 and test.second == 1
    assert test.value == pytest.approx(0.392)
    assert test.yes == 0 and test.no == 1
    assert _plan(table, p, remaining=0) is None
    assert _plan(table, p, costs=(2, 1, 1)).slot == 1
    assert _plan(table, p, costs=(2, 1, 1), remaining=2).cost == 2
    _update(table, p, 0, 0, False)
    assert _direct(table, _batch(p))[0] == 1
    assert _plan(table, p).slot == 1
    _update(table, p, 1, 0, True)
    assert _plan(table, p) is None
    with pytest.raises(ValueError):
        _replay(table, p, [(1, 0, False)])


def test_planner_agrees_with_enumerating_every_possible_answer():
    pack = toy()
    rng = np.random.default_rng(137)
    for _ in range(40):
        p = [
            rng.dirichlet([1, 1]),
            rng.dirichlet([1, 1]),
            rng.dirichlet([1, 1], size=2),
        ]

        def value(a):
            return (a[2] @ np.einsum("i,j,ijk->k", a[0], a[1], pack["table"])).max()

        best = 0
        for slot in range(4):
            a = p[slot] if slot < 2 else p[2][slot - 2]
            total = 0
            for v in (True, False):
                q = [s.copy() for s in p]
                _update(pack, q, slot, 0, v)
                total += a[int(not v)] * value(q)
            best = max(best, total - value(p))
        test = _plan(pack, p)
        assert (test.value if test else 0) == pytest.approx(best, abs=1e-9)


def test_paid_question_ignores_an_irrelevant_uncertain_item():
    pack = toy()
    pack["table"][:, 1] = pack["table"][:, 0]
    p = [np.array([0.65, 0.35]), np.array([0.5, 0.5]), np.eye(2)]
    assert _plan(pack, p, method="entropy").slot == 1
    test = _plan(pack, p)
    assert test.slot == 0
    refs = [["one", "two", "A"], ["three", "four", "B"], ["good", "bad"]]
    q = _probe(pack, refs, ["item", "partner", "yes", "no"], test)
    assert q == ResolutionProbe("left", "item", "B", "good")
    assert "partner" not in q.question
    _update(pack, p, 0, 0, True)
    assert _plan(pack, p) is None


def test_no_cut_from_unobserved_cell_and_invalid_budgets():
    t = np.zeros((3, 3, 2))
    t[0, 2, 0] = 1
    assert not any(map(len, _partitions(t, ([2], [2]))[1]))
    for ref in [([2, 2], [2]), ([0], [3]), ([True], [1])]:
        with pytest.raises(ValueError):
            _partitions(t, ref)
    for args in [
        (True, [1] * 3, 0),
        (1, (0, 1, 1), 0),
        (1, [1] * 3, np.nan),
        (5, [1] * 3, 0),
    ]:
        with pytest.raises(ValueError):
            _limits(*args)
    assert not _eligible(1, 0, 0, 1, True)
    assert not _eligible(1, 0, 0, 0, False)
    assert _eligible(1, 0, 0, 0, True)


def test_public_protocol_rollback_and_independent_fact_check(tmp_path, monkeypatch):
    from test_generative import tiny

    with LatentComposer(tiny(tmp_path), backend="hf", device="cpu") as m:
        pairs = [("red " + str(i), "blue " + str(i)) for i in range(10)]
        for name in ("one", "two", "three"):
            m.fit(name, pairs, verify=lambda a, b: (a, b) in pairs)
        groups = [
            [[w + " " + str(i + 3 * a) for a in range(2)] for i in range(n)]
            for w, n in [("red", 3), ("blue", 3), ("green", 2)]
        ]
        triples = [
            (groups[0][i][0], groups[1][j][0], groups[2][(i + j) % 2][0])
            for i in range(3)
            for j in range(3)
        ]
        ok = lambda *r: True
        op = RelationalOperator(m, "one", "two", "three")
        op.fit(triples, verify=lambda *r: r in triples, rank=1, shrink=1.0)

        def fitted(scope):
            g = ConceptResolver(op, scope=scope)
            g.fit(
                *groups,
                triples,
                equivalent=ok,
                verify=lambda *r: r in triples,
                controls=(["red 2"], ["blue 2"]),
            )
            return g

        g = fitted("ledger1")
        m._sites = (0,)
        args = ("red 7", "blue 8", dict(red="green 7", blue="green 8"))
        assert (
            g.resolve(*args, protect=True, observe=pytest.fail)["answer"]
            == op.compose(*args)["answer"]
        )
        assert g.resolve(*args, budget=0, observe=pytest.fail)["spent"] == 0
        with pytest.raises(ValueError):
            g.plan("red 2", *args[1:])
        # Control the measured projections only for the state-machine assertions.
        import origami.evolve.resolve73 as mod

        original = g._priors

        def fixed(words):
            _, coords, _ = original(words)
            p = [np.array([0.6, 0.4]), np.array([1.0, 0.0]), np.eye(2)]
            known = [
                (0, j, v) for (role, key, j), v in g._memory.items() if key == words[0]
            ]
            _replay(g._pack, p, known)
            return p, coords, known

        monkeypatch.setattr(g, "_priors", fixed)
        monkeypatch.setattr(
            mod, "_rebuild", lambda *args: (np.array([[0.0, 1.0]]), np.eye(2)[None])
        )
        monkeypatch.setattr(
            mod,
            "_route",
            lambda m, names, q, k: ({"answers": [names[int(q.shape[1] == 2)]]}, None),
        )
        assert g.diagnose(*args)["roles"][0]["separating_checks"] == 1
        assert g.plan(*args)["probe"].role == "left"
        assert g.prioritize([args, args], limit=1)[0]["case"] == 0
        assert g.prioritize([args], limit=0) == []
        assert g.prioritize([args], limit=1, min_gain=0.9) == []
        with pytest.raises(ValueError):
            g.prioritize([args], limit=2)
        assert (
            g.resolve(*args, observe=lambda q: None, verify=pytest.fail)["spent"] == 1
        )
        with pytest.raises(ValueError):
            g.resolve(*args, observe=lambda q: 1)
        for verifier in [None, lambda *a: False, lambda *a: 1]:
            r = g.resolve(
                *args, observe=lambda q: False, verify=verifier, confirm_fact=ok
            )
            assert r["action"] == "preserve" and not g.retained
        r = g.resolve(
            *args, observe=lambda q: False, verify=ok, confirm_fact=lambda *a: False
        )
        assert not g.retained and r["action"] == "repair"
        r = g.resolve(*args, observe=lambda q: False, verify=ok, confirm_fact=ok)
        assert g.retained == 1 and r["stored"] == 1
        saved = tmp_path / "ledger.json"
        g.save(saved)
        with pytest.raises(FileExistsError):
            g.save(saved)
        g.clear()
        with pytest.raises(ValueError):
            g.load(saved, confirm_fact=lambda *a: False)
        with pytest.raises(ValueError):
            fitted("ledger2").load(saved, confirm_fact=ok)
        assert not g.retained
        assert g.load(saved, confirm_fact=ok) == 1
        replay = g.resolve(
            args[0], "blue 9", args[2], budget=0, observe=pytest.fail, verify=ok
        )
        assert replay["reused"] == 1 and replay["spent"] == 0
        g.clear()
        doc = json.loads(saved.read_text())
        doc["data"]["facts"][0][-1] = True
        saved.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            g.load(saved, confirm_fact=ok)

        def reset(question):
            g.clear()
            return False

        with pytest.raises(RuntimeError):
            g.resolve(*args, observe=reset)
        assert not g.retained
