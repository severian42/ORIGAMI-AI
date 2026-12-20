import json
import numpy as np
import pytest
from origami import ReceiverEngine, Timeline, audit_change
from origami.receiver import contrast
from origami.receiver.gate import select
from origami.receiver.__main__ import main

D = [
    "Avery organizes Team Mars.",
    "Kori works in Perth.",
    "Avery works in Lima.",
    "Correction: Noel works in Bonn.",
]
Q = "Where does the organizer of Team Mars work?"


def app():
    return ReceiverEngine(memory=Timeline(D), k=3)


def test_bridge():
    a = app()
    for ch in ((), ["Bonn", "Lima"], ["Lima", "Bonn"]):
        p = a.plan(Q, ch)
        assert p["sources"] == [0, 2] and p["selection"]["lookup_tokens"] == 0
    assert a._reader is None and a.plan("Where does Kori work?")["sources"] == [1]
    with pytest.raises(ValueError):
        a.plan(Q, mode="native")


def test_collision():
    a = app()
    x = audit_change(a, Q, 0, "Kori organizes Team Mars.")
    assert (
        not x["indistinguishable"]
        and x["after"]["sources"] == [0, 1]
        and a.memory[0].text == D[0]
    )
    y = audit_change(a, Q, 3, "Correction: Noel works in Rome.")
    assert y["indistinguishable"] and y["reader_calls"] == 0
    with pytest.raises(ValueError):
        audit_change(a, Q, -1, "n")
    with pytest.raises(ValueError):
        audit_change(a, Q, 1, D[1])
    a.remember("Kori organizes Team Mars.", replaces=0)
    assert audit_change(a, Q, 0, "Old words.")["indistinguishable"]
    assert a.plan(Q, at=4)["sources"] == [0, 2]


def test_pins_budget():
    a = app()
    a.remember("Keep the safety note.", pinned=True, role="user")
    assert a.plan(Q, k=1)["sources"] == [4]
    assert "full_overflow_bm25" in a.plan(Q, mode="all", budget=105)["flags"]
    for kw in (dict(k=0), dict(budget=1), dict(budget=True)):
        with pytest.raises(ValueError):
            a.plan(Q, **kw)
    assert ReceiverEngine().plan(Q)["sources"] == []


def test_geometry():
    with pytest.raises(ValueError):
        select(Q, D, 3, "native", geometry=np.zeros((4, 4)))
    with pytest.raises(ValueError):
        select(Q, D, 3, "native", geometry=np.full((5, 5), np.nan))
    assert (
        select(Q, D, 3, "native", geometry=np.eye(5)).ids == select(Q, D, 3, "text").ids
    )
    assert len(select(Q, D * 25, 3, "text").trace["candidates"]) <= 32


def test_contrast():
    a, b = np.array([2.0, 3.0, 1.0]), np.array([4.0, 2.0, 1.0])
    c = contrast(a, b)
    assert abs(c["weight"]) <= 0.5 and 0 < c["total_variation"] <= 1
    np.testing.assert_allclose(
        contrast(a + 99, b - 32)["adaptive"], np.array(c["adaptive"]) + 99
    )
    np.testing.assert_allclose(contrast(a, a)["adaptive"], a)
    for bad in ([0], [1, 2], [np.inf, 1, 2]):
        with pytest.raises(ValueError):
            contrast(a, bad)


def test_demo(capsys):
    main(["demo"])
    assert json.loads(capsys.readouterr().out)["sources"] == [0, 2]
