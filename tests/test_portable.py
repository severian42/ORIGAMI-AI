"""Offline acceptance for the public portable session and its CLI."""

import json
import numpy as np
import pytest
from origami import from_pretrained, Transform
from origami.portable import Session
from origami.cli import main


class Receiver:
    depth, width, context = 8, 4, 32
    fingerprint, device, dtype, kind = "fixed", "cpu", "float", "synthetic"
    tokens = ["A", "B", "C", "D", "P", "Q", "correct", "wrong", "same", "harm"]

    def encode(self, s):
        return [self.tokens.index(k) for k in s.split()]

    def decode(self, ids):
        return " ".join(self.tokens[k] for k in ids)

    def run(self, ids, depths, edit, steps):
        h = np.eye(4)[ids[0] % 4]
        states = {d: np.stack([h, h]) for d in depths}
        z = np.zeros(len(self.tokens))
        z[7] = 1.0
        if edit is not None:
            assert np.linalg.norm(edit[1]) <= 0.80001
            if ids[0] != 4 or (edit[1][1] > 0.18 and getattr(self, "sensitive", False)):
                z[6] = 6.0 * edit[1][1]
            self.touched = True
        elif getattr(self, "leaks", False) and getattr(self, "touched", False):
            z[7] = 0.9
        return states, z, [int(z.argmax())] * steps


def test_inverse_and_path():
    m = Session(Receiver())
    ab = m.learn([("A", "B")], protect=[("C", "D")])
    bc = m.learn([("B", "C")])
    assert m.rank("A", ["C", "B"], relation=ab).answer == "B"
    assert m.rank("A", ["C", "B"]).answer is None
    endpoint = m.reconstruct("A", [ab, bc], also=[("B", bc)])
    assert endpoint.support == (2, 2, 2)
    assert m.match(endpoint, ["B", "C", "D"]).answer == "C"
    assert m.match(m.reconstruct("B", ab.reverse()), ["A", "C"]).answer == "A"
    with pytest.raises(ValueError, match="inward"):
        m.reconstruct("B", ab)
    with pytest.raises(ValueError, match="Inconsistent"):
        m.reconstruct("A", ab, also=[("B", bc)])
    with pytest.raises(ValueError, match="conflicts"):
        m.learn([("A", "B")], protect=[("A", "B")])
    assert m.generate("A", target=m.reconstruct("A", ab), max_new_tokens=1) == "correct"
    assert m.generate("A", max_new_tokens=1) == "wrong"
    assert m.measure("A", "B")["last"] == [0.0, 0.0, 0.0]


def test_control_restores_both_outcomes():
    m = Session(Receiver())
    ab = m.learn([("A", "B")])
    check = [("Q", " correct", " wrong")]
    ok = m.select(ab, check, protected=["P"])
    assert ok.action == "intervene" and ok.strength == 0.3 and ok.reads == 8
    assert m.generate("A", plan=ok, max_new_tokens=1) == "correct"
    count = m.work["edits"]
    assert m.generate("P", plan=ok, max_new_tokens=1) == "wrong"
    assert m.work["edits"] == count
    auto = m.select(ab, check, protected=["P"], layer="auto")
    assert auto.action == "intervene" and auto.layer == 4 and auto.reads == 12
    assert m.audit("A", ab)["restored"]
    assert m.select(ab, check, protected=["P"], strengths=[0.15]).action == "preserve"
    assert (
        m.select(ab, check, protected=["P"], goal="margin", strengths=[0.15]).action
        == "intervene"
    )
    m._backend.sensitive = True
    rejected = m.select(ab, check, protected=["P"])
    assert rejected.action == "preserve" and rejected.trials[-1]["protected_flips"] == 1
    assert m.generate("A", plan=rejected, max_new_tokens=1) == "wrong"
    m._backend.touched = False
    m._backend.leaks = True
    with pytest.raises(RuntimeError, match="Restore"):
        m.select(ab, check, protected=["P"])
    with pytest.raises(RuntimeError, match="closed"):
        m.generate("A")


def test_scope_and_transport(tmp_path):
    m = Session(Receiver())
    ab = m.learn([("A", "B")])
    f = tmp_path / "test.origami"
    ab.save(f)
    assert ab == Transform.load(f)
    assert not ab.vectors.flags.writeable
    with pytest.raises(FileExistsError):
        ab.save(f)
    f.write_bytes(f.read_bytes() + b"!")
    with pytest.raises(ValueError):
        Transform.load(f)
    other = Receiver()
    other.fingerprint = "different"
    n = Session(other)
    with pytest.raises(ValueError):
        n.audit("A", ab)
    with pytest.raises(ValueError):
        n.generate("A", target=m.reconstruct("A", ab))
    plan = m.select(ab, [("Q", " correct", " wrong")], protected=["P"])
    with pytest.raises(ValueError):
        n.generate("A", plan=plan)
    assert n.work["prefills"] == 0


@pytest.mark.parametrize("value", [1.0, -0.82, True, "foo", float("nan"), float("inf")])
def test_fail_before_model_call(value):
    m = Session(Receiver())
    with pytest.raises(ValueError):
        m.generate("A", strength=value)
    assert m.work["prefills"] == 0


def test_invalid_probes_and_budget():
    m = Session(Receiver())
    r = m.learn([("A", "B")])
    for checks in [
        [],
        [("Q", " correct correct", " wrong")],
        [("Q", " correct", " correct")],
        [("P", " correct", " wrong")],
    ]:
        with pytest.raises(ValueError):
            m.select(r, checks, protected=["P"])
    with pytest.raises(ValueError):
        m.generate("Q", max_new_tokens=32)
    with pytest.raises(ValueError):
        m.rank("Q", ["A", "A"])
    with pytest.raises(ValueError):
        m.generate("A", relation=r, layer=0)
    with pytest.raises(ValueError):
        m.learn([])
    assert m.work["prefills"] == 2


def test_cli(capsys, tmp_path, monkeypatch):
    main(["model", "list"])
    assert "qwen3" in json.loads(capsys.readouterr().out)["hf"]
    monkeypatch.setattr(
        "origami.portable.cli.from_pretrained", lambda *args, **kw: Session(Receiver())
    )
    path = tmp_path / "edit.origami"
    src = tmp_path / "pairs.json"
    src.write_text(json.dumps(dict(pairs=[["A", "B"]])))
    main(["model", "learn", "fake", str(src), str(path)])
    assert json.loads(capsys.readouterr().out)["work"]["prefills"] == 2
    main(["model", "audit", "fake", "A", "--relation", str(path)])
    assert json.loads(capsys.readouterr().out)["result"]["restored"]
    assert main(["model", "rank", "fake", "A", "B", "C"]) == 3


def test_pack_free(monkeypatch):
    monkeypatch.delenv("ORIGAMI_PROFILE_DIR", raising=False)
    from origami.intrinsic.native import Native

    with pytest.raises(FileNotFoundError, match="ORIGAMI_PROFILE_DIR"):
        Native("smol")
    with pytest.raises(ValueError):
        from_pretrained("fake", download="false")


class Interaction(Receiver):
    """Only the product of the directions changes this receiver's answer."""

    conflict = False

    def run(self, ids, depths, edit, steps):
        states, z, _ = super().run(ids, depths, None, steps)
        if edit is not None and (ids[0] != 4 or getattr(self, "harm", False)):
            d = edit[1]
            z[6] = float(100 * d[1] * d[3]) * (
                -1 if self.conflict and ids[0] == 5 else 1
            )
            self.touched = True
        return states, z, [int(z.argmax())] * steps


def test_chord_interaction_veto_and_restore():
    receiver = Interaction()
    m = Session(receiver)
    assert m.states(["A", "B", "A"]).shape == (3, 4)
    args = ([("A", "B")], [("C", "D")], [("B A", " correct", " wrong")])
    extra = dict(confirm=[("Q", " correct", " wrong")], protected=["P"])
    with pytest.raises(ValueError, match="disjoint"):
        m.chord(*args, confirm=[("B  A", " correct", " wrong")], protected=["P"])
    plan = m.chord(*args, **extra)
    assert plan.action == "intervene" and plan.reads == 4 + 20 + 6
    assert all(not t["useful"] for t in plan.trials[:4])
    assert plan.trials[-2]["mixed_margin"][0] == pytest.approx(2)
    assert m.generate("A B", plan=plan, max_new_tokens=1) == "correct"
    assert m.generate("P", plan=plan, max_new_tokens=1) == "wrong"
    receiver.conflict = True
    veto = m.chord(*args, **extra)
    assert veto.reason == "confirmation_failed" and veto.transform is None
    assert len([t for t in veto.trials if t["phase"] == "confirm"]) == 1
    receiver.harm = True
    assert m.chord(*args, **extra).action == "preserve"
    receiver.leaks = True
    receiver.touched = False
    with pytest.raises(RuntimeError, match="Restore"):
        m.chord(*args, **extra)


def test_check_proposal_and_repeated_evidence(tmp_path):
    m = Session(Receiver())
    with pytest.warns(UserWarning, match="Repeated pairs"):
        change = m.learn([("A", "B")] * 6)
    assert (change.examples, change.unique_examples) == (6, 1)
    path = tmp_path / "t.origami"
    change.save(path)
    with pytest.warns(UserWarning, match="Repeated reference"):
        end = m.reconstruct("A", change, also=[("A", Transform.load(path))] * 7)
    assert end.support == (8, 8, 8) and end.unique_support == (1, 1, 1)
    original = m.work
    ranked = m.match(end, ["C", "B", "D"])
    before = m.work
    assert ranked.checked(lambda s: s == "B").answer == "B"
    rejected = ranked.checked(lambda s: s == "D")
    assert (rejected.proposal, rejected.answer, rejected.disposition) == (
        "B",
        None,
        "reject",
    )
    with pytest.raises(TypeError):
        ranked.checked(lambda _: "no")
    assert m.work == before and before["prefills"] > original["prefills"]
    # No valid winner may be promoted from an ambiguous result.
    result = m.rank("A", ["B", "C"], min_gap=2).checked(
        lambda s: pytest.fail("no winner")
    )
    assert result.answer is None and result.disposition == "abstain"


def test_patch_guard_rejects_malformed_and_wrong_updates():
    from pathlib import Path
    import runpy

    valid = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/field/coding.py")
    )["valid"]
    source = "client.fetch('item',timeout=10)"
    assert valid(source, "client.retrieve('item',timeout=10)")
    for bad in (
        "client.retrieve(",
        "client.retrieve('item',timeout=30)",
        "other.retrieve('item',timeout=10)",
        source,
    ):
        assert not valid(source, bad)


def test_passage_membership_is_insufficient():
    from origami.portable.document import Readout

    def music_winner(p, a, b):
        return p[:a].endswith("Music winner: ") and p[b:] == "."

    wrong = Readout("Robin", 12, 17, "preserve", "Robin", {}, {})
    assert (
        wrong.checked("Art winner: Robin.", music_winner).reason
        == "unsupported_relation"
    )
    assert wrong.checked("Art winner: Alice.", music_winner).answer is None
    good = Readout("Robin", 14, 19, "preserve", "Robin", {}, {})
    assert good.checked("Music winner: Robin.", music_winner).answer == "Robin"


def test_aliases_share_token_evidence_and_live_probes_must_be_new():
    from types import SimpleNamespace
    from origami.workbench.recipes import run

    m = Session(Receiver())
    bot = SimpleNamespace(session=m)
    with pytest.raises(ValueError, match="identical tokens"):
        run(bot, dict(pairs=[["A", "B"], ["A ", "B"]], prompt="C"))
    with pytest.raises(ValueError, match="after tokenization"):
        run(bot, dict(pairs=[["A", "B"]], prompt=" A"))
    assert m.work["prefills"] == 0
    with pytest.warns(UserWarning, match="Repeated pairs"):
        r = m.learn([("A", "B"), ("A ", "B")])
    with pytest.warns(UserWarning, match="Repeated reference"):
        t = m.reconstruct("A", r, also=[(" A", r)])
    assert r.unique_examples == 1 and t.unique_support == (1, 1, 1)


def test_batch_state_docs_discover_layers_and_pooling():
    class DistinctStates(Receiver):
        def run(self, ids, depths, edit, steps):
            h, z, tokens = super().run(ids, depths, edit, steps)
            for layer, states in h.items():
                states[0] *= layer
                states[1] *= -layer
            return h, z, tokens

    with Session(DistinctStates()) as session:
        assert session.layers == (2, 4, 6)
        assert session.work["prefills"] == 0
        texts = ["B", "A", "B"]
        last = session.states(texts)
        assert last.shape == (len(texts), session.width)
        assert session.work["prefills"] == 2
        np.testing.assert_array_equal(last, 4 * np.eye(4)[[1, 0, 1]])
        pooled = session.states(texts, layer=session.layers[0], pooled=True)
        np.testing.assert_array_equal(pooled, -2 * np.eye(4)[[1, 0, 1]])
        with pytest.raises(ValueError, match="measured block"):
            session.states(texts, layer=3)
