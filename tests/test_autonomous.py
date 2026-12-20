"""Public offline acceptance. Scripted logits isolate decision logic from model quality."""

import numpy as np
import pytest
from origami import Runtime, autonomous
from origami.portable import Session
from origami.portable.flow import Bank
from origami.portable.memory import slot


class Receiver:
    depth = 8
    width = 16
    context = 4096
    kind = "hf/test"
    fingerprint = "local"
    device = "cpu"
    dtype = "fp32"
    tokenizer = None
    fails = False
    harm = False

    def __init__(self):
        self.vocab = ["unk", "red", "blue", "green", "safe"]

    def encode(self, s):
        words = s.lower().replace(".", " .").split()
        for w in words:
            if w not in self.vocab:
                self.vocab.append(w)
        return [self.vocab.index(w) for w in words]

    def decode(self, t):
        return " ".join(self.vocab[i] for i in t)

    def run(self, ids, depths, edit, steps, flow=None):
        if steps and self.fails:
            raise RuntimeError("injected")
        h = np.zeros(self.width)
        for i in ids:
            h[i % self.width] += 1
        states = {k: np.stack([h, h]) for k in depths}
        if flow:
            flow.trace = {}
            flow.finish = lambda b: None
        z = np.zeros(256)
        primary = "color" in self.decode(ids)
        z[1 if primary else 4] = 4
        if edit and edit[1][2] > 0 and (primary or self.harm):
            z[2] = 8
        return states, z, [int(z.argmax())] * steps


def runtime(**kw):
    return autonomous(Session(Receiver()), cache_bytes=0, **kw)


def test_binding():
    assert slot("The project color is blue.") == ("the project color is", "blue")
    assert slot("The project color is not blue.") is None


def test_discovery_and_isolation():
    with runtime() as r:
        r.chat("The Luna director is Rana. Rana lives in Lyon.", max_new_tokens=1)
        answer = r.reply("Where does the Luna director live?", max_new_tokens=2)
        assert answer.evidence == (1, 2) and answer.links == ((1, 2),)
        r.chat("Correction: Rana lives in Prague.", max_new_tokens=1)
        assert r.records()[-1]["replaces"] == (2,)
        assert 2 not in r.reply("Where does Rana live?").evidence
        assert 2 in r.reply("Where did Rana previously live?").evidence
        r.clear()
        assert r.records() == () and r.last is None
    with pytest.raises(RuntimeError):
        r.chat("hi")


def test_conflict_and_rollback():
    r = runtime()
    r.remember("The gate is north. The gate is south.")
    result = r.reply("Where is the gate?")
    assert result.action == "clarify" and result.work["generated_tokens"] == 0
    with pytest.raises(ValueError):
        r.correct("The gate is west.")
    r.remember("Update: The gate is west.")
    assert r.records()[-1]["replaces"] == (1, 2)
    r.session._backend.fails = True
    before = r.records()
    with pytest.raises(RuntimeError):
        r.chat("Correction: The gate is east.")
    assert r.records() == before


@pytest.mark.parametrize("harm", [True, False])
def test_autonomous_causal_check(harm):
    r = runtime(steer=True)
    r.session._backend.harm = harm
    r.remember("The station city is Madrid.")
    r.remember("The ticket color is red.")
    r.correct("The ticket color is blue.")
    a = r.reply("The ticket color is", chat=False, max_new_tokens=1)
    assert a.text == ("red" if harm else "blue")
    assert a.action == ("recall" if harm else "intervene")
    assert a.work["edits"] > 0
    assert r.generate("The station city is", max_new_tokens=1) == "safe"
    assert r.last.work["edits"] == 0


def test_no_support_no_writes():
    r = runtime()
    assert r.choose("new", ["one", "two"]).answer is None
    r.chat("The ticket color is red.", max_new_tokens=1)
    r.chat("Correction: The ticket color is blue.", max_new_tokens=1)
    assert r.transformation("The pass color is red.") is not None
    assert r.transformation("Unrelated") is None
    assert r.generate("The ticket color is", max_new_tokens=1) == "red"
    assert not r.work["edits"]


def test_cache_limit():
    b = Bank(15)
    b.put([1, 2], 1, 7)
    b.put([1], 2, 7)
    assert b.get([1, 2, 3]) == (2, 1)
    assert b.get([3, 2]) == (0, None)
    b.put([4], 3, 8)
    assert b.get([1]) == (0, None) and b.size == 15
    b.put([1], 9, 16)
    assert b.size == 15
    b.clear()
    assert b.size == 0


def test_capacity_and_correction_scope():
    r = runtime(capacity=2)
    r.remember("A cat runs outside.")
    r.remember("The red owl hoots.")
    r.remember("The blue bird flies.")
    assert [x["id"] for x in r.records()] == [2, 3]
    with pytest.raises(ValueError):
        r.correct("New text", record=1)
    r.correct("The white bird flies.", record=3)
    assert r.records()[-1]["replaces"] == (3,)


def test_question_with_trailing_instruction():
    with runtime() as r:
        r.remember("The pilot is Rhea.")
        a = r.reply("Who is the pilot? Answer briefly.", max_new_tokens=2)
        assert a.evidence == (1,) and len(r.records()) == 1
        b = r.reply(
            "Rhea lives in Berlin. Where does the pilot live? Answer briefly.",
            max_new_tokens=2,
        )
        assert b.evidence == (1, 2) and len(r.records()) == 2
        r.chat("Tell me what the office number is.", max_new_tokens=1)
        assert len(r.records()) == 2


def test_cli_chat(monkeypatch, capsys):
    import io, sys, json
    from origami.portable.cli import main

    monkeypatch.setattr(
        "origami.portable.cli.from_pretrained", lambda *a, **k: Session(Receiver())
    )
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO("The color is red.\nWhat color?\n/reset\nWhat color?\n/quit\n"),
    )
    main(["chat", "fake", "--trace", "--no-cache", "--max-new-tokens", "1"])
    answers = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert (
        len(answers) == 3
        and answers[1]["evidence"] == [1]
        and answers[2]["evidence"] == []
    )


def test_unstructured_and_unknown_changes():
    with runtime() as r:
        r.remember("Orchid ships weekly parcels.")
        r.remember("Update: Orchid ships monthly parcels.")
        assert r.records()[-1]["replaces"] == (1,)
        r.remember("Update: Elm ships yearly parcels.")
        assert not r.records()[-1]["replaces"]


def test_two_readouts_and_supported_scope():
    with runtime() as r:
        r.remember("The pass color is red.")
        r.remember("Correction: The pass color is blue.")
        for policy in ["mean", "guarded"]:
            choice = r.choose(
                "The pass color is red.",
                ["The pass color is green.", "The pass color is blue."],
                policy=policy,
            )
            assert choice.answer == "The pass color is blue."
        with pytest.raises(ValueError):
            r.choose("The pass color is red.", ["A", "B"], policy="invalid")


def test_default_recall_budget():
    with runtime() as r:
        r.remember(
            "The blue desk belongs to Herbert. The red desk belongs to Susan. Herbert lives in France. Susan lives in Japan."
        )
        report = r.reply(
            "Where does the owner of the blue desk live?", max_new_tokens=1
        )
        assert r.top_k == 2 and len(report.evidence) == 2


def test_matched_receiver_is_single_use_and_accounted():
    class Head(Receiver):
        def run(self, ids, depths, edit, steps, flow=None, readout=None):
            h, z, tokens = super().run(ids, depths, edit, steps, flow)
            if readout is not None:
                a = np.zeros(self.width, dtype="f")
                a[0] = 10
                a[1] = float("red" in self.decode(ids))
                update = readout(a)
                if update is not None and update[1] > 1:
                    z[1] = 9
                    tokens = [1] * steps
            return h, z, tokens

    with autonomous(Session(Head())) as r:
        r.remember("The Amber kiosk employs Alice. The Pearl kiosk employs Hugo.")
        r.remember("Alice wears red. Hugo wears blue.")
        q = "What shade does the employee of the Amber kiosk wear?"
        before = r.records()
        base = r.answer(q, policy="preserve", max_new_tokens=1)
        assert base.text == "safe"
        a = r.answer(q, max_new_tokens=1)
        assert a.text == "red" and a.action == "intervene"
        assert a.work["prefills"] == 4 and a.work["edits"] == 1
        assert a.work["prompt_tokens"] == base.work["prompt_tokens"]
        assert r.answer(q, limit=0, max_new_tokens=1).text == base.text
        assert r.answer(q, policy="short", extract=True).work["prefills"] == 1
        assert r.answer("Who is on duty?").work["edits"] == 0
        assert r.answer("Who is on duty?", extract="changes").action == "abstain"
        assert r.records() == before
        with pytest.raises(ValueError):
            r.answer(q, policy="direct", extract=True)
        r.clear()
        r.remember("The gate is red. The gate is blue.")
        assert r.answer("Which gate is open?").action == "clarify"


def test_stop_reason_distinguishes_limit_eos_and_no_generation():
    with runtime() as bot:
        answer = bot.reply("color", chat=False, max_new_tokens=2)
        assert answer.control["token_ids"] == [1, 1]
        assert answer.control["stop_reason"] == "limit"
        bot.session._backend.eos = {1}
        answer = bot.reply("color", chat=False, max_new_tokens=1)
        assert answer.control["stop_reason"] == "eos"
        assert answer.control["token_ids"] == [1]
        bot.remember("The gate is north. The gate is south.")
        answer = bot.reply("Where is the gate?")
        assert answer.control["stop_reason"] == "clarify"
        assert answer.control["token_ids"] == []
