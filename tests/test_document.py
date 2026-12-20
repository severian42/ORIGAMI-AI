"""Offset, abstention, trajectory and safety checks without model downloads."""

import re
import numpy as np
import pytest
from types import SimpleNamespace
from origami.portable.document import Capture, observe, traces, rank, read_document
from origami.portable.spans import features, norm, clean
from origami.portable.document_profile import PROFILE


class Tokenizer:
    is_fast = True

    def __init__(self):
        self.vocab = []

    def __call__(self, t, **kwargs):
        ids = []
        offsets = []
        for w in re.finditer(r"\w+|[^\s\w]", t):
            if w[0] not in self.vocab:
                self.vocab.append(w[0])
            ids.append(self.vocab.index(w[0]))
            offsets.append(w.span())
        return dict(input_ids=ids, offset_mapping=offsets)

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)


class Fake:
    layers = (1, 2, 3)

    def __init__(self):
        t = Tokenizer()
        self._backend = SimpleNamespace(kind="hf/test", tokenizer=t, decode=t.decode)

    def _ids(self, t, n):
        return self._backend.tokenizer(t)["input_ids"]

    def _run(self, ids, steps, measure, flow, positions):
        v = self._backend.tokenizer.vocab
        tokens = [v.index("Pine"), v.index("Bay")]
        states = {k: np.eye(64)[np.array(ids)[positions]] for k in self.layers}
        for j, t in enumerate(tokens):
            for k in self.layers:
                flow.observe(k, np.eye(64)[t])
            flow.step(self._backend, tokens[: j + 1], np.eye(64)[t] * 10.0)
        return states, None, tokens


def test_multitoken_copy_and_citation():
    p = "Émile crossed Pine Bay in May. Ana crossed Reed Valley."
    q = "What did Émile cross?"
    m = Fake()
    o = observe(m, p, q)
    assert o["answer"] == "Pine Bay"
    assert o["trace"].shape[:2] == (5, 2)
    loc, n, x = features(p, q, o)
    assert n == PROFILE["features"]
    assert (p.index("Pine"), p.index("Bay") + 3) in list(map(tuple, loc))
    assert all(np.isfinite(x.ravel()))
    for method in PROFILE["weights"]:
        a = read_document(m, p, q, policy=method, allow_abstain=False)
        assert a.text and p[a.start : a.end] == a.text and a.work["prefills"] == 1
    a = rank(p, o, loc, n, x, "relational", False)
    assert a.text == "Pine Bay" and a.action == "preserve"
    assert clean("UNKNOWN.") == "" and norm("The Café!") == "café"


def test_abstention_and_invalid_settings():
    o = dict(answer="draft", work={})
    n = PROFILE["features"]
    x = np.zeros((2, len(n)))
    x[-1] = PROFILE["weights"]["relational"]
    a = rank("here", o, np.array([[0, 4]]), n, x, "relational")
    assert a.start is a.end is None and a.action == "abstain" and not a.text
    for t in ("", "    ", "<|endoftext|>", 4):
        with pytest.raises(ValueError):
            observe(Fake(), t, "Question")
    with pytest.raises(ValueError):
        read_document(Fake(), "x", "y", policy="new", allow_abstain=True)
    with pytest.raises(ArithmeticError):
        Capture([0]).step(None, [], np.array([np.inf]))


def test_geometry_invariances():
    rng = np.random.default_rng(806)
    x = rng.normal(size=(3, 10, 12))
    y = rng.normal(size=(3, 4, 12))
    basis = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    ref = traces(x, y)
    np.testing.assert_allclose(traces(x @ basis, y @ basis), ref, atol=1e-8)
    np.testing.assert_allclose(traces(x + 4, y + 4)[1:], ref[1:], atol=1e-8)
    assert not np.allclose(traces(x[:, ::-1], y), ref)
    assert np.isfinite(traces(x * 0, y * 0)).all()


def test_protection_is_bounded_and_cited():
    from origami.portable.document import protect

    p = "Pine Bay borders Reed Valley."
    q = "What borders Reed Valley?"
    o = observe(Fake(), p, q)
    loc, n, x = features(p, q, o)
    o["answer"] = "pine bay."
    a = protect(p, o, loc, n, x)
    assert a.action == "preserve" and a.text == p[a.start : a.end] == "Pine Bay"
    o["answer"] = "UNKNOWN"
    x[:] = 0.0
    x[-1] = PROFILE["weights"]["relational"]
    assert protect(p, o, loc, n, x).action == "abstain"


def test_shared_readers_match_individual_calls():
    from origami.portable.document import compare_readers

    class Counter(Fake):
        calls = 0

        def _run(self, *args, **kw):
            self.calls += 1
            return super()._run(*args, **kw)

    m = Counter()
    p = "Émile crossed Pine Bay in May. Ana crossed Reed Valley."
    q = "What did Émile cross?"
    answers = compare_readers(m, p, q)
    assert m.calls == 1
    assert set(answers) == {"protect", "relational", "cosine", "pointer"}
    for key, a in answers.items():
        b = read_document(Fake(), p, q, policy=key, allow_abstain=True)
        assert a.work["prefills"] == 1
        assert (a.draft, a.text, a.action, a.start, a.end) == (
            b.draft,
            b.text,
            b.action,
            b.start,
            b.end,
        )


def test_bound_rebinds_verbatim_draft_with_one_call():
    class Once(Fake):
        calls = 0

        def _run(self, *a, **kw):
            self.calls += 1
            assert self.calls == 1
            return super()._run(*a, **kw)

    for source in [
        "Ash delivery port: Pine Bay. Birch delivery port: Reed Valley.",
        "Birch delivery port: Reed Valley.\nAsh delivery port: Pine Bay.",
    ]:
        m = Once()
        result = read_document(
            m,
            source,
            "What is the delivery port for Birch?",
            policy="bound",
            allow_abstain=True,
        )
        assert m.calls == 1 and result.work["prefills"] == 1
        assert result.draft == "Pine Bay" and result.text == "Reed Valley"
        assert result.text == source[result.start : result.end]
        assert source[slice(*result.control["proposed_unit"])].startswith("Birch")
        assert result.action == "extract"


def test_bound_address_counterfactuals():
    from origami.portable.binding import _address, _units

    def answer(p, q):
        texts = [p[a:b] for a, b in _units(p)]
        where = _address(texts, q)
        if isinstance(where, str):
            return where
        i, span = where
        return texts[i][slice(*span)]

    p = (
        "east build tools: cli@1.2. east runtime tools: cli@3.5, box.\n"
        "west build tools: cli@3.6. west runtime tools: cli@2.4."
    )
    q = "Which cli does west use at runtime?"
    assert answer(p, q) == "cli@2.4"
    assert answer(p, q.replace("west", "east")) == "cli@3.5"
    assert answer(p, q.replace("runtime", "build")) == "cli@3.6"
    assert answer(p.replace("2.4", "2.9"), q) == "cli@2.9"
    assert answer(p, q.replace("west", "north")) == "absent_subject"
    assert answer(p, q.replace("west", "west or east")) == "ambiguous_subject"
    assert answer(p, q.replace("runtime", "work")) == "unclear_role"
    assert answer(p + " west runtime tools: cli@6.", q) == "conflicting_values"
    assert answer(p.replace("cli@2.4", "cli@2.4, cli@4"), q) == "unresolved_identifier"
    assert answer(p.replace("cli@2.4", "box"), q) == "unresolved_identifier"


def test_bound_inverse_profile_equivariance_and_ties():
    from origami.portable.binding import _profile_scores

    lex = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    h = np.array([[0.4, 0.5, 0.1], [0.2, 0.6, 0.5]])
    score = _profile_scores(lex, h, "inverse")
    assert score.argmax() == 1
    order = [1, 2, 0]
    np.testing.assert_allclose(
        _profile_scores(lex[:, order], h[:, order] + 0.25, "inverse"), score[order]
    )
    tied = _profile_scores(lex * 0, h * 0, "inverse")
    assert np.all(tied == 0)
    p = "Pine Bay borders Reed Valley."
    a = read_document(
        Fake(), p, "Who borders Reed Valley?", policy="bound", allow_abstain=True
    )
    assert a.text == "Pine Bay" and a.control["reason"] == "outside_scope"
    with pytest.raises(ValueError, match="abstention"):
        read_document(Fake(), p, "Which bay?", policy="bound", allow_abstain=False)


def test_bound_prose_does_not_rewrite_or_certify_a_quote():
    p = "Émile crossed Pine Bay in May. Ana crossed Reed Valley."
    a = read_document(
        Fake(), p, "What did Ana cross?", policy="bound", allow_abstain=True
    )
    assert a.text == "Pine Bay" and a.draft == a.text
    assert a.control["method"] == "inverse"
    assert a.control["reason"] == "review_only"
    assert a.control["quote_in_unit"] is False
    assert "Reed Valley" in p[slice(*a.control["proposed_unit"])]


def test_bound_abstains_on_conflict_or_missing_role():
    for p, q in [
        (
            "A shipping port: Pine Bay. A shipping port: East Bay.",
            "What is A's shipping port?",
        ),
        (
            "A shipping port: Pine Bay. B shipping port: East Bay.",
            "What is B's receiving port?",
        ),
    ]:
        a = read_document(Fake(), p, q, policy="bound", allow_abstain=True)
        assert a.action == "abstain" and not a.text and a.start is a.end is None
