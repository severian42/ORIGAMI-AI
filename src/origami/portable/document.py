"""Local, frozen passage reader. No supplied candidate answers."""

import numpy as np
import re, time
from dataclasses import dataclass
from .memory import keys
from .session import _finite

PROMPT = """Copy the shortest exact answer from the passage. If the passage does not say, answer UNKNOWN.

Passage: The ship set sail from New York City in 1913.
Question: Where did the ship depart from?
Answer: New York City

Passage: The blue door was open.
Question: Who opened the door?
Answer: UNKNOWN

Passage: """


class Capture:
    cut = 0

    def __init__(self, source):
        self.source = np.asarray(source)
        self.h = {}
        self.scores = []
        self.peaks = []

    def torch_start(self, b, ids):
        return {}

    def observe(self, i, x):
        self.h.setdefault(i, []).append(x)

    def step(self, b, tokens, z):
        if not np.isfinite(z).all():
            raise ArithmeticError("Nonfinite logits")
        z = z - z.max()
        self.scores.append(z[self.source].copy())
        self.peaks.append(float(-np.log(np.exp(z).sum())))
        return "\n" in b.decode(tokens).lstrip()


def encode(b, text):
    if b.kind.startswith("mlx/"):
        e = b.engine.tok.encode(text, add_special_tokens=False)
        return list(b.bos) + e.ids, [(0, 0)] * len(b.bos) + list(e.offsets)
    if not getattr(b.tokenizer, "is_fast", False):
        raise ValueError("A fast tokenizer with offsets is required")
    e = b.tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    return list(e["input_ids"]), list(map(tuple, e["offset_mapping"]))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


def traces(x, y):
    # Each row is the state that predicts the NEXT token. Never compare a
    # generated token to a position which already contains its own value.
    ordinary = unit(y) @ unit(x).transpose(0, 2, 1)
    mu = x.mean(1, keepdims=True)
    rel = unit(y - mu) @ unit(x - mu).transpose(0, 2, 1)
    # Matched step differences and suppression of shared evidence.
    dx = np.diff(x, axis=1, prepend=x[:, :1])
    dy = np.diff(y, axis=1, prepend=y[:, :1])
    diff = unit(dy) @ unit(dx).transpose(0, 2, 1)
    surround = rel.mean(0)
    # Contrast against other source positions with the same prediction step.
    residual = surround - surround.mean(1, keepdims=True)
    scaled = residual / np.maximum(0.01, surround.std(1, keepdims=True))
    return np.stack([ordinary.mean(0), rel.mean(0), diff.mean(0), scaled, rel.std(0)])


def observe(m, passage, question, max_tokens=12):
    start = time.perf_counter()
    if type(max_tokens) != int or not 1 <= max_tokens <= 32:
        raise ValueError("Use 1–32 tokens")
    if any(
        not isinstance(s, str) or not s.strip() or len(s) > 32768 or "<|" in s
        for s in (passage, question)
    ):
        raise ValueError("Supply plain passage and question")
    text = PROMPT + passage + "\nQuestion: " + question.strip() + "\nAnswer:"
    b = m._backend
    ids, offsets = encode(b, text)
    if ids != m._ids(text, max_tokens):
        raise ValueError("Inconsistent tokenization")
    lo = len(PROMPT)
    hi = lo + len(passage)
    loc = [i for i, (a, z) in enumerate(offsets) if z > lo and a < hi and z > a]
    if not loc or len(loc) > 1024 or loc[0] < 1:
        raise ValueError("Use a passage of up to 1024 tokens")
    source = [ids[i] for i in loc]
    bounds = [(max(a, lo) - lo, min(z, hi) - lo) for a, z in (offsets[i] for i in loc)]
    q0 = hi + len("\nQuestion: ")
    qidx = [
        i
        for i, (a, z) in enumerate(offsets)
        if z > q0 and a < q0 + len(question.strip()) and z > a
    ]
    if not qidx or len(qidx) > 128:
        raise ValueError("Use a question of 1–128 tokens")
    capture = Capture(source)
    t = time.perf_counter()
    h, _, tokens = m._run(
        ids,
        steps=max_tokens,
        measure=True,
        flow=capture,
        positions=[i - 1 for i in loc] + [loc[-1]] + qidx,
    )

    def cpu(x):
        return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)

    mtx = np.stack([h[i] for i in m.layers])
    x = mtx[:, : len(loc)]
    src = mtx[:, 1 : len(loc) + 1]
    ask = mtx[:, len(loc) + 1 :]
    mu = src.mean(1, keepdims=True)
    ordinary = (unit(ask) @ unit(src).transpose(0, 2, 1)).mean(0)
    relative = (unit(ask - mu) @ unit(src - mu).transpose(0, 2, 1)).mean(0)
    # Lateral inhibition across the passage for each question token.
    inhibition = (relative - relative.mean(1, keepdims=True)) / np.maximum(
        0.02, relative.std(1, keepdims=True)
    )
    affinity = np.stack([ordinary, relative, inhibition])
    y = np.stack([np.stack([cpu(v) for v in capture.h[i]]) for i in m.layers])
    if (
        y.shape[1] != len(tokens)
        or len(capture.scores) != len(tokens)
        or not np.isfinite(y).all()
    ):
        raise ArithmeticError("Incomplete trajectory")
    model_seconds = time.perf_counter() - t
    trace = traces(x, y)
    answer = b.decode(tokens).strip().split("\n")[0].strip()
    return dict(
        source=source,
        bounds=bounds,
        generated=tokens,
        answer=answer,
        scores=np.array(capture.scores),
        peaks=capture.peaks,
        trace=trace,
        affinity=affinity,
        work=dict(
            prompt_tokens=len(ids),
            generated_tokens=len(tokens),
            prefills=1,
            model_seconds=model_seconds,
            seconds=time.perf_counter() - start,
        ),
    )


@dataclass(frozen=True)
class Readout:
    text: str
    start: int | None
    end: int | None
    action: str
    draft: str
    control: dict
    work: dict

    def checked(self, passage, validate):
        """Check exact source offsets and require a caller-supplied subject/event test."""
        from .session import CheckedProposal

        if not callable(validate):
            raise TypeError("Expected a source validator")
        if not self.text:
            return CheckedProposal(None, None, "abstain", "no_evidence")
        if (
            type(self.start) is not int
            or type(self.end) is not int
            or not 0 <= self.start < self.end <= len(passage)
            or passage[self.start : self.end] != self.text
        ):
            return CheckedProposal(self.text, None, "reject", "span_mismatch")
        ok = validate(passage, self.start, self.end)
        if type(ok) is not bool:
            raise TypeError("Source validator must return a boolean")
        if not ok:
            return CheckedProposal(self.text, None, "reject", "unsupported_relation")
        return CheckedProposal(self.text, self.text, "accept", "passed_source_check")


def rank(passage, observation, locations, names, x, policy, allow_abstain=True):
    from .document_profile import PROFILE
    from .spans import clean, norm

    if names != PROFILE["features"]:
        raise RuntimeError("Incompatible span profile")
    weights = PROFILE["weights"][policy]
    scores = x @ np.asarray(weights)
    order = np.argsort(-scores[:-1], kind="stable")
    index = int(order[0])
    a, b = map(int, locations[index])
    best = passage[a:b]
    alternative = next(
        (
            int(j)
            for j in order[1:]
            if norm(passage[slice(*locations[j])]) != norm(best)
        ),
        None,
    )
    support = float(scores[index] - scores[-1])
    gap = None if alternative is None else float(scores[index] - scores[alternative])
    abstain = allow_abstain and support < 0
    draft = observation["answer"]
    action = (
        "abstain"
        if abstain
        else ("preserve" if norm(clean(draft)) == norm(best) else "extract")
    )
    info = dict(
        policy=policy,
        spans=len(locations),
        answer_margin=support,
        runner_margin=gap,
        top=(a, b),
        runner=None if alternative is None else tuple(map(int, locations[alternative])),
    )
    return Readout(
        "" if abstain else best,
        None if abstain else a,
        None if abstain else b,
        action,
        draft,
        info,
        dict(observation["work"]),
    )


def compare_readers(session, passage, question):
    """All workbench readers use one observation and one feature extraction."""
    from .spans import features

    o = observe(session, passage, question)
    args = (passage, o, *features(passage, question, o))
    return {
        key: protect(*args) if key == "protect" else rank(*args, key)
        for key in ("protect", "relational", "cosine", "pointer")
    }


def read_document(session, passage, question, *, policy, allow_abstain):
    from .document_profile import PROFILE
    from .spans import features

    if (
        type(allow_abstain) != bool
        or not isinstance(policy, str)
        or (
            policy not in PROFILE["weights"]
            and policy not in ("protect", "protect_cosine", "bound")
        )
    ):
        raise ValueError("Invalid readout settings")
    if policy == "bound" and not allow_abstain:
        raise ValueError("Binding requires abstention for ambiguous records")
    start = time.perf_counter()
    o = observe(session, passage, question)
    loc, names, x = features(passage, question, o)
    if policy == "bound":
        from .binding import bind

        result = bind(passage, question, o, loc, names, x)
    elif policy in ("protect", "protect_cosine"):
        result = protect(
            passage,
            o,
            loc,
            names,
            x,
            allow_abstain,
            ordinary=policy == "protect_cosine",
        )
    else:
        result = rank(passage, o, loc, names, x, policy, allow_abstain)
    result.work["seconds"] = time.perf_counter() - start
    return result


def protect(passage, o, loc, names, x, allow_abstain=True, *, ordinary=False):
    """Preserve a verbatim draft. Demand agreement before overriding refusal."""
    from .spans import clean
    from dataclasses import replace

    draft = clean(o["answer"])
    main = "cosine" if ordinary else "relational"
    other = "pointer" if ordinary else "cosine"
    proposal = rank(passage, o, loc, names, x, main, False)
    info = dict(proposal.control, policy="protect_cosine" if ordinary else "protect")
    if draft:
        exact = re.search(
            r"(?<!\w)" + re.escape(draft.rstrip(".!?")) + r"(?!\w)", passage, re.I
        )
        if exact and exact.end() > exact.start():
            info["reason"] = "verbatim"
            return replace(
                proposal,
                text=exact[0],
                start=exact.start(),
                end=exact.end(),
                action="preserve",
                control=info,
            )
    rival = rank(passage, o, loc, names, x, other, False)
    agree = proposal.text.casefold() == rival.text.casefold()
    info["agreement"] = agree
    ok = info["answer_margin"] >= 0 and (
        bool(draft) or (agree and (info["runner_margin"] or 0.0) >= 1.0)
    )
    if not ok and allow_abstain:
        info["reason"] = "insufficient_support"
        return replace(
            proposal, text="", start=None, end=None, action="abstain", control=info
        )
    info["reason"] = "source_selection"
    return replace(proposal, control=info)
