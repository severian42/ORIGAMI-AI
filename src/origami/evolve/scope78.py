"""Learn which local relations a question depends on, then activate only authorized versions."""

from __future__ import annotations
import hashlib, json, re
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
import numpy as np

from .artifacts import write_once
from .job import _key
from .imprint74 import EvidenceSkill
from .temporal76 import _id, _words
from .applicability75 import _features, _normalize, _ridge
from .engram import _finite


@dataclass(frozen=True)
class ScopeDecision:
    """An untrusted readout proposal. A score difference is not a confidence probability."""

    action: str
    relations: tuple[str, ...]
    margin: float | None = None


def _names(relations):
    if (
        not isinstance(relations, (tuple, list))
        or not 2 <= len(relations) <= 6
        or len({_id(k).casefold() for k in relations}) != len(relations)
    ):
        raise ValueError("Use two to six distinct relation identifiers")
    return tuple(relations)


def _choices(names):
    return (
        ScopeDecision("preserve", ()),
        ScopeDecision("investigate", ()),
        *(ScopeDecision("activate", (k,)) for k in names),
        *(ScopeDecision("compare", pair) for pair in combinations(names, 2)),
    )


def scope_worlds(relations):
    """Intervention assignments in relation order. True means the first binary label."""
    return tuple(product((False, True), repeat=len(_names(relations))))


def discover_scope(relations, outcomes):
    """Infer the exact operational dependency from a complete binary response table.

    Support direct reads and equality comparisons. Incomplete, inverse, mixed
    or higher order responses defer. Constant answers use ordinary inference.
    """
    names = _names(relations)
    worlds = scope_worlds(names)
    if not isinstance(outcomes, dict) or any(
        not isinstance(w, tuple)
        or len(w) != len(names)
        or any(type(v) is not bool for v in w)
        or (a is not None and type(a) is not bool)
        for w, a in outcomes.items()
    ):
        raise ValueError("Use Boolean worlds and Boolean outcomes or None")
    unknown = ScopeDecision("investigate", ())
    if len(outcomes) != len(worlds) or None in outcomes.values():
        return unknown
    support = []
    for j, name in enumerate(names):
        if any(
            outcomes[w] != outcomes[w[:j] + (True,) + w[j + 1 :]]
            for w in worlds
            if not w[j]
        ):
            support.append(j)
    if not support:
        return ScopeDecision("preserve", ())
    if len(support) == 1 and all(outcomes[w] == w[support[0]] for w in worlds):
        return ScopeDecision("activate", (names[support[0]],))
    if len(support) == 2 and all(
        outcomes[w] == (w[support[0]] == w[support[1]]) for w in worlds
    ):
        return ScopeDecision("compare", tuple(names[j] for j in support))
    return unknown


class _Text:
    # No application words are masked or used as rules.
    pattern = re.compile(r"(?!)")


def _focus(q):
    """An additional syntactic view, without skill names or a task lexicon."""
    stop = q.rfind("?")
    stem = q[:stop] if stop >= 0 else q
    return re.split(r"(?:[.!?;\n]|\s[—–]\s)\s*", stem.rstrip(".!; \n"))[-1].strip() or q


def _design(x, weights, lex, focus):
    f, g, a, b = x
    (u, v), (w, z) = weights
    first = (f - u) / v
    second = (g - w) / z
    blocks = [
        first,
        focus * second,
        lex * a,
        lex * focus * b,
        np.ones((len(f), 1), np.float32),
    ]
    return np.column_stack(blocks).astype(np.float32)


def _codes(names):
    # The same relations can participate in more than one action.
    return np.array(
        [
            [float(k in item.relations) for k in names]
            + [
                float(item.action == a)
                for a in ("preserve", "investigate", "activate", "compare")
            ]
            for item in _choices(names)
        ],
        np.float32,
    )


def _scores(raw, code, mix):
    direct = raw[:, : len(code)]
    if not mix:
        return direct
    distance = ((raw[:, None, len(code) :] - code) ** 2).sum(2)
    return direct - mix * distance / 2


def _choose(scores, gap):
    rank = np.sort(scores, axis=1)
    mar = rank[:, -1] - rank[:, -2]
    return np.where(mar <= gap, 1, scores.argmax(1)), mar


def _quality(pred, t):
    hits = int((pred == t).sum())
    false = int(((pred != t) & (pred >= 2)).sum())
    return hits - 2 * false, hits, -false


def _select(x, z, y, t, names, *, flat=False, lexical=False, single=False):
    stats = _normalize(x[0]), _normalize(x[1])
    code = _codes(names)
    target = np.column_stack((np.eye(len(code))[y], code[y]))
    best = None
    for view in (0.0,) if single else (0.0, 1.0):
        for lex in (1.0, 2.0) if lexical else (0.0, 2.0):
            if lexical:

                def build(values):
                    return np.column_stack(
                        (
                            lex * values[2],
                            lex * view * values[3],
                            np.ones(len(values[0])),
                        )
                    )

            else:

                def build(values):
                    return _design(values, stats, lex, view)

            a, b = build(x), build(z)
            aa = a.astype(float)
            kernel = aa @ aa.T
            projection = b.astype(float) @ aa.T
            for ridge in (0.1, 1.0, 3.0):
                coef = np.linalg.solve(kernel + ridge * np.eye(len(y)), target)
                raw = _finite(projection @ coef)
                for mix in (0.0,) if flat else (0.0, 0.5, 1.5):
                    scores = _scores(raw, code, mix)
                    for gap in (0.0, 0.05, 0.12, 0.2):
                        pred, _ = _choose(scores, gap)
                        key = _quality(pred, t)
                        if best is None or key > best[0]:
                            best = key, (view, lex, ridge, mix, gap)
    return best[1]


def _fit(x, y, names, settings):
    view, lex, ridge, mix, gap = settings
    stats = _normalize(x[0]), _normalize(x[1])
    code = _codes(names)
    targets = np.column_stack((np.eye(len(code))[y], code[y]))
    return stats, _ridge(_design(x, stats, lex, view), targets, ridge)


def _predict(w, settings, x, names):
    view, lex, ridge, mix, gap = settings
    raw = _finite(_design(x, w[0], lex, view) @ w[1])
    return _choose(_scores(raw, _codes(names), mix), gap)


class ScopeRouter:
    """Measure an unlabelled request on the frozen model and infer one of the supported scopes."""

    def __init__(self, skill, *, relations):
        if not isinstance(skill, EvidenceSkill) or skill._net is None:
            raise ValueError("Use an open EvidenceSkill")
        self._skill = skill
        self._names = _names(relations)
        self._binding = _key(["origami.scope/1", skill._binding, self._names])
        self._weights = self._settings = None

    @property
    def relations(self):
        return self._names

    def _targets(self, rows, verify):
        if not isinstance(rows, dict) or not 1 <= len(rows) <= 512:
            raise ValueError("Use 1 to 512 messages")
        vocab = _choices(self.relations)
        y = []
        for q, table in rows.items():
            choice = discover_scope(self.relations, table)
            if len(table) != 2 ** len(self.relations):
                raise ValueError("Need every intervention outcome")
            if not all(verify(q, w, a) is True for w, a in table.items()):
                raise ValueError("Unverified outcome")
            y.append(vocab.index(choice))
        if set(y) != set(range(len(vocab))):
            raise ValueError("Cover every scope including preserve and investigate")
        return np.array(y)

    def _measure(self, questions, seen=None, *, focus=True):
        if not isinstance(questions, (list, tuple)) or not 1 <= len(questions) <= 512:
            raise ValueError("Use 1 to 512 questions")
        if self._skill._net is None:
            raise RuntimeError("Closed receiver")
        for q in questions:
            if not isinstance(q, str) or not q.strip() or len(q) > 2048:
                raise ValueError("Invalid question")
            if seen is not None:
                keys = {
                    " ".join(q.casefold().split()),
                    tuple(self._skill._net.tok.encode(q, add_special_tokens=False)),
                }
                if keys & seen:
                    raise ValueError("Duplicate or overlapping questions")
                seen.update(keys)
        a = list(questions)
        b = [_focus(q) for q in a] if focus else a
        unique = list(dict.fromkeys(a + b))
        rows = _features(self._skill, unique)
        lookup = dict(zip(unique, rows))
        return (
            np.stack([lookup[q] for q in a]),
            np.stack([lookup[q] for q in b]),
            _words(a, _Text),
            _words(b, _Text),
        )

    def fit(self, examples, *, checks, verify):
        """Learn from verified counterfactual outcomes. A failed gate preserves the previous head."""
        y, t = (self._targets(d, verify) for d in (examples, checks))
        seen = set()
        x, z = (self._measure(list(d), seen) for d in (examples, checks))
        params = _select(x, z, y, t, self.relations)
        w = _fit(x, y, self.relations, params)
        pred, _ = _predict(w, params, z, self.relations)
        _, hits, bad = _quality(pred, t)
        ok = hits >= 0.7 * len(t) and -bad <= 0.15 * len(t) and set(pred) == set(t)
        if ok:
            self._weights, self._settings = w, params
        return dict(
            retained=bool(ok),
            training=len(y),
            checks=len(t),
            correct=hits,
            wrong_activations=-bad,
            settings=params,
        )

    def plan(self, questions):
        """Plan without loading or authorizing any relation values."""
        if self._weights is None:
            raise RuntimeError("Unfitted router")
        data = self._measure(questions, focus=bool(self._settings[0]))
        pred, margin = _predict(self._weights, self._settings, data, self.relations)
        vocab = _choices(self.relations)
        return [
            ScopeDecision(vocab[j].action, vocab[j].relations, float(v))
            for j, v in zip(pred, margin)
        ]

    def save(self, path):
        """Save only the fitted numeric head and its receiver binding."""
        from safetensors.numpy import save

        if self._weights is None or Path(path).suffix != ".safetensors":
            raise ValueError("Need retained head and .safetensors")
        ((a, b), (c, d)), w = self._weights
        raw = save(
            dict(full=a, full_scale=b, focus=c, focus_scale=d, head=w),
            metadata=dict(binding=self._binding, settings=json.dumps(self._settings)),
        )
        write_once(Path(path), raw)
        return hashlib.sha256(raw).hexdigest()

    def load(self, path, *, sha256):
        """Restore a trusted readout for the same ordered relation registry and receiver."""
        from safetensors.numpy import load

        with Path(path).open("rb") as f:
            raw = f.read(33554433)
        if len(raw) > 33554432 or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("Wrong digest or size")
        data = load(raw)
        meta = json.loads(raw[8 : 8 + int.from_bytes(raw[:8], "little")])[
            "__metadata__"
        ]
        if meta["binding"] != self._binding:
            raise ValueError("Wrong scope binding")
        params = json.loads(meta["settings"])
        allowed = (
            (0.0, 1.0),
            (0.0, 2.0),
            (0.1, 1.0, 3.0),
            (0.0, 0.5, 1.5),
            (0.0, 0.05, 0.12, 0.2),
        )
        width = self._skill._axis.size * 5
        dims = dict(
            full=(width,),
            full_scale=(width,),
            focus=(width,),
            focus_scale=(width,),
            head=(
                2 * width + 8193,
                len(_choices(self.relations)) + len(self.relations) + 4,
            ),
        )
        if (
            len(params) != 5
            or any(
                type(p) not in (int, float) or p not in a
                for p, a in zip(params, allowed)
            )
            or set(data) != set(dims)
            or any(
                v.shape != dims[k] or v.dtype != np.float32 or not np.isfinite(v).all()
                for k, v in data.items()
            )
            or min(data["full_scale"].min(), data["focus_scale"].min()) <= 0
        ):
            raise ValueError("Invalid readout")
        self._weights = (
            ((data["full"], data["full_scale"]), (data["focus"], data["focus_scale"])),
            data["head"],
        )
        self._settings = tuple(params)


def _consensus(rows, minimum):
    answers = {row["answer"] for row in rows}
    gaps = [abs(row["gap"]) for row in rows]
    if (
        len(answers) != 1
        or not gaps
        or not np.isfinite(gaps).all()
        or min(gaps) <= 0
        or min(gaps) < minimum
    ):
        return None
    return rows[0]["answer"]


class ScopeBank:
    """Read-only, serialized selection of trusted numeric skills or 7.7 histories.

    The caller authenticates the subject and binds the question to that subject.
    authorize(subject, relation, receipt) is also called with two None values
    for request access. Register only trusted renderers and registry digests.
    """

    def __init__(self, router, *, authorize):
        if not isinstance(router, ScopeRouter) or not callable(authorize):
            raise ValueError("Need router and authorization")
        self._r = router
        self._skill = router._skill
        self._allow = authorize
        self._entries = {}
        self._busy = False

    def _free(self, name):
        if self._busy or self._skill._net is None:
            raise RuntimeError("Unavailable bank")
        if name not in self._r.relations or name in self._entries:
            raise ValueError("Unknown or duplicate binding")

    def attach(self, name, path, *, sha256, render):
        """Pin an approved EvidenceSkill. The registry must bind name to the exact artifact."""
        self._free(name)
        if not callable(render):
            raise ValueError("A trusted renderer is required")
        m = self._skill
        previous = m._active, m._approved
        try:
            m.load(path, sha256=sha256)
            if any(row[0] == m.receipt for row in self._entries.values()):
                raise ValueError("Duplicate skill")
            self._entries[name] = (m.receipt, render, m._active, None)
        finally:
            m._active, m._approved = previous
        return self

    def attach_history(self, name, history, *, review, render):
        """Use a subject-bound LifecycleSkills instance with a current review wrapper."""
        from .lifecycle77 import LifecycleSkills, LifecycleReview

        self._free(name)
        if (
            not isinstance(history, LifecycleSkills)
            or not isinstance(review, LifecycleReview)
            or history._r._skill is not self._skill
            or history._m.scope != name
            or review._memory is not history._m
            or not callable(render)
        ):
            raise ValueError("Use a matching history, review and model")
        if any(row[3] and row[3][0] is history for row in self._entries.values()):
            raise ValueError("Duplicate history")
        self._entries[name] = (history._m.version, render, None, (history, review))
        return self

    def _check(self, subject, keys, order):
        if self._allow(subject, None, None) is not True:
            raise PermissionError("Request denied")
        for name in keys:
            if name not in self._entries:
                return "unavailable"
            receipt, _, _, live = self._entries[name]
            if self._allow(subject, name, receipt) is not True:
                raise PermissionError("Relation denied")
            if live is not None:
                history, review = live
                if history._m.subject != subject:
                    raise PermissionError("Wrong account")
                if history._m.version != receipt or order is None:
                    return "stale or missing version"
                if review.resolve(order).action == "investigate":
                    return "pending or conflicting"
        return None

    def _read(self, subject, key, order):
        _, render, v, live = self._entries[key]
        prompts = render(subject)
        if not isinstance(prompts, (tuple, list)) or not 2 <= len(prompts) <= 4:
            raise ValueError("Use 2 to 4 trusted probes")
        if live is not None:
            result = live[0].predict(order=order, render=lambda _: prompts)
            if result["action"] == "override":
                return result["answer"], []
            return None, result["reads"]
        return None, self._skill._run(prompts, v, seen=set())

    def answer(self, question, *, subject, order=None, minimum=1.0, guarded=False):
        """Return one binary choice, a Boolean comparison, a handoff or an explicit deferral."""
        if self._busy or self._skill._net is None:
            raise RuntimeError("Use one serialized worker per model")
        if type(minimum) not in (int, float) or not 0 <= minimum <= 100:
            raise ValueError("Invalid logit gap")
        if type(guarded) is not bool:
            raise ValueError("Use a Boolean guard")
        _id(subject)
        self._busy = True
        try:
            self._check(subject, (), order)
            p = self._r.plan([question])[0]

            def result(action, answer, reason, reads=None):
                return dict(
                    action=action,
                    answer=answer,
                    reason=reason,
                    proposal=p,
                    reads=reads or {},
                )

            if p.action in ("preserve", "investigate"):
                return result(
                    p.action,
                    None,
                    "leave unchanged" if p.action == "preserve" else "uncertain scope",
                )
            if guarded:
                if p.margin is None or not p.margin >= 0.2:
                    return result("investigate", None, "weak scope")
                # A different final clause can veto but never grant access.
                clause = _focus(question)
                if clause != question.rstrip("?").strip():
                    if question.rstrip().endswith("?"):
                        clause += "?"
                    alternate = self._r.plan([clause])[0]
                    if (
                        alternate.relations != p.relations
                        or alternate.action != p.action
                        or alternate.margin is None
                        or not alternate.margin >= 0.2
                    ):
                        return result("investigate", None, "unstable scope")
            fail = self._check(subject, p.relations, order)
            if fail:
                return result("investigate", None, fail)
            reads = {}
            values = []
            for k in p.relations:
                direct, rows = self._read(subject, k, order)
                reads[k] = rows
                values.append(
                    direct if direct is not None else _consensus(rows, minimum)
                )
            fail = self._check(subject, p.relations, order)
            if fail:
                return result("investigate", None, fail)
            if None in values:
                return result(
                    "investigate", None, "weak or conflicting native reads", reads
                )
            value = values[0] if p.action == "activate" else values[0] == values[1]
            return result(p.action, value, "authorized", reads)
        finally:
            self._busy = False
