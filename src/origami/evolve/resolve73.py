"""Choose off-target observations by their expected effect on the receiver."""

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from .ground72 import ConceptGrounder, _table, _case, _bounded, _text, _score, _choice
from .operator71 import _predict, _route
from .job import _key


@dataclass(frozen=True)
class ResolutionProbe:
    """One yes/no consequence check. The observer sees no target answer or prediction."""

    role: str
    left: str
    right: str
    outcome: str

    @property
    def question(self):
        return f'For "{self.left}" in context "{self.right}", would "{self.outcome}" apply?'


@dataclass(frozen=True)
class _Test:
    slot: int
    index: int
    mass: float
    value: float
    first: int
    second: int
    yes: int
    no: int
    cost: int


def _normalize(a):
    total = a.sum(-1, keepdims=True)
    if not np.isfinite(a).all() or np.any(total <= 0):
        raise ValueError("Conflicting or unsupported observation")
    return a / total


def _partitions(t, refs):
    """Cuts must have direct verified support on *both* sides. No imputed labels."""
    left, right = refs
    if any(
        not g
        or len(set(g)) != len(g)
        or any(type(i) != int or i < 0 or i >= n for i in g)
        or len(g) > min(8, n - 2)
        for g, n in zip(refs, t.shape)
    ):
        raise ValueError(
            "Reserve 1..8 controls and leave at least two live concepts on each side"
        )
    active = [
        np.array([i for i in range(n) if i not in reserved])
        for n, reserved in zip(t.shape, refs)
    ]
    cuts = [[], [], []]
    ids = [[], [], []]

    def add(side, arr, key):
        if (
            arr.any()
            and not arr.all()
            and not any(
                np.array_equal(x, arr) or np.array_equal(x, 1 - arr) for x in cuts[side]
            )
        ):
            cuts[side].append(arr)
            ids[side].append(key)

    for side, (a, anchors) in enumerate(((t, right), (t.swapaxes(0, 1), left))):
        for j in anchors:
            block = a[active[side], j]
            if (block.sum(-1) == 1).all():
                for k in range(t.shape[2]):
                    add(side, block[:, k], (j, k))
    for i in left:
        for j in right:
            if t[i, j].sum() == 1:
                add(2, t[i, j], (i, j))
    return (
        active,
        [
            np.asarray(c).reshape(-1, n)
            for c, n in zip(cuts, [*map(len, active), t.shape[2]])
        ],
        ids,
    )


def _pack(banks, profile, observed, refs):
    active, cuts, keys = _partitions(observed, refs)
    a, b = active
    table = profile["table"][a[:, None], b]
    if np.any(table.sum(-1) < 0.999):
        raise ValueError("The current response table cannot support every live pair")
    return dict(
        active=active,
        cuts=cuts,
        keys=keys,
        table=table,
        left=profile["left"][a],
        right=profile["right"][b],
        outcome=banks[2].center,
    )


def _prior(pack, weights):
    return [
        _normalize(weights[0][..., pack["active"][0]]),
        _normalize(weights[1][..., pack["active"][1]]),
        weights[2].copy(),
    ]


def _parts(p):
    return [p[0], p[1], *p[2]]


def _plan(
    pack,
    p,
    *,
    method="value",
    costs=(1, 1, 1),
    remaining=1,
    exclude=(),
    rng=None,
    min_gain=0.0,
):
    """Exact one-observation expected gain in match utility under the product belief."""
    x, z, y = p
    t = pack["table"]
    l = np.einsum("ijc,j->ic", t, z)
    r = np.einsum("ijc,i->jc", t, x)
    predicted = x @ l
    base = y @ predicted
    best = base.max()
    choices = []
    for slot, w in enumerate(_parts(p)):
        role = min(slot, 2)
        cut = pack["cuts"][role]
        if len(cut) == 0 or costs[role] > remaining:
            continue
        if slot < 2:
            payoff = (l if slot == 0 else r) @ y.T
        else:
            payoff = np.broadcast_to(base, (len(w), len(y))).copy()
            payoff[:, slot - 2] = predicted
        positive = (cut * w) @ payoff
        negative = base - positive
        probability = cut @ w
        gain = positive.max(1) + negative.max(1) - best
        for idx in np.flatnonzero((probability > 1e-8) & (probability < 1 - 1e-8)):
            if (slot, int(idx)) in exclude:
                continue
            prob = float(probability[idx])
            delta = max(0.0, float(gain[idx]))
            balance = min(prob, 1 - prob)
            if method == "value":
                if delta < max(min_gain, 1e-10):
                    continue
                score = delta
            elif method == "entropy":
                score = -prob * np.log2(prob) - (1 - prob) * np.log2(1 - prob)
            elif method == "random":
                score = rng.random()
            else:
                raise ValueError("Unknown policy")
            priority = (
                round(score / costs[role], 13),
                -costs[role],
                balance,
                -slot,
                -int(idx),
            )
            choices.append(
                (priority, slot, int(idx), prob, delta, positive[idx], negative[idx])
            )
    if not choices:
        return None
    _, slot, j, prob, delta, yes, no = max(choices, key=lambda v: v[0])
    w = _parts(p)[slot]
    c = pack["cuts"][min(slot, 2)][j]
    return _Test(
        slot,
        j,
        prob,
        delta,
        int(np.argmax(w * c)),
        int(np.argmax(w * (1 - c))),
        int(_choice(yes)),
        int(_choice(no)),
        costs[min(slot, 2)],
    )


def _update(pack, p, slot, index, answer):
    if type(answer) is not bool:
        raise ValueError("Expected a binary observation")
    a = _parts(p)[slot]
    mask = pack["cuts"][min(slot, 2)][index]
    a[:] = _normalize(a * (mask if answer else 1 - mask))


def _rebuild(state, pack, p, mode="inverse"):
    x, z, y = p
    k = y @ pack["outcome"]
    if mode == "inverse":
        q = _predict(state, x @ pack["left"], z @ pack["right"])
    else:
        q = (
            np.einsum("ni,nj,ijc->nc", x, z, pack["table"], optimize=True)
            @ pack["outcome"]
        )
    return q, k


def _direct(pack, p):
    return _choice(
        np.einsum("ni,nj,ijc,nkc->nk", *p[:2], pack["table"], p[2], optimize=True)
    )


def _batch(p):
    return [a[None] for a in p]


def _probe(pack, representatives, words, test):
    role = min(2, test.slot)
    j, k = pack["keys"][role][test.index]
    a, b, c = representatives
    if role == 0:
        return ResolutionProbe("left", words[0], b[j], c[k])
    if role == 1:
        return ResolutionProbe("right", a[j], words[1], c[k])
    return ResolutionProbe("outcome", a[j], b[k], words[test.slot])


def _limits(budget, costs, minimum):
    if (
        type(budget) is not int
        or not 0 <= budget <= 4
        or not _bounded(costs, 3, 3)
        or any(type(c) is not int or not 1 <= c <= 8 for c in costs)
        or type(minimum) not in (int, float)
        or not 0 <= minimum <= 1
    ):
        raise ValueError(
            "Use a 0..4 budget, three positive integer costs and a 0..1 minimum gain"
        )


def _text_scope(text):
    if not _text(text) or len(text) > 128:
        raise ValueError("Supply a nonempty, versioned scope of at most 128 characters")
    return text


def _replay(pack, p, facts):
    for slot, j, answer in facts:
        _update(pack, p, slot, j, answer)


def _eligible(original, proposed, rank, table, has_evidence):
    return bool(
        has_evidence
        and proposed >= 0
        and proposed == rank == table
        and original != proposed
    )


class ConceptResolver:
    """Construct minimal binary consequence checks from independently verified examples."""

    def __init__(self, operator, *, scope):
        self._scope = _text_scope(scope)
        self._g = ConceptGrounder(operator)
        self._m = self._g._m
        self._memory = {}
        self._epoch = 0
        self._pack = None

    def fit(self, left, right, outcomes, observations, *, controls, equivalent, verify):
        """Reserve named left/right groups exclusively as off-target contexts."""
        if not _bounded(controls, 2, 2) or not all(
            _bounded(c, 1, 8) and all(_text(s) for s in c) for c in controls
        ):
            raise ValueError("Give lists of 1..8 reference texts for the two roles")
        with self._m._lock:
            g = ConceptGrounder(self._g._op)
            groups = (left, right, outcomes)
            report = g.fit(*groups, observations, equivalent=equivalent, verify=verify)
            maps = [
                {s: i for i, group in enumerate(side) for s in group} for side in groups
            ]
            try:
                refs = [tuple(m[v] for v in c) for m, c in zip(maps, controls)]
            except KeyError as e:
                raise ValueError("Unknown reference description") from e
            links = [tuple(m[t] for m, t in zip(maps, row)) for row in observations]
            t = _table(links, tuple(map(len, groups)))
            pack = _pack(g._banks, g._fit, t, refs)
            if not any(len(a) for a in pack["cuts"]):
                raise ValueError("No supported separating question")
            self._binding = _key(
                [
                    "origami.resolve/1",
                    self._scope,
                    g._binding,
                    groups,
                    refs,
                    sorted(set(links)),
                ]
            )
            self._g = g
            self._pack = pack
            self._refs = tuple(
                tuple(side[n][0] for n in range(len(side))) for side in groups
            )
            self._controls = [
                {w for n in ids for w in side[n]} for side, ids in zip(groups, refs)
            ]
            self.clear()
            return dict(
                report,
                questions=[len(c) for c in pack["cuts"]],
                live=[len(a) for a in pack["active"]],
            )

    @property
    def retained(self):
        """Number of verified facts, never a count of stored answer tokens."""
        with self._m._lock:
            return len(self._memory)

    def clear(self):
        """Revoke all in-memory observations without touching the fitted operator."""
        with self._m._lock:
            self._memory.clear()
            self._epoch += 1

    def _ready(self):
        if self._pack is None:
            raise RuntimeError("Fit a concept resolver first")
        self._g._ready()

    def _snapshot(self):
        return self._epoch, tuple(self._m._sites)

    def _guard(self, snapshot):
        self._ready()
        if snapshot != self._snapshot():
            raise RuntimeError("Resolver changed during external check")

    def _priors(self, words):
        from ..learning.trainer import normalize

        if any(
            normalize(words[i]) in {normalize(s) for s in self._controls[i]}
            for i in (0, 1)
        ):
            raise ValueError("Control examples cannot be used as live inputs")
        weights = []
        coords = []
        seen = set()
        for i, col in enumerate(([words[0]], [words[1]], words[2:])):
            raw, z = self._g._encode(i, col, seen)
            weights.append(self._g._banks[i].weights(raw, z)["mix"])
            coords.append(z)
        p = _prior(self._pack, [weights[0][0], weights[1][0], weights[2]])
        reused = []
        for slot, text in enumerate(words):
            for (role, key, j), v in self._memory.items():
                if role == min(slot, 2) and key == text:
                    reused.append((slot, j, v))
        _replay(self._pack, p, reused)
        return p, coords, reused

    def _describe(self, test, words, names):
        side = min(test.slot, 2)
        ids = self._pack["active"][side] if side < 2 else range(len(self._refs[2]))
        return dict(
            probe=_probe(self._pack, self._refs, words, test),
            cost=test.cost,
            slot=test.slot,
            alternatives=[self._refs[side][ids[i]] for i in (test.first, test.second)],
            predicted_yes=test.mass,
            expected_gain=test.value,
            if_yes=names[test.yes] if test.yes >= 0 else None,
            if_no=names[test.no] if test.no >= 0 else None,
        )

    def diagnose(self, left, right, records):
        """Expose competing interpretations and which roles the available questions separate."""
        with self._m._lock:
            self._ready()
            names, views = _case(left, right, records, ())
            p, _, used = self._priors(views[0])
            findings = []
            for slot, w in enumerate(_parts(p)):
                role = min(slot, 2)
                order = np.argsort(-w, kind="stable")
                first, second = order[:2]
                ids = self._pack["active"][role] if role < 2 else range(len(w))
                separating = (
                    self._pack["cuts"][role][:, first]
                    != self._pack["cuts"][role][:, second]
                )
                findings.append(
                    dict(
                        slot=slot,
                        role=("left", "right", "outcome")[role],
                        name=None if slot < 2 else names[slot - 2],
                        hypotheses=[
                            dict(exemplar=self._refs[role][ids[i]], weight=float(w[i]))
                            for i in order[:3]
                        ],
                        other_mass=max(0.0, float(1 - w[order[:3]].sum())),
                        separating_checks=int(separating.sum()),
                        margin=float(w[first] - w[second]),
                    )
                )
            return dict(roles=findings, reused=len(used))

    def plan(self, left, right, records, *, budget=1, costs=(1, 1, 1), min_gain=0.0):
        """Report a single most useful question before making any external calls."""
        with self._m._lock:
            self._ready()
            _limits(budget, costs, min_gain)
            names, views = _case(left, right, records, ())
            p, _, _ = self._priors(views[0])
            test = _plan(
                self._pack, p, costs=costs, remaining=budget, min_gain=min_gain
            )
            if not test or test.value < min_gain:
                return None
            return self._describe(test, views[0], names)

    def prioritize(self, cases, *, limit, min_gain=0.0):
        """Rank up to 512 requests for one unit-cost observation each. Never calls a source."""
        if (
            not _bounded(cases, 1, 512)
            or type(limit) is not int
            or not 0 <= limit <= len(cases)
        ):
            raise ValueError(
                "Use 1..512 cases and a nonnegative review count within the batch"
            )
        with self._m._lock:
            self._ready()
            _limits(1, (1, 1, 1), min_gain)
            if limit == 0:
                return []
            tickets = []
            for i, row in enumerate(cases):
                if not _bounded(row, 3, 3):
                    raise ValueError("Each case needs two inputs and a roster")
                test = self.plan(*row, min_gain=min_gain)
                if test:
                    tickets.append(dict(case=i, **test))
            return sorted(tickets, key=lambda t: -t["expected_gain"])[:limit]

    def resolve(
        self,
        left,
        right,
        records,
        *,
        observe=None,
        verify=None,
        confirm_fact=None,
        budget=1,
        costs=(1, 1, 1),
        min_gain=0.0,
        protect=False,
    ):
        """Observe, reconstruct, then require independent approval for changes and memory."""
        with self._m._lock:
            self._ready()
            if type(protect) is not bool or any(
                v is not None and not callable(v)
                for v in (observe, verify, confirm_fact)
            ):
                raise ValueError("Invalid protection or observer callbacks")
            _limits(budget, costs, min_gain)
            names, views = _case(left, right, records, ())
            words = views[0]
            op = self._g._op
            if protect:
                base = op.compose(left, right, records)["answer"]
                return dict(
                    original=base,
                    answer=base,
                    proposal=None,
                    action="preserve",
                    reason="protected",
                    spent=0,
                    reused=0,
                    stored=0,
                    questions=[],
                    verified=False,
                )
            snapshot = self._snapshot()
            p, (x, z, k), reused = self._priors(words)

            def read(q, keys):
                if (
                    np.linalg.norm(q) < 1e-9
                    or np.min(np.linalg.norm(keys, axis=-1)) < 1e-9
                    or len(np.unique(keys[0], axis=0)) != len(names)
                ):
                    return -1, None
                trace, _ = _route(self._m, list(names), q, keys)
                token = trace["answers"][0]
                return (names.index(token) if token in names else -1), trace

            b, original_trace = read(_predict(op._state, x, z), k[None])
            original = names[b] if b >= 0 else None
            asked = []
            fresh = []
            spent = 0
            if original_trace is not None:
                while observe is not None and spent < budget:
                    test = _plan(
                        self._pack,
                        p,
                        costs=costs,
                        remaining=budget - spent,
                        min_gain=min_gain,
                    )
                    if not test or test.value < min_gain:
                        break
                    item = self._describe(test, words, names)
                    spent += test.cost
                    answer = observe(item["probe"])
                    self._guard(snapshot)
                    if answer is not None and type(answer) is not bool:
                        raise ValueError(
                            "Return True, False or None for an observation"
                        )
                    asked.append(dict(item, answer=answer))
                    if answer is None:
                        break
                    _update(self._pack, p, test.slot, test.index, answer)
                    fresh.append(
                        (
                            (min(2, test.slot), words[test.slot], test.index),
                            answer,
                            item["probe"],
                        )
                    )
            q, keys = _rebuild(op._state, self._pack, _batch(p))
            proposed, trace = read(q, keys)
            pred = names[proposed] if proposed >= 0 else None
            rank = int(_choice(_score(q, keys))[0])
            table = int(_direct(self._pack, _batch(p))[0])
            supported = bool(
                (reused or fresh)
                and original_trace is not None
                and proposed >= 0
                and proposed == rank == table
            )
            verified = False
            if supported and verify is not None:
                verified = (
                    verify(left, right, dict(zip(names, words[2:])), pred) is True
                )
                self._guard(snapshot)
            stored = 0
            if (
                verified
                and fresh
                and confirm_fact is not None
                and len(self._memory) + len(fresh) <= 512
            ):
                accepted = all(
                    confirm_fact(probe, v) is True for key, v, probe in fresh
                )
                self._guard(snapshot)
                if accepted:
                    self._memory.update({key: v for key, v, probe in fresh})
                    stored = len(fresh)
                    self._epoch += 1
            changed = verified and _eligible(b, proposed, rank, table, supported)
            reason = (
                "no usable observation"
                if not (fresh or reused)
                else (
                    "unsupported proposal"
                    if not supported
                    else (
                        "independent approval missing"
                        if not verified
                        else "verified change" if changed else "already correct"
                    )
                )
            )
            return dict(
                answer=pred if changed else original,
                original=original,
                proposal=pred,
                action="repair" if changed else "preserve",
                reason=reason,
                verified=verified,
                spent=spent,
                reused=len(reused),
                stored=stored,
                questions=asked,
                trace=trace,
                original_trace=original_trace,
                direct=names[rank] if rank >= 0 else None,
                neighbor=names[table] if table >= 0 else None,
            )

    def save(self, path):
        """Save a private, non-overwriting fact ledger. Contains observed source text."""
        import os

        with self._m._lock:
            self._ready()
            data = dict(
                binding=self._binding,
                facts=[[*key, v] for key, v in self._memory.items()],
            )
            blob = json.dumps(
                dict(data=data, digest=_key(data)), ensure_ascii=False
            ).encode()
            if len(blob) > 2_000_000:
                raise ValueError("Oversized fact file")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
            return len(data["facts"])

    def load(self, path, *, confirm_fact):
        """Recheck every fact independently before restoring into empty memory."""
        with self._m._lock:
            self._ready()
            snap = self._snapshot()
            file = Path(path)
            if (
                self._memory
                or not callable(confirm_fact)
                or not file.is_file()
                or file.stat().st_size > 2_000_000
            ):
                raise ValueError("Need an empty memory, bounded file and a verifier")
            doc = json.loads(file.read_text("utf-8"))
            data = doc.get("data") if isinstance(doc, dict) else None
            if (
                not isinstance(data, dict)
                or data.get("binding") != self._binding
                or doc.get("digest") != _key(data)
                or not _bounded(data.get("facts"), 0, 512)
            ):
                raise ValueError("Invalid or out-of-scope ledger")
            pending = {}
            masks = {}
            for row in data["facts"]:
                if not _bounded(row, 4, 4):
                    raise ValueError("Invalid observation")
                role, text, j, v = row
                if (
                    type(role) is not int
                    or role not in range(3)
                    or not _text(text)
                    or type(j) is not int
                    or j not in range(len(self._pack["cuts"][role]))
                    or type(v) is not bool
                    or (role, text, j) in pending
                ):
                    raise ValueError("Invalid or duplicate fact")
                cut = self._pack["cuts"][role][j]
                possible = masks.setdefault((role, text), np.ones_like(cut))
                possible *= cut if v else 1 - cut
                if not possible.any():
                    raise ValueError("Inconsistent fact set")
                probe = _probe(
                    self._pack,
                    self._refs,
                    [text] * 3,
                    _Test(role, j, 0.0, 0.0, 0, 0, 0, 0, 0),
                )
                if confirm_fact(probe, v) is not True:
                    raise ValueError("Fact failed independent review")
                self._guard(snap)
                pending[role, text, j] = v
            self._memory = pending
            self._epoch += 1
            return len(pending)
