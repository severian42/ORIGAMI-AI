"""Active identification of a finite, signed additive relation code."""

from __future__ import annotations
from functools import lru_cache
from itertools import combinations, permutations, product, islice
import numpy as np


def _bounded(x, n):
    if isinstance(x, (str, bytes)):
        raise ValueError("Use a sequence of relation names")
    try:
        values = tuple(islice(x, n + 1))
    except TypeError as exc:
        raise ValueError("Expected an iterable") from exc
    if len(values) > n or not values:
        raise ValueError("Empty or oversized sequence")
    return values


def _split(row, ids):
    out = {}
    for i in ids:
        out.setdefault(int(row[i]), []).append(i)
    return tuple(tuple(g) for g in out.values())


class RelationSpace:
    """A list of possible encodings. Each maps names to distinct signed unit vectors.

    Compose by adding all vectors and taking the component-wise sign once at the end.
    Only complete ternary grids up to three dimensions are supported.
    """

    def __init__(self, candidates):
        mappings = _bounded(candidates, 512)
        if any(not isinstance(m, dict) for m in mappings):
            raise ValueError("Each hypothesis must be a mapping")
        names = tuple(mappings[0])
        if len(names) not in (3, 9, 27) or any(
            not isinstance(x, str) or not x.strip() or x != x.strip() or len(x) > 100
            for x in names
        ):
            raise ValueError("Use distinct named relations on a complete ternary grid")
        width = {3: 1, 9: 2, 27: 3}[len(names)]
        expected = set(product((-1, 0, 1), repeat=width))
        matrix = []
        for m in mappings:
            if set(m) != set(names):
                raise ValueError("Hypothesis keys differ")
            grid = [_bounded(m[k], width) for k in names]
            if (
                any(type(i) is not int for v in grid for i in v)
                or set(grid) != expected
            ):
                raise ValueError("Expected a bijection onto a complete signed grid")
            matrix.append(grid)
        self.names = names
        self._index = {name: i for i, name in enumerate(names)}
        self._vectors = np.asarray(matrix, dtype=np.int16)
        self._vectors.flags.writeable = False
        self._powers = 3 ** np.arange(width, dtype=np.int32)
        self._decode = np.argsort((self._vectors + 1) @ self._powers, axis=1)
        self._decode.flags.writeable = False
        self._all = tuple(range(len(matrix)))

    @classmethod
    def compass(cls, inverse):
        """Nine anonymous symbols. Require four inverse pairs and one neutral symbol."""
        if (
            not isinstance(inverse, dict)
            or len(inverse) != 9
            or any(
                not isinstance(k, str) or not isinstance(v, str) or inverse.get(v) != k
                for k, v in inverse.items()
            )
        ):
            raise ValueError("Supply a reversible nine-symbol vocabulary")
        pairs = [(a, b) for a, b in inverse.items() if a < b]
        if len(pairs) != 4:
            raise ValueError("Expected four reversal pairs")
        origin = next(k for k, v in inverse.items() if k == v)
        basis = ((-1, -1), (-1, 0), (-1, 1), (0, -1))
        # Quotient the eight signed permutations of the two coordinate axes.
        seen = set()
        worlds = []
        for p in permutations(basis):
            for signs in product((-1, 1), repeat=4):
                h = tuple((s * x, s * y) for s, (x, y) in zip(signs, p))
                if h in seen:
                    continue
                for u, v in product((-1, 1), repeat=2):
                    seen.add(tuple((u * x, v * y) for x, y in h))
                    seen.add(tuple((u * y, v * x) for x, y in h))
                m = {origin: (0, 0)}
                for (a, b), (x, y) in zip(pairs, h):
                    m[a] = (x, y)
                    m[b] = (-x, -y)
                worlds.append({k: m[k] for k in sorted(m)})
        return cls(worlds)

    def __len__(self):
        return len(self._all)

    def _ids(self, path):
        p = _bounded(path, 256)
        if any(not isinstance(k, str) or k not in self._index for k in p):
            raise ValueError("Unknown relation")
        return tuple(self._index[k] for k in p)

    def _answers(self, ix):
        vec = np.sign(self._vectors[:, ix].sum(axis=1))
        return self._decode[np.arange(len(self)), (vec + 1) @ self._powers]

    def session(self, *, queries=None, targets=None):
        """Create an isolated learner. Default targets are all available two-input probes."""
        return CompositionSession(self, queries, targets)


class CompositionSession:
    """Trusted observations shrink a private set of hypotheses. Contradictions fail closed."""

    def __init__(self, space, queries, targets):
        self.space = space
        questions = combinations(space.names, 2) if queries is None else queries
        self._questions = tuple(space._ids(q) for q in _bounded(questions, 512))
        if len(set(self._questions)) != len(self._questions):
            raise ValueError("Repeated probe")
        self._q = np.stack([space._answers(q) for q in self._questions])
        self._t = (
            self._q
            if targets is None
            else np.stack(
                [space._answers(space._ids(q)) for q in _bounded(targets, 512)]
            )
        )
        self._ids = space._all
        self._trace = []
        self._pending = None
        self._asked = set()
        self._blocked = False

    @property
    def remaining(self):
        return len(self._ids)

    @property
    def trace(self):
        return tuple(dict(r) for r in self._trace)

    @property
    def blocked(self):
        return self._blocked

    def _names(self, indices):
        return tuple(self.space.names[i] for i in indices)

    @property
    def resolved(self):
        if self._blocked:
            return False
        values = self._t[:, list(self._ids)]
        return bool((values == values[:, :1]).all())

    def _groups(self, ids):
        # Probes inducing identical partitions are interchangeable at this node.
        seen = set()
        for j, row in enumerate(self._q):
            if j in self._asked:
                continue
            g = _split(row, ids)
            if len(g) > 1 and g not in seen:
                seen.add(g)
                yield j, g

    def ask(self, policy="minimax"):
        """Request one separating observation. Exhaustive minimax is bounded to small spaces."""
        if policy not in ("minimax", "greedy", "first"):
            raise ValueError("Unknown policy")
        if self._blocked:
            raise ValueError(
                "A verified response contradicted every remaining encoding"
            )
        if self._pending is not None:
            return self._names(self._questions[self._pending])
        if self.resolved:
            return None
        targets = self._t

        def score(g):
            return max(map(len, g)), sum(len(v) ** 2 for v in g)

        choices = sorted(self._groups(self._ids), key=lambda pair: score(pair[1]))
        if not choices:
            return None
        if policy == "first":
            j = min(q for q, _ in choices)
        elif policy == "greedy":
            j = choices[0][0]
        else:
            if self.remaining > 64 or len(self._questions) > 64:
                raise ValueError("Use greedy beyond 64 encodings or probes")
            nodes = 0

            @lru_cache(None)
            def solve(active, h):
                nonlocal nodes
                nodes += 1
                if nodes > 20000:
                    raise ValueError("Search limit exceeded. Use greedy.")
                r = targets[:, list(active)]
                if (r == r[:, :1]).all():
                    return -1
                if h <= 0:
                    return None
                for j, parts in sorted(
                    self._groups(active), key=lambda pair: score(pair[1])
                ):
                    if all(
                        solve(part, h - 1) is not None
                        for part in sorted(parts, key=len, reverse=True)
                    ):
                        return j
                return None

            for depth in range(1, 9):
                j = solve(self._ids, depth)
                if j is not None:
                    break
            else:
                raise ValueError("No guaranteed plan within eight probes. Use greedy.")
        self._pending = j
        return self._names(self._questions[j])

    def observe(self, path, answer):
        """Register a verified answer, or None to charge a deferral with no elimination."""
        ix = self.space._ids(path)
        if self._blocked:
            raise ValueError("Session blocked by a contradiction")
        if self._pending is not None and self._questions[self._pending] != ix:
            raise ValueError("Answer the pending question first")
        if len(self._trace) >= 512:
            raise ValueError("Observation budget exhausted")
        before = self.remaining
        if answer is not None:
            if not isinstance(answer, str) or answer not in self.space._index:
                raise ValueError("Unknown response")
            r = self.space._answers(ix)
            self._ids = tuple(i for i in self._ids if r[i] == self.space._index[answer])
            self._blocked = not self._ids
        if ix in self._questions:
            self._asked.add(self._questions.index(ix))
        self._pending = None
        self._trace.append(
            dict(
                path=self._names(ix), answer=answer, before=before, after=self.remaining
            )
        )
        return self

    def teach(self, verify, *, budget, policy="minimax"):
        """Spend at most budget additional external reviews. A missing review still costs one."""
        if (
            not callable(verify)
            or type(budget) != int
            or not 0 <= budget <= 512 - len(self._trace)
        ):
            raise ValueError("Use a verifier and a bounded review budget")
        for _ in range(budget):
            q = self.ask(policy)
            if q is None:
                break
            try:
                answer = verify(q)
                if answer is not None and (
                    not isinstance(answer, str) or answer not in self.space._index
                ):
                    raise ValueError("Verifier must return a known symbol or None")
            except Exception:
                self.observe(q, None)
                raise
            self.observe(q, answer)
            if self._blocked:
                break
        return self

    def alternatives(self, path):
        """One witness encoding ID per possible answer. No answer on conflict."""
        r = self.space._answers(self.space._ids(path))
        out = {}
        for i in self._ids:
            out.setdefault(self.space.names[r[i]], i)
        return out

    def compose(self, path):
        """Return only an answer that survives every consistent encoding."""
        choices = self.alternatives(path)
        return next(iter(choices)) if len(choices) == 1 else None

    def compile(self):
        """Freeze one hypothesis only after all rival encodings are eliminated."""
        if self._blocked or self.remaining != 1:
            raise ValueError("Resolve the complete code before compilation")
        return RelationCode(self.space, self._ids[0])


class RelationCode:
    """Resolved additive receiver. The coordinate axes are a convention, not an identified frame."""

    def __init__(self, space, idx):
        self.names = space.names
        self._index = space._index.copy()
        self._vectors = space._vectors[idx].copy()
        self._decode = space._decode[idx].copy()
        self._powers = space._powers

    def coordinates(self):
        return {
            name: tuple(map(int, vec)) for name, vec in zip(self.names, self._vectors)
        }

    def predict(self, paths):
        """Integer-coded paths with -1 right padding. Return -1 for an empty path."""
        q = np.asarray(paths)
        if (
            q.dtype.kind not in "iu"
            or q.ndim != 2
            or not 1 <= q.shape[0] <= 200000
            or not 1 <= q.shape[1] <= 256
            or q.size > 5000000
            or np.min(q) < -1
            or np.max(q) >= len(self.names)
            or np.any((q[:, :-1] == -1) & (q[:, 1:] != -1))
        ):
            raise ValueError("Provide complete, bounded, right-padded index paths")
        total = (self._vectors[q] * (q != -1)[:, :, None]).sum(1)
        return np.where(
            q[:, 0] == -1, -1, self._decode[(np.sign(total) + 1) @ self._powers]
        )

    def compose(self, path):
        p = _bounded(path, 256)
        if any(not isinstance(k, str) or k not in self._index for k in p):
            raise ValueError("Unknown relation")
        return self.names[self.predict([[self._index[k] for k in p]])[0]]
