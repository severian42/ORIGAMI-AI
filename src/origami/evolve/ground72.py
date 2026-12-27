"""Local capability repair from frozen features and independently verified responses."""

from dataclasses import dataclass
import numpy as np
from .engram import _finite
from .operator71 import _predict


def _unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return _finite(x / np.maximum(n, 1e-10))


def _prob(x, beta):
    a = np.exp(beta * (x - x.max(axis=-1, keepdims=True)))
    return _finite(a / a.sum(-1, keepdims=True))


def _choice(scores):
    best = np.argmax(scores, axis=-1)
    return np.where((scores == scores.max(-1, keepdims=True)).sum(-1) == 1, best, -1)


def _score(q, k):
    return _finite(np.einsum("nd,nkd->nk", _unit(q), _unit(k)))


class _Bank:
    """Same labels and same examples for latent, pooled and discriminative views."""

    def __init__(self, raw, latent, classes):
        c = np.asarray(classes)
        if (
            c.ndim != 1
            or len(c) != len(raw)
            or len(c) != len(latent)
            or not 4 <= len(c) <= 512
            or c.dtype.kind not in "iu"
            or c.min() != 0
            or not 1 <= c.max() < 64
            or np.bincount(c.astype(int)).min() < 2
        ):
            raise ValueError(
                "Need 2..64 supported groups and at least two examples each"
            )
        one = np.eye(int(c.max()) + 1)[c]
        means = one.T / one.sum(0)[:, None]
        self.center = _finite(means @ latent)
        self.raw0 = raw.mean(0, dtype=np.float64)
        x = _unit(raw - self.raw0)
        self.raw_axes = _unit(means @ x)
        gram = x @ x.T
        gram.flat[:: len(x) + 1] += 0.35
        self.ridge = x.T @ np.linalg.solve(gram, one)
        self.raw_axes = self.raw_axes.astype("f")
        self.ridge = self.ridge.astype("f")

    def weights(self, raw, z):
        x = _unit(raw - self.raw0)
        raw_score = x @ self.raw_axes.T
        ridge = x @ self.ridge
        latent = z @ _unit(self.center).T
        mix = 0.14 * raw_score + 0.76 * ridge + 0.10 * latent
        return dict(
            raw=_prob(raw_score, 15),
            ridge=_prob(ridge, 15),
            latent=_prob(latent, 15),
            mix=_prob(mix, 15),
        )


def _table(links, shape):
    y = np.zeros(shape)
    idx = np.asarray(links)
    if (
        idx.ndim != 2
        or idx.shape[1] != 3
        or not 4 <= len(idx) <= 4096
        or idx.dtype.kind not in "iu"
        or (idx < 0).any()
        or (idx >= shape).any()
    ):
        raise ValueError("Invalid verified observations")
    y[tuple(idx.T)] = 1.0
    observed = y.sum(-1)
    if (observed > 1).any():
        raise ValueError("Conflicting outcomes within a concept pair")
    if min(observed.sum(0).min(), observed.sum(1).min()) < 2 or not y.sum((0, 1)).all():
        raise ValueError(
            "Each concept needs two distinct partners and every outcome needs support"
        )
    return y


def _complete(table):
    """Conventional two-sided neighborhood estimate from overlapping rated cells."""

    def estimate(x):
        mask = x.sum(-1)
        overlap = mask @ mask.T
        flat = x.reshape(len(x), -1)
        agreement = (flat @ flat.T) / np.maximum(overlap, 1)
        sim = np.where(overlap >= 2, np.exp(12 * (agreement - 1)), 0)
        np.fill_diagonal(sim, 0)
        weighted = np.einsum("ij,jkt->ikt", sim, x)
        return weighted / np.maximum(weighted.sum(-1, keepdims=True), 1e-9)

    guess = estimate(table) + estimate(table.swapaxes(0, 1)).swapaxes(0, 1)
    return np.where(
        table.sum(-1, keepdims=True) > 0,
        table,
        guess / np.maximum(guess.sum(-1, keepdims=True), 1e-9),
    )


def _inverse(state, table, x, z, outcome, steps=3):
    """Conditional ridge correction in the observable row space of a frozen operator."""
    if state["aligned"][0]:
        raise ValueError("Grounding requires a separately affine operator")
    anchors = [x.copy(), z.copy()]
    values = [x.copy(), z.copy()]
    d = x.shape[1]
    history = []
    i, j, k = np.where(table)

    def err():
        return float(
            np.mean((_predict(state, values[0][i], values[1][j]) - outcome[k]) ** 2)
        )

    history.append(err())
    for _ in range(steps):
        for side, t in enumerate([table, table.swapaxes(0, 1)]):
            partner = values[1 - side]

            def response(a, b):
                return _predict(state, b, a) if side else _predict(state, a, b)

            probes = np.vstack((np.zeros(d), np.eye(d)))
            observed = response(
                np.repeat(probes, len(partner), 0), np.tile(partner, (len(probes), 1))
            ).reshape(d + 1, len(partner), d)
            # For a fixed partner outputs are affine. Compute the exact linear part.
            jac = (observed[1:] - observed[0]).transpose(1, 2, 0)
            for g, anchor in enumerate(anchors[side]):
                partner_ids, targets = np.where(t[g])
                a = jac[partner_ids].reshape(-1, d)
                b = (outcome[targets] - observed[0, partner_ids]).reshape(-1)
                gram = a.T @ a
                reg = max(1e-8, 0.04 * gram.trace())
                delta = np.linalg.solve(gram + np.eye(d) * reg, a.T @ (b - a @ anchor))
                values[side][g] = anchor + delta / max(
                    1.0, np.linalg.norm(delta) / 0.65
                )
        history.append(err())
    return _finite(values[0]), _finite(values[1]), history


def _profile(state, banks, links):
    t = _table(links, tuple(len(b.center) for b in banks))
    x, z, y = [b.center for b in banks]
    l, r, history = _inverse(state, t, x, z, y)
    return dict(left=l, right=r, table=_complete(t), loss=history)


def _pieces(state, banks, profile, views, x, z, keys):
    """All information here is available before reading any evaluation labels."""
    wx, wz, wy = views
    cx, cz, cy = [b.center for b in banks]
    a = wx["mix"] @ cx
    b = wz["mix"] @ cz
    kg = wy["mix"] @ cy
    dx = wx["mix"] @ (profile["left"] - cx)
    dz = wz["mix"] @ (profile["right"] - cz)
    # Marginalize the conventional neighbor predictor instead of assuming known IDs.
    pred = {}
    for mode in ("ridge", "raw", "latent", "mix"):
        p = np.einsum(
            "bi,bj,ijc->bc", wx[mode], wz[mode], profile["table"], optimize=True
        )
        if mode == "ridge":
            rival = p @ cy
        pred[mode] = np.einsum("bi,bki->bk", p, wy[mode])
    all_scores = []
    for inv in [0, 1]:
        for right in [0, 1]:
            for left in [0, 1]:
                q = _predict(
                    state, (a if left else x) + inv * dx, (b if right else z) + inv * dz
                )
                if not inv and not right and not left:
                    base = q
                if inv and right and left:
                    repair = q
                all_scores.append(_score(q, keys))
                all_scores.append(_score(q, kg))
    # Bit flags 1=outcome, 2=first input, 4=context, 8=conditional inverse.
    scores = np.stack(all_scores, axis=1)
    pred.update(base=scores[:, 0], center=scores[:, 7], inverse=scores[:, 15])
    for mode in ("raw", "ridge", "latent"):
        pred["center_" + mode] = _score(
            _predict(state, wx[mode] @ cx, wz[mode] @ cz), wy[mode] @ cy
        )
    # Scores are not probabilities of correctness. Agreement drives selective routing.
    p = pred["mix"]
    idx = _choice(pred["inverse"])
    alt = _choice(p)
    evidence = np.minimum(np.max(wx["mix"], -1), np.max(wz["mix"], -1))
    endpoint = wy["mix"].max(-1).min(-1)
    common = np.minimum(evidence, endpoint)
    support = np.minimum(common, p.max(-1))
    ridge_support = np.minimum(np.max(wx["ridge"], -1), np.max(wz["ridge"], -1))
    ok = (idx >= 0) & (alt == idx) & (p.max(-1) > 0)
    strength = np.where(
        ok & (_choice(pred["ridge"]) == idx), np.minimum(support, ridge_support), -1.0
    )
    return dict(
        scores=scores,
        programs=pred,
        base=base,
        repair=repair,
        grounded_keys=kg,
        rival=rival,
        rival_keys=wy["ridge"] @ cy,
        support=strength,
        confidence=common,
        conventional=np.where(alt >= 0, support, -1.0),
        ridge_support=ridge_support,
    )


def _minimal(decisions, target):
    """Inclusion-minimal sufficient interventions for a proposed direct choice."""
    if target < 0:
        return []
    sets = []
    for mask in range(16):
        if decisions[mask] == target and not any(
            (mask & prev) == prev for prev in sets
        ):
            sets.append(mask)
    return sets


def _diagnose(scores, native, target):
    if target < 0 or target == native:
        return dict(status="preserve", paths=[])
    labels = ("outcome", "left", "right", "operator")
    sets = _minimal(_choice(scores), target)
    paths = [
        (
            ["receiver"]
            if mask == 0
            else [key for j, key in enumerate(labels) if mask & (1 << j)]
        )
        for mask in sets
    ]
    return dict(
        status=(
            "unresolved"
            if not paths
            else (
                "ambiguous"
                if len(paths) > 1
                else "single" if len(paths[0]) == 1 else "joint"
            )
        ),
        paths=paths,
    )


@dataclass(frozen=True)
class _Gate:
    threshold: float
    enabled: bool
    reason: str


def _choose(baseline, proposed, support, truth, minimum):
    """Place the cutoff above all observed harmful or futile changes."""
    changed = (proposed >= 0) & (baseline != proposed) & (support >= 0)
    bad = changed & (proposed != truth)
    threshold = max(0.9, float(support[bad].max(initial=0)))
    accept = changed & (support > threshold)
    enabled = int(accept.sum()) >= minimum
    return _Gate(
        threshold,
        enabled,
        "pending independent confirmation" if enabled else "insufficient safe changes",
    )


def _screen(gate, base, proposed, support):
    if not gate.enabled:
        return base.copy()
    return np.where((proposed >= 0) & (support > gate.threshold), proposed, base)


def _confirm(gate, baseline, proposed, support, truth, minimum):
    if not gate.enabled:
        return gate
    out = _screen(gate, baseline, proposed, support)
    changed = out != baseline
    if np.any(changed & (out != truth)):
        return _Gate(
            gate.threshold, False, "confirmation regression or failed correction"
        )
    if int(changed.sum()) < minimum:
        return _Gate(gate.threshold, False, "insufficient confirmation")
    return _Gate(gate.threshold, True, "confirmed")


def _concepts(weights, mode):
    return np.column_stack([_choice(w[mode]) for w in weights])


def _stable(views):
    ids = np.stack(views)
    return ((ids >= 0) & (ids == ids[:1])).all(axis=(0, 2))


def _agreement(primary, proposals, supports):
    """Only a common answer under independently supplied changes is actionable."""
    ok = primary >= 0
    for choice, support in zip(proposals, supports, strict=True):
        ok = ok & (choice == primary) & (support > 0)
    return np.where(ok, 1.0, -1.0)


def _bounded(value, lo, hi):
    return isinstance(value, (tuple, list)) and lo <= len(value) <= hi


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 32768


def _case(left, right, records, witnesses):
    if (
        not isinstance(records, dict)
        or not 2 <= len(records) <= 8
        or not all(_text(k) and len(k) <= 64 for k in records)
    ):
        raise ValueError("Expected 2..8 named outcome descriptions")
    if not _bounded(witnesses, 0, 2) or len(witnesses) == 1:
        raise ValueError("Supply zero or two aligned restatements")
    views = []
    for item in [(left, right, records), *witnesses]:
        if (
            not _bounded(item, 3, 3)
            or not isinstance(item[2], dict)
            or item[2].keys() != records.keys()
        ):
            raise ValueError("Restatements need the same outcome names")
        words = [*item[:2], *[item[2][k] for k in records]]
        if not all(_text(t) for t in words):
            raise ValueError("Invalid description")
        views.append(words)
    return tuple(records), views


def _verified_groups(groups, observations, equivalent, verify):
    if (
        not callable(equivalent)
        or not callable(verify)
        or not _bounded(observations, 4, 4096)
    ):
        raise ValueError("Supply 4..4096 observations and two verifiers")
    maps = []
    for role, sets in zip(("left", "right", "outcome"), groups, strict=True):
        if (
            not _bounded(sets, 2, 64)
            or not all(_bounded(g, 2, 512) for g in sets)
            or sum(map(len, sets)) > 512
        ):
            raise ValueError(
                "Need 2..64 concepts with 2+ examples each, at most 512 per role"
            )
        mapping = {}
        for i, g in enumerate(sets):
            if not all(_text(t) for t in g):
                raise ValueError("Invalid teaching text")
            for t in g:
                if t in mapping:
                    raise ValueError("Duplicate teaching text")
                if t != g[0] and equivalent(role, g[0], t) is not True:
                    raise ValueError("Unverified concept membership")
                mapping[t] = i
        maps.append(mapping)
    links = []
    for obs in observations:
        if not _bounded(obs, 3, 3) or not all(
            _text(t) and t in m for t, m in zip(obs, maps)
        ):
            raise ValueError("Responses must refer to known examples in role order")
        if verify(*obs) is not True:
            raise ValueError("Unverified response")
        links.append(tuple(m[t] for m, t in zip(maps, obs)))
    _table(links, tuple(len(x) for x in groups))
    return maps, links


class ConceptGrounder:
    """Opt-in local repair of a fitted RelationalOperator. Disabled until independent checks pass."""

    def __init__(self, operator):
        from .operator71 import RelationalOperator

        if not isinstance(operator, RelationalOperator):
            raise TypeError("Expected a RelationalOperator")
        self._op = operator
        self._m = operator._m
        self._banks = None
        self.disable()

    def disable(self):
        """Immediately stop changing answers. The frozen operator is independent."""
        with self._m._lock:
            self._gate = _Gate(1.0, False, "not authorized")
            self._scope = None

    def _stamp(self):
        from .latent70 import _fingerprint

        self._op._check()
        return _fingerprint(self._op._state, self._op._id)

    def _ready(self):
        if self._banks is None:
            raise RuntimeError("Fit verified concepts first")
        if self._stamp() != self._binding:
            raise ValueError("Operator changed, fit a new grounding")
        if not self._m._sites:
            raise ValueError("Calibrate the composer first")

    def _encode(self, slot, words, seen=None):
        from .attention70 import features

        m = self._m
        raw = features(m._n, m._inputs(words, seen))
        return raw, m._skills[self._op._names[slot]].project(raw)

    def fit(self, left, right, outcomes, observations, *, equivalent, verify):
        """Fit from three lists of text groups and independently verified text triples."""
        from .job import _key

        with self._m._lock:
            stamp = self._stamp()
            maps, links = _verified_groups(
                (left, right, outcomes), observations, equivalent, verify
            )
            seen = set()
            banks = [
                _Bank(*self._encode(i, list(group), seen), list(group.values()))
                for i, group in enumerate(maps)
            ]
            fit = _profile(self._op._state, banks, links)
            if stamp != self._stamp():
                raise ValueError("Operator changed while verifying")
            self._seen = {_key(v) for v in seen}
            self._binding = stamp
            self._banks, self._fit = banks, fit
            self.disable()
            return dict(
                concepts=[len(b.center) for b in banks],
                pairs=len(set(links)),
                loss=list(fit["loss"]),
                enabled=False,
            )

    def _inspect(self, names, views):
        from .operator71 import _route

        self._ready()
        result = []
        ids = []
        seen = set()
        for words in views:
            xz = []
            w = []
            for i, col in enumerate(([words[0]], [words[1]], words[2:])):
                raw, z = self._encode(i, col, seen)
                if i == 2:
                    raw, z = raw[None], z[None]
                xz.append(z)
                w.append(self._banks[i].weights(raw, z))
            ids.append(_concepts(w, "mix"))
            if not result:
                original_keys = xz[-1]
            result.append(_pieces(self._op._state, self._banks, self._fit, w, *xz))
        first = result[0]

        def route(q, k):
            if min(np.linalg.norm(q), np.linalg.norm(k, axis=-1).min()) < 1e-9 or len(
                np.unique(k[0], axis=0)
            ) != len(names):
                return -1, None
            trace, _ = _route(self._m, list(names), q, k)
            token = trace["answers"][0]
            return (names.index(token) if token in names else -1), trace

        # Grounding changes only the second, temporary write.
        base, initial = route(first["base"], original_keys)
        proposed, trace = route(first["repair"], first["grounded_keys"])
        direct = [int(_choice(r["programs"]["inverse"])[0]) for r in result]
        evidence = [float(r["support"][0]) for r in result]
        score = (
            (evidence[0] if proposed >= 0 and proposed == direct[0] else -1.0)
            if len(views) == 1
            else float(_agreement(np.asarray(proposed), direct, evidence))
        )
        stable = bool(_stable(ids)[0]) if len(views) > 1 else None
        if initial is None or trace is None or stable is False:
            score = -1.0
        return dict(
            original=names[base] if base >= 0 else None,
            proposal=names[proposed] if proposed >= 0 else None,
            diagnosis=_diagnose(first["scores"][0], base, proposed),
            support=score,
            evidence=evidence,
            concepts=[i[0].tolist() for i in ids],
            stable=stable,
            direct=[names[i] if i >= 0 else None for i in direct],
            counterfactuals=first["scores"][0].tolist(),
            initial=initial,
            trace=trace,
            names=list(names),
        )

    def inspect(self, left, right, records, *, witnesses=()):
        """Measure the original and proposed native answers. Never authorize a change."""
        with self._m._lock:
            return self._inspect(*_case(left, right, records, witnesses))

    def _validation(self, rows, verify, used, scope):
        from .job import _key

        if not _bounded(rows, 3, 512):
            raise ValueError("Need 3..512 cases per validation split")
        data = []
        cases = set()
        words = set()
        for row in rows:
            if not _bounded(row, 4, 5):
                raise ValueError(
                    "Expected left, right, records, answer and optional witnesses"
                )
            x, z, records, y = row[:4]
            names, views = _case(x, z, records, row[4] if len(row) == 5 else ())
            spec = (names, len(views), tuple(self._m._sites))
            if scope is not None and spec != scope:
                raise ValueError("Inconsistent receiver or evidence mode")
            scope = spec
            if y not in names or not all(
                verify(a, b, dict(zip(names, labels)), y) is True
                for a, b, *labels in views
            ):
                raise ValueError("Unverified audit answer")
            key = tuple(views[0][:2])
            if key in cases:
                raise ValueError("Repeated primary question")
            cases.add(key)
            words.update(t for view in views for t in view)
            data.append((names, views, names.index(y)))
        seen = set()
        ordered = sorted(words)
        for j in range(0, len(ordered), 512):
            self._m._inputs(ordered[j : j + 512], seen)
        tags = {_key(v) for v in seen}
        if tags & used:
            raise ValueError("Overlap across teaching or verification splits")
        used.update(tags)
        values = []
        for names, views, y in data:
            rec = self._inspect(names, views)
            b, p = [
                names.index(rec[k]) if rec[k] is not None else -1
                for k in ("original", "proposal")
            ]
            values.append([b, p, rec["support"], y])
        return tuple(map(np.array, zip(*values))), scope

    def calibrate(self, development, confirmation, protected, *, verify):
        """Authorize one specific name layout and evidence mode, with a separate retention veto."""
        with self._m._lock:
            self.disable()
            self._ready()
            if not callable(verify):
                raise ValueError("Need an independent answer verifier")
            used = set(self._seen)
            dev, scope = self._validation(development, verify, used, None)
            candidate = (
                _choose(*dev, 3)
                if scope[1] == 1
                else _confirm(_Gate(0.0, True, "development"), *dev, 3)
            )
            check, _ = self._validation(confirmation, verify, used, scope)
            gate = _confirm(candidate, *check, 3)
            retention, _ = self._validation(protected, verify, used, scope)
            b, p, h, y = retention
            out = _screen(gate, b, p, h)
            if not (b == y).any():
                gate = _Gate(gate.threshold, False, "no correct protected answers")
            elif ((b != out) & (out != y)).any():
                gate = _Gate(gate.threshold, False, "protected veto")
            self._ready()
            self._gate, self._scope = gate, scope
            return dict(
                enabled=gate.enabled,
                threshold=gate.threshold,
                reason=gate.reason,
                protected_correct=int((b == y).sum()),
                protected_losses=int(((b == y) & (out != y)).sum()),
                confirmation_changes=int(
                    (_screen(candidate, *check[:3]) != check[0]).sum()
                ),
            )

    def decide(self, left, right, records, *, witnesses=(), protect=False):
        """Preserve by default. A protected request always bypasses the proposal."""
        if type(protect) is not bool:
            raise TypeError("protect must be boolean")
        with self._m._lock:
            self._ready()
            names, views = _case(left, right, records, witnesses)
            scope = (names, len(views), tuple(self._m._sites))
            if protect or not self._gate.enabled or self._scope != scope:
                rec = self._op.compose(left, right, records)
                reason = (
                    "protected"
                    if protect
                    else (
                        "outside calibration"
                        if self._gate.enabled
                        else self._gate.reason
                    )
                )
                return dict(
                    answer=rec["answer"],
                    original=rec["answer"],
                    action="preserve",
                    reason=reason,
                    trace=rec["trace"],
                )
            r = self._inspect(names, views)
            accept = (
                r["proposal"] != r["original"] and r["support"] > self._gate.threshold
            )
            return dict(
                r,
                action="repair" if accept else "preserve",
                answer=r["proposal"] if accept else r["original"],
                reason=(
                    "verified scope" if accept else "unchanged or insufficient evidence"
                ),
            )
