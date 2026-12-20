"""One decision from a frozen four-view experiment on two exchanged values."""

import re
import numpy as np
from .receiver import changed_words, solve_receiver
from ..integrated.memory import STOP

WORD = re.compile(r"\b[^\W_]+\b")
SPLIT = re.compile(r"\b(?:and|but|while|whereas)\b|;", re.I)
OMIT = STOP | set(
    "but while whereas whose whom which please tell only answer name now".split()
)


def stem(w):
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith(("ches", "shes", "xes", "ses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def layout(frame, q):
    """Find unique role words on either side of a coordinator, retaining word offsets."""
    values = changed_words(frame)
    if len(values) != 2:
        return None
    parts = SPLIT.split(frame.terminal)
    if len(parts) != 2:
        return None
    other = SPLIT.split(frame.foil)
    if len(other) != 2:
        return None

    def within(w, t):
        return sum(x.casefold() == w.casefold() for x in WORD.findall(t))

    for j, w in enumerate(values):
        if (
            within(w, frame.terminal) != 1
            or within(w, frame.foil) != 1
            or not within(w, parts[j])
            or not within(w, other[1 - j])
        ):
            return None
    if len(frame.terminal) > 1024 or len(q) > 1024:
        return None
    anchor = frame.views[0].split("Facts:\n", 1)[1].splitlines()[0]
    blocked = {stem(x) for x in WORD.findall(anchor)} | {stem(x) for x in values}

    def words(t):
        return [
            (stem(m[0]), m.end())
            for m in WORD.finditer(t)
            if m[0].lower() not in OMIT and stem(m[0]) not in blocked
        ]

    # Exclude an explicitly contrasted trailing alternative from role matching.
    focus = re.split(
        r"\b(?:rather than|as opposed to|instead of)\b",
        q.strip(),
        maxsplit=1,
        flags=re.I,
    )[0]
    query = words(focus)

    def roles(t):
        sep = SPLIT.search(t)
        groups = [
            [x for x in words(t) if (x[1] > sep.end()) == bool(j)] for j in (0, 1)
        ]
        common = {w for w, _ in groups[0]} & {w for w, _ in groups[1]}
        return [[x for x in group if x[0] not in common] for group in groups]

    fact = roles(frame.terminal)
    foil = roles(frame.foil)
    if [[x[0] for x in g] for g in fact] != [[x[0] for x in g] for g in foil]:
        return None
    if any(not g or len(g) > 16 for g in [*fact, query]):
        return None
    return values, fact, foil, query


def indices(m, view, ids, t, groups, query):
    start = view.index("\n" + t + "\n") + 1
    qs = view.rindex("\nQuestion: ") + len("\nQuestion: ")
    pos = []
    for idx, g in enumerate([*groups, query]):
        for _, end in g:
            prefix = m._backend.encode(view[: (qs if idx == 2 else start) + end])
            if not prefix or ids[: len(prefix)] != prefix:
                return None
            pos.append(len(prefix) - 1)
    return pos


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def geometry(x, n0, n1):
    """x has axes view, depth, word, channel. Estimate the role coordinate."""
    x = unit(np.asarray(x, dtype=np.float64))
    q = x[:, :, n0 + n1 :]
    u, v = x[:, :, :n0], x[:, :, n0 : n0 + n1]

    # Strong conventional late interaction and unprojected centroid controls.
    def sim(c):
        return np.einsum("vlqd,vlkd->vlqk", q, c).max(axis=(2, 3))

    plain = sim(u) - sim(v)
    # Remove within-word response to changed values and order. Solve in the
    # dual (small Gram matrix) rather than materializing a width-square map.
    projected = []
    for j in range(x.shape[1]):
        w = x[:, j]
        diff = (w[1:] - w[0]).reshape(-1, w.shape[-1])
        gram = diff @ diff.T
        pooled = w.mean(0)
        residual = unit(
            pooled
            - ((pooled @ diff.T) @ np.linalg.pinv(gram, rcond=1e-6, hermitian=True))
            @ diff
        )
        align = residual[n0 + n1 :] @ residual[: n0 + n1].T
        projected.append(float(align[:, :n0].max() - align[:, n0:].max()))
    a, b = unit(u.mean(2)), unit(v.mean(2))
    mid = (a + b) * 0.5
    signal = a - b
    center = signal.mean(0)
    scores = []
    for j in range(x.shape[1]):
        # Protect the measured changes of assignment and order for both roles.
        nuisance = np.concatenate([z[:, j] - z[:1, j] for z in (a, b)])
        _, s, vt = np.linalg.svd(nuisance, full_matrices=False)
        basis = vt[s > max(1e-9, s[0] * 1e-5)]
        axis = center[j] - basis.T @ (basis @ center[j])
        power = float(axis @ axis)
        if power < 1.0e-6:
            continue
        scores.append(2 * ((q[:, j] - mid[:, j, None, :]) @ axis).mean() / power)
    raw = float(
        np.mean((q - mid[:, :, None, :]) * signal[:, :, None, :], axis=(0, 1, 2)).sum()
    )
    return dict(
        projected=float(np.mean(projected)),
        layers=projected,
        cosine=float(plain.mean()),
        first_view=float(plain[0].mean()),
        raw=raw,
        inverse=float(np.median(scores)) if scores else 0.0,
        votes=[float(t) for t in scores],
    )


def token_groups(m, values):
    groups = []
    for w in values:
        ids = []
        for v in (w, w.lower(), w.capitalize()):
            for pad in (" ", ""):
                seq = m._backend.encode(pad + v)
                if seq and m._backend.decode(seq[-1:]).strip() == v:
                    ids.append(seq[-1])
        if not ids:
            return None
        groups.append(sorted(set(ids)))
    return groups if not set(groups[0]) & set(groups[1]) else None


def measure(
    m, frame, q, gain=1.0, limit=0.22, *, native=None, early=False, single=False
):
    parsed = layout(frame, q)
    if not parsed:
        return None
    values, fact, foil, query = parsed
    groups = token_groups(m, values)
    if not groups:
        return None
    views = frame.views[:1] if single else frame.views
    ids = [m._ids(t, 1) for t in views]
    loc = [
        indices(
            m,
            t,
            seq,
            frame.terminal if i < 2 else frame.foil,
            fact if i < 2 else foil,
            query,
        )
        for i, (t, seq) in enumerate(zip(views, ids))
    ]
    if any(p is None for p in loc):
        return None
    asked = {w for w, _ in query}
    overlaps = [len(asked & {w for w, _ in role}) for role in fact]
    cue = overlaps[0] - overlaps[1]
    states = []
    layers = []
    zs = []
    ix = groups[0] + groups[1]
    for seq, p in zip(ids, loc):
        h, z, _ = m._run(seq, measure=True, positions=p, readout=states.append)
        layers.append(np.stack([h[l] for l in m.layers]))
        zs.append(z[ix].astype(float))
        if early and len(zs) == 1 and cue:
            n = len(groups[0])
            margin0 = float(zs[0][:n].max() - zs[0][n:].max())
            if (margin0 < 0) == (cue < 0):
                return dict(early=True, base=margin0, lexical=cue, values=values)
    if single:
        x = unit(layers[0].astype(np.float64))
        cut = len(fact[0])
        end = cut + len(fact[1])
        sim = x[:, end:] @ x[:, :end].transpose(0, 2, 1)
        score = (sim[:, :, :cut].max((1, 2)) - sim[:, :, cut:].max((1, 2))).mean()
        n = len(groups[0])
        return dict(
            values=values,
            cosine=float(score),
            base=float(zs[0][:n].max() - zs[0][n:].max()),
        )
    if len(states) != 4:
        raise RuntimeError("Expected one final state per view")
    _, d = solve_receiver(states, "contrast", gain=gain, limit=limit)
    weight = gain * min(1.0, limit / max(1e-15, d["unclipped"]))
    a, b, c, e = zs
    contrast = a + weight * ((a - c) + (b - e)) * 0.5
    n = len(groups[0])

    def margin(z):
        return float(np.max(z[:n]) - np.max(z[n:]))

    g = geometry(layers, len(fact[0]), len(fact[1]))
    # Each action is computable from the same unedited observations. Do not
    # inspect a continuation, a reference answer or another user's question.
    obs = dict(
        values=values,
        base=margin(a),
        contrast=margin(contrast),
        margins=[margin(z) for z in zs],
        costs=[plan(states, zs, n, t, limit) for t in (0, 1)],
        lexical=overlaps[0] - overlaps[1],
        support=d["support"],
        agreement=d["agreement"],
        scale=d["relative"],
        **g,
    )
    if native is not None:
        native.update(states=np.array(states), indices=ix, cut=n)
    return obs


def plan(states, scores, n, target, limit, slack=0.25):
    """Shortest edit in the observed three-dimensional span enforcing a token margin."""
    from itertools import combinations

    h, z = np.asarray(states, float), np.asarray(scores, float)
    if target not in (0, 1) or not 0 < n < z.shape[1]:
        raise ValueError("Need two nonempty token groups")
    u, s, _ = np.linalg.svd(h[1:] - h[0], full_matrices=False)
    ok = s > max(1e-9, s[0] * 1e-5)
    dual = u[:, ok] / s[ok]
    change = dual.T @ (z[1:] - z[0])
    ids = (list(range(n)), list(range(n, z.shape[1])))
    rivals = ids[1 - target]
    best = None
    for i in ids[target]:
        # All rival spellings must lose to at least one spelling of our target.
        A = (change[:, i, None] - change[:, rivals]).T
        b = slack + z[0, rivals] - z[0, i]
        if np.max(b) <= 0:
            return dict(relative=0.0, mix=[0.0, 0.0, 0.0], feasible=True)
        for k in range(1, min(A.shape) + 1):
            for active in combinations(range(len(b)), k):
                sub = A[list(active)]
                x = np.linalg.lstsq(sub, b[list(active)], rcond=1e-8)[0]
                if np.min(A @ x - b) < -1.0e-7:
                    continue
                mix = dual @ x
                length = float(
                    np.linalg.norm(mix @ (h[1:] - h[0])) / np.linalg.norm(h[0])
                )
                if best is None or length < best["relative"]:
                    best = dict(
                        relative=length, mix=mix.tolist(), feasible=length <= limit
                    )
    return best or dict(relative=None, mix=None, feasible=False)


def role(obs, method):
    if method == "lexical":
        return obs["lexical"]
    if method == "hybrid":
        return obs["lexical"] or (obs["projected"] + obs["cosine"]) / 2
    if method == "simple":
        return obs["lexical"] or obs["cosine"]
    if method == "swapped":
        return -role(obs, "hybrid")
    if method == "confidence":
        return (
            obs["base"] if abs(obs["base"]) >= abs(obs["contrast"]) else obs["contrast"]
        )
    if method == "order":
        a, b, c, d = obs["margins"]
        return (a + b) / 2
    if method == "preserve":
        return 1.0 if obs["base"] >= 0 else -1.0
    if method == "contrast":
        return obs["contrast"]
    return obs[method]


def decision(obs, method="hybrid", *, bounded=False):
    base = int(obs["base"] < 0)
    contrast = int(obs["contrast"] < 0)
    signal = role(obs, method)
    preferred = int(signal < 0) if signal else contrast
    # Predict net benefit before committing the output. Only one action can
    # change the answer when the two admissible outputs disagree.
    selected = preferred if base != contrast else base
    action = "intervene" if selected != base else "preserve"
    if bounded:
        selected = base
        action = "preserve"
        if preferred != base and obs["costs"][preferred]["feasible"]:
            selected = preferred
            action = "reconstruct"
    return dict(
        index=selected,
        action=action,
        preferred=preferred,
        forecast=(
            "same"
            if base == contrast
            else ("help" if preferred == contrast else "harm")
        ),
        signal=float(signal),
    )


POLICIES = (
    "preserve",
    "contrast",
    "confidence",
    "order",
    "lexical",
    "simple",
    "hybrid",
    "projected",
    "cosine",
    "first_view",
    "inverse",
    "raw",
    "swapped",
)


def resolve(runtime, q):
    """Prefer a unique named path to a lexical tie on repeated predicates."""
    from .memory import active, conflicts, search
    from .receiver import _names, design
    from collections import Counter

    live = active(runtime._rows)
    rows, links, bad = search(
        runtime._rows, q, np.zeros((3, 2, runtime.session.width)), runtime.top_k, False
    )
    if bad or runtime.top_k != 2 or len(live) > 64:
        return None, bad
    names = {r.id: _names(r.text) for r in live}
    freq = Counter(w for group in names.values() for w in group)
    focus = {w for w in _names(q) if freq[w] == 1}
    anchors = [r for r in live if names[r.id] & focus]
    if len(anchors) != 1:
        return None, False
    a = anchors[0]
    terminal = [r for r in live if r is not a and (names[r.id] & names[a.id]) - focus]
    if len(terminal) != 1:
        return None, False
    pair = [a, terminal[0]]
    invalid = conflicts(live)
    if any(r.binding and r.binding[0] in invalid for r in pair):
        return None, True
    return design(runtime._rows, pair, q, anchors=focus), False


def predict(runtime, q, *, policy, limit):
    from time import perf_counter
    from .receiver import Answer
    from .session import _finite

    t = perf_counter()
    m = runtime.session
    if policy not in POLICIES + ("reconstruct", "economy", "align", "align_four"):
        raise ValueError("Unknown predictive policy")
    _finite(limit, 0, 0.5)
    m._ids(q)
    start = m.work
    f, bad = resolve(runtime, q)
    evidence = f.evidence if f else ()
    native = {}

    def finish(text, action, info, heads=0):
        work = {k: v - start[k] for k, v in m.work.items()}
        work.update(extra_heads=heads, seconds=perf_counter() - t)
        return Answer(text, action, evidence, info, work)

    if bad:
        return finish(
            "I found conflicting records. Which value should I use?",
            "clarify",
            dict(reason="conflict"),
        )
    if f is None:
        return finish("", "abstain", dict(reason="missing_peer"))
    obs = measure(
        m,
        f,
        q,
        limit=limit,
        native=native,
        early=policy == "economy",
        single=policy == "align",
    )
    if obs is None:
        return finish("", "abstain", dict(reason="unsupported_alignment"))
    if policy in ("align", "align_four"):
        score = obs["cosine"]
        index = int((score or obs.get("contrast", obs["base"])) < 0)
        return finish(
            obs["values"][index],
            "select",
            dict(profile=obs, policy=policy, peer=f.peer, index=index, signal=score),
        )
    if obs.get("early"):
        index = int(obs["base"] < 0)
        return finish(
            obs["values"][index],
            "preserve",
            dict(
                reason="role_already_satisfied",
                policy=policy,
                profile=obs,
                index=index,
                forecast="unprobed",
                peer=f.peer,
            ),
        )
    bounded = policy == "reconstruct"
    verdict = decision(
        obs, "hybrid" if bounded or policy == "economy" else policy, bounded=bounded
    )
    trace = dict(profile=obs, policy=policy, peer=f.peer, **verdict)
    heads = 0
    if bounded and verdict["action"] == "reconstruct":
        # The span estimate uses only four scores. Require the actual rounded
        # native head to agree before committing a synthesized state.
        j = verdict["index"]
        mix = obs["costs"][j]["mix"]
        h = native["states"].astype(float)
        desired = h[0] + np.array(mix) @ (h[1:] - h[0])
        logits = m._backend.project(desired.astype("f"))[native["indices"]]
        heads = 1
        if not np.isfinite(logits).all():
            raise ArithmeticError("Nonfinite projection")
        n = native["cut"]
        margin = float(logits[:n].max() - logits[n:].max())
        trace.update(realized_margin=margin)
        if (1 - 2 * j) * margin <= 0:
            trace.update(index=1 - j, action="preserve", reason="projection_failed")
    if trace["action"] != "preserve":
        m._work["edits"] += 1
    return finish(obs["values"][trace["index"]], trace["action"], trace, heads)
