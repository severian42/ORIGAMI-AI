"""Bounded question-conditioned paths over evidence. No answer options or model scores."""

from collections import Counter, defaultdict
import math, re
from ..integrated.memory import STOP

MODES = (
    "inverse",
    "path",
    "walk",
    "greedy",
    "no_order",
    "no_goal",
    "shift",
    "distinct",
)
SKIP = STOP | set(
    "give only answer short question explanation based records evidence following name please provide called named known one two each both also just other first last most there here these those its use many much".split()
)
WORD = re.compile(r"[\w'-]+")


def features(text):
    raw = WORD.findall(text)
    ids = set()
    toks = []
    words = set()
    labels = set()
    for j, w in enumerate(raw):
        t = w.casefold().strip("'-")
        if t.endswith("'s"):
            t = t[:-2]
        if t in SKIP or not t:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
            t = t[:-1]
        if t and (w[:1].isupper() or any(c.isdigit() for c in t)):
            labels.add(t)
        if j and (len(t) == 1 or t.isdigit()):
            tag = raw[j - 1].lower() + "#" + t
            if raw[j - 1].lower() not in SKIP:
                ids.add(tag)
        if len(t) > 1 or t.isnumeric():
            toks.append(t)
            words.add(t)
    return toks, words | ids, labels & words, ids


def retrieve(q, docs, mode, k=3, *, cap=24):
    if mode not in MODES or type(k) != int or k < 1 or k > 128:
        raise ValueError("Invalid route or slots")
    if not docs:
        return [], dict(flags=["no_evidence_fits"], path=[])
    query, Q, qn, qi = features(q)
    f = [features(x) for x in docs]
    n = len(f)
    freq = Counter(t for _, v, _, _ in f for t in v)
    # Titles and exact identifiers are higher specificity joins than common predicates.
    freqnames = Counter(t for _, _, v, _ in f for t in v)
    w = {
        t: (math.log((n + 1) / (c + 0.25)) + 0.25)
        * (2.8 if "#" in t else 1.35 if freqnames[t] >= 2 else 1)
        for t, c in freq.items()
    }

    def mass(v):
        return math.fsum(w.get(t, 0) for t in sorted(v))

    cover = [a[1] & Q for a in f]
    base = [mass(c) / (1 + 0.011 * len(x[0])) for c, x in zip(cover, f)]
    ranked = sorted(range(n), key=base.__getitem__, reverse=True)
    maximum = max(base) or 1.0
    direct = [b / maximum for b in base]
    flags = [] if max(base) > 0 else ["no_lexical_anchor"]
    # Saturate name matching only when the question and a passage share that name.
    if n > cap:
        seed = set().union(*(f[i][2] | f[i][3] for i in ranked[:5])) - Q
        indirect = sorted(ranked, key=lambda i: mass(f[i][1] & seed), reverse=True)
        pool = list(dict.fromkeys(ranked[: cap // 2] + indirect + ranked))[:cap]
        flags.append("bounded_pool")
    else:
        pool = ranked
    # Use a sparse inverted index, with query words excluded as connecting evidence.
    posts = defaultdict(list)
    for i in pool:
        for t in sorted(f[i][1] - Q):
            if any(tag.startswith(t + "#") for tag in f[i][3]):
                continue
            if freq[t] <= max(4, n * 0.42):
                posts[t].append(i)
    edge = defaultdict(dict)
    for t, ids in posts.items():
        if len(ids) < 2:
            continue
        a = w[t] / (math.log((n + 1) / 2.25) + 0.25)
        for z, i in enumerate(ids):
            for j in ids[:z]:
                strength = min(
                    1.5, a * (1 if "#" in t or t in f[i][2] | f[j][2] else 0.52)
                )
                if strength > edge[i].get(j, (0, ""))[0]:
                    edge[i][j] = edge[j][i] = (strength, t)
    # Reader endpoints. First informative question word and remaining conditions.
    start = query[0] if query and freq[query[0]] else None
    goal = {start} if start else set()
    if mode == "shift":
        goal = {next((x for x in reversed(query) if freq[x]), None)}
    subject = Q - goal
    if not subject:
        subject = Q

    def norm(v):
        return max(mass(v), 1e-8)

    scale = norm(subject)
    anc = {i: mass(cover[i] & subject) / scale for i in pool}
    head = {i: float(bool(cover[i] & goal)) for i in pool}
    total = norm(Q)
    negative = bool(
        re.search(r"\b(not|except|without|neither|isn't|wasn't|never)\b", q, re.I)
    )
    pairs = {
        i
        for i in pool
        if re.search(r"\b(and|or)\b", docs[i], re.I)
        and re.search(r"\b(two|both|either|one of|only)\b", docs[i], re.I)
    }

    def result(ids, **trace):
        return list(ids), dict(flags=flags, pool=len(pool), **trace)

    if mode == "walk":
        import numpy as np

        order = {x: j for j, x in enumerate(pool)}
        mat = np.zeros((len(pool), len(pool)))
        for i in pool:
            for j, (a, _) in edge[i].items():
                mat[order[i], order[j]] = a
        prior = np.array([direct[i] ** 2 + 0.0001 for i in pool])
        prior /= prior.sum()
        mat = mat / np.maximum(mat.sum(1, keepdims=True), 1e-9)
        p = prior
        for _ in range(12):
            p = 0.32 * prior + 0.68 * p @ mat
        return result(sorted(pool, key=lambda i: p[order[i]], reverse=True)[:k])
    if mode == "greedy":
        selected = pool[:1]
        while len(selected) < min(k, len(pool)):

            def gain(i):
                return direct[i] + max(
                    (edge[x].get(i, (0, None))[0] for x in selected), default=0
                )

            selected.append(max((i for i in pool if i not in selected), key=gain))
        return result(selected)
    # Score both orientations. A path with two links through the same join
    # cannot convey a new binding at its middle node.
    path_scores = {}
    rear = next((x for x in reversed(query) if freq[x]), None)
    rear_bonus = {
        i: 0.60 * (rear in cover[i])
        + 1.3 * sum(freq[t] == 1 for t in cover[i] & subject)
        for i in pool
    }
    adj = {i: sorted(edge[i].items(), key=lambda x: -x[1][0])[:8] for i in pool}

    def score(path, joins, affinity, covered):
        depth = len(joins)
        generic = (
            1.45 * mass(covered) / total
            + 0.70 * max(direct[i] for i in path)
            + affinity
            - 0.29 * depth
        )
        src, end = path[0], path[-1]
        distinct = depth < 2 or joins[0] != joins[1]
        if mode != "path":
            if mode not in ("no_goal", "distinct"):
                # Preserve a late query restriction even if it appears in one record only.
                generic += rear_bonus[src]
                generic += (
                    1.45 * anc[src] + 0.48 * head[end] + 0.20 * anc[src] * head[end]
                )
            if mode != "no_order":
                if depth and min(edge[a][b][0] for a, b in zip(path, path[1:])) < 0.6:
                    generic -= 0.72
                if depth == 2:
                    generic += 0.10 if distinct else -2.0
                    if affinity < 1.65:
                        generic -= 0.55
                    if mode != "distinct" and path[1] in pairs:
                        invert = negative or (
                            anc[src] > 0.6
                            and re.search(
                                r"\b(not|except|without|never)\b", docs[src], re.I
                            )
                        )
                        if invert and distinct and joins[0] not in f[end][1]:
                            generic += 3.5
                        else:
                            generic -= 2.6
                if depth and not (cover[end] or f[end][2] - Q - set(joins)):
                    generic -= 0.1
        key = tuple(sorted(path))
        if key not in path_scores or generic > path_scores[key][0]:
            path_scores[key] = (generic, path, joins)
        if depth + 1 < min(k, 3):
            for j, (a, t) in adj[end]:
                if j not in path:
                    score(path + (j,), joins + (t,), affinity + a, covered | cover[j])

    for i in pool:
        score((i,), (), 0.0, cover[i])
    candidates = sorted(path_scores.values(), key=lambda x: -x[0])
    best, chain, bindings = candidates[0]
    chosen = list(chain)
    if len(chosen) < k:
        chosen.extend(i for i in ranked if i not in chain)
    return result(
        chosen[:k],
        path=list(chain),
        joins=list(bindings),
        goal=sorted(t for t in goal if t),
        score=best,
        runner_up=list(candidates[1][1]) if len(candidates) > 1 else [],
        margin=best - candidates[1][0] if len(candidates) > 1 else None,
        examined=len(candidates),
    )
