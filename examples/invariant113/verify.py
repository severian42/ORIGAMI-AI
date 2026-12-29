"""Check the fitted shared receiver independently of the selection rule and dual solver."""

from pathlib import Path
import sys
import numpy as np
from inputs import check, setup, get, load, verify_file, measure, MODELS, write
from origami.nexus.isolation import panel


def matrix(x):
    return np.c_[np.ones(len(x)), x]


def vector(p, x):
    return np.r_[p["offset"], p["direction"] or np.zeros(x.shape[1])]


def audit(source, fresh, name, fit, raw):
    m, _, groups, answers, read, _, info = setup(source, fresh, name)
    check(info["runs"][-1]["reads"] == 2312)
    records = get(fresh, "sealed")
    prior = fit["arms"]["8"]["static"]["policy"]
    main = fit["arms"]["8"]["transfer"]
    chosen = [q["index"] for q in main["queries"]]
    check(len(chosen) == len(set(chosen)) <= 8)
    for query in main["queries"]:
        check({answers[p] for p in groups[query["index"]]} == {query["outcome"]})
    x, b, d = measure([p for g in groups for p in g], read, m.weights)
    theta0 = vector(prior, x)
    theta = vector(main["policy"], x)
    shift = theta - theta0
    act = np.sign(b) != np.sign(b + d)
    select = np.isin(np.arange(len(b)) // 3, chosen)
    ix = act & select & (b != 0) & (b + d != 0)
    h = matrix(x)
    y = np.array([1 if answers[p] == "yes" else -1 for g in groups for p in g])

    def correct(t):
        return y * (b + d * np.clip(h @ t, 0, 1)) > 0

    a = correct(theta)
    base = correct(theta0)
    required = ((b * y > 0) | ((b + d) * y > 0)) & select
    xa, ba, ya, da = panel(m._anchors, m.weights)
    guard = matrix(xa[np.sign(ba) != np.sign(ba + da)])
    out = dict(
        checked=int(select.sum()),
        before=int(base[select].sum()),
        after=int(a[select].sum()),
        disputable=int(ix.sum()),
        reachable=int(required.sum()),
        unreviewed_fixes=int(np.sum(~select & a & ~base)),
        unreviewed_losses=int(np.sum(~select & ~a & base)),
        opposite_actions=sum(
            int(q["preserve"] > 0 and q["apply"] > 0) for q in main["queries"]
        ),
        anchors=len(ya),
        protected=len(guard),
        exposures=len(x),
    )
    if fit["receipt"]["decision"] == "discover_views":
        check(a[required].all())
        # Recover the Lagrange multipliers from the active faces and *raw* rows.
        # This tests the precision matrix and old constraints without Woodbury or SVD projection.
        errors = np.sign(d[ix]) * y[ix] * (h[ix] @ theta + b[ix] / d[ix]) - 0.05
        check(errors.min() >= -1e-7)
        active = errors < 1e-7
        columns = (h[ix] * (np.sign(d[ix]) * y[ix])[:, None])[active]
        c = h * (d / np.sqrt(d * d + 0.25))[:, None]
        c -= np.repeat(c.reshape(-1, 3, len(theta)).mean(1), 3, axis=0)
        grad = shift + 8 * c.T @ (c @ shift)
        operator = np.vstack([columns, guard]).T
        dual = np.linalg.lstsq(operator, grad, rcond=1e-10)[0]
        residual = float(np.linalg.norm(grad - operator @ dual))
        drift = float(np.max(np.abs(guard @ shift), initial=0.0))
        check(
            residual < 1e-6
            and np.min(dual[: len(columns)], initial=0.0) >= -1e-6
            and drift < 1e-7
        )
        out.update(active=len(columns), stationarity_error=residual, drift=drift)

    def correct_pairs(rows):
        hits = {}
        solved = {}
        exposure = {}
        for r in rows:
            flag = True
            for c0 in r["cases"]:
                obs, logits, _ = read(c0["prompt"])
                xx = np.asarray(obs, dtype=float)
                xx = xx / np.linalg.norm(xx)
                strength = min(1.0, max(0.0, theta[0] + xx @ theta[1:]))
                margin = (
                    float(logits[1]) - float(logits[0]) + strength * (xx @ m.weights)
                )
                flag = flag and bool(
                    margin > 0 if c0["answer"] == "yes" else margin < 0
                )
                hits[c0["prompt"]] = margin
            label = r["cell"]
            if label in ("new_a", "new_b"):
                ident = (r["skill"], r["group"][len(label) + 1 :])
                exposure.setdefault(ident, set()).add(label)
                solved[ident] = solved.get(ident, True) and flag
        check(len(solved) == 180 and all(len(v) == 2 for v in exposure.values()))
        np.testing.assert_allclose(
            list(hits.values()), raw["8_transfer"][: len(hits)], rtol=0, atol=1e-8
        )
        return sum(solved.values())

    out["robust"] = correct_pairs(records)

    # Identify shared ceiling failure modes for the primary new wordings.
    def four(tag):
        hit = raw[tag][: len(raw["cell"])] * raw["y"][: len(raw["cell"])] > 0
        return np.hstack(
            [hit[raw["cell"] == cell].reshape(-1, 2) for cell in ("new_a", "new_b")]
        )

    f, r, pre, now = map(four, ("8_frozen", "8_full", "8_static", "8_transfer"))
    ceiling = (f | r).all(1)
    check(int(now.all(1).sum()) == out["robust"])
    out.update(
        impossible=int((~ceiling).sum()),
        reachable_not_solved=int((ceiling & ~now.all(1)).sum()),
        near_misses=int((now.sum(1) == 3).sum()),
        mixed_only=int((ceiling & ~f.all(1) & ~r.all(1)).sum()),
        changes=int((now != pre).sum()),
    )
    for label, keep in [
        ("intent", np.char.startswith(raw["family"][raw["cell"] == "new_a"][::2], "L")),
        ("rules", ~np.char.startswith(raw["family"][raw["cell"] == "new_a"][::2], "L")),
    ]:
        out[label] = [int(z[keep].all(1).sum()) for z in (f, r, pre, now, f | r)]
    return out


def verify(source, fresh, policies, results, out):
    for root, stamp in ((policies, "fit.lock"), (results, "results.lock")):
        pins = load(root / stamp)
        for f in pins:
            verify_file(root / f, pins)
    output = {}
    for name in MODELS:
        with np.load(results / (name + ".npz"), allow_pickle=False) as raw:
            output[name] = audit(
                source, fresh, name, load(policies / (name + ".json")), dict(raw)
            )
            print(name, output[name])
    write(out, output)


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
