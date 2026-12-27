"""Post-hoc diagnosis of the paired ridge features. Never changes deployed settings."""

from pathlib import Path
import sys
import numpy as np
from origami.evolve.nexus import _read, _atomic
from origami.evolve.intrinsic_verify import (
    _views,
    _restriction,
    _fit_ridge,
    _observation_key,
    _core,
    _signals,
)
from study_data import calibration
from score16 import interval, counts


def x(p, r):
    s = p["orientation"]
    g = np.array(r["gaps"]).reshape(2, 2, 2, 2, 4)
    ll = np.asarray([sum(a) for a in r["likelihood"]])
    lex = np.array(r["features"][:2])
    v = _signals(p, r)[1]
    return dict(
        lexical=lex,
        # Canonical raw vectors with a constant and the same sign orientation.
        # No parity projection, no hand-specified question contrast.
        outputs=np.r_[s, s * g[:, 0, :, :, -1].ravel(), lex],
        raw=np.r_[s, s * g.ravel(), s * ll, lex],
        drop_erase=np.r_[v[:8], v[16:20], v[20:28]],
        drop_likelihood=np.r_[v[:16], v[18:]],
        drop_lexical=np.r_[v[:18], v[20:]],
        final_only=np.r_[v[3:16:4], v[16:20], v[23::4]],
        paired=v,
    )


def run(root, m):
    rows = calibration()
    cfg = _read(root / (m + "-policy.json"))
    dev = _read(root / (m + "-calibration.json"))["rows"]
    obs = []
    for u, r in zip(rows, dev, strict=True):
        plan = _views(u["prompt"])
        if _restriction(u["prompt"], plan, "records"):
            continue
        obs.append(
            (
                _observation_key(plan),
                x(plan, r),
                1 if u["answer"] == plan["pair"][0] else -1,
            )
        )
    ids = {k: i % 4 for i, k in enumerate(sorted(set(z[0] for z in obs)))}
    fold = np.array([ids[z[0]] for z in obs])
    y = np.array([z[2] for z in obs])
    params = {}
    for method in obs[0][1]:
        X = np.stack([z[1][method] for z in obs])
        marg = np.zeros(len(y))
        for j in range(4):
            use = fold != j
            w = _fit_ridge(X[use], y[use])
            for i in np.flatnonzero(~use):
                marg[i] = y[i] * (X[i] @ w)
        scale = float(np.median(marg[marg > 0])) if np.any(marg > 0) else 0.0
        t = max(0.0, -float(marg.min()), 0.25 * scale) + 0.10 * scale
        params[method] = (_fit_ridge(X, y), t if (marg > t).any() else None)
    assert params["paired"][0].tolist() == cfg["beta"]
    assert params["paired"][1] == cfg["settings"]["ridge"]["threshold"]
    rows = _read(root / "challenge.json")["rows"]
    obs = _read(root / (m + "-evaluation.json"))["rows"]
    original = _read(root / (m + "-results.json"))["predictions"]
    all_preds = []
    for u, r, z in zip(rows, obs, original, strict=True):
        p = u["prompt"]
        plan = _views(p)
        a = x(plan, r)
        b = x(_views(_core(p)), r["short"]) if r["short"] else None
        q = dict(
            native=z["native"],
            base=z["base"],
            valid=z["valid"],
            default_skip=z["default_skip"],
            proposal={},
            answer={},
        )
        for method, (coef, t) in params.items():
            s = a[method] @ coef
            candidate = None
            if t is not None and not _restriction(p, plan, "transfer") and abs(s) > t:
                if b is None or (b[method] @ coef) * np.sign(s) > t:
                    candidate = plan["pair"][int(s < 0)]
            q["proposal"][method] = candidate
            q["answer"][method] = (
                candidate
                if candidate and r["edited"]["text"] == candidate
                else q["base"]
            )
        assert (
            q["answer"]["paired"] == z["answer"]["ridge"]
            and q["proposal"]["paired"] == z["proposal"]["ridge"]
        )
        all_preds.append(q)
    report = {}
    for k in ("role", "external", "ambiguous", "decoy"):
        t = {name: counts(rows, all_preds, k, name, False) for name in params}
        for name in t:
            t[name]["increment"] = interval(t["paired"], t[name])
        report[k] = t
    body = dict(
        metrics=report,
        predictions=all_preds,
        parameters={k: [v[0].tolist(), v[1]] for k, v in params.items()},
    )
    path = root / (m + "-attribution.json")
    if not path.exists():
        _atomic(path, body)
    elif _read(path) != body:
        raise ValueError("Feature attribution mismatch")
    for k, c in report["role"].items():
        print(m, k, c["repairs"], c["losses"], np.round(c["increment"], 2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
