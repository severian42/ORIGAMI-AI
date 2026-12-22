"""Local receiver tests. A donor is a diagnostic reference, never a prediction."""

from dataclasses import asdict, dataclass
import time
import numpy as np


@dataclass(frozen=True)
class Replacement:
    """Internal, exact token substitution. Deliberately distinct from a direction."""

    value: np.ndarray


@dataclass(frozen=True)
class SensitivityReport:
    action: str
    reason: str
    profile: str
    position: str
    labels: tuple
    target: str
    baseline: dict
    reference: dict
    sites: tuple
    controls: tuple
    restored: bool
    work: dict
    settings: dict
    diagnostics: tuple

    def inspect(self):
        """JSON-ready measurements, without prompts or hidden vectors."""
        return asdict(self)


def sensitivity(
    session,
    source,
    donor,
    *,
    target,
    choices=None,
    relation=None,
    strength=0.25,
    verify_on=None,
    protect=(),
    min_gain=0.05,
    max_interference=0.1,
):
    """Finite donor sensitivity and optional held-out directional control.

    No settings are saved. A responsive site is only evidence for this pair,
    position, and receiver. All three measured sites and the final block are
    reported, including negative results.
    """
    from .session import _finite
    from .calibration import _choices, _encode

    m = session
    start = time.perf_counter()
    initial = m.work
    _finite(strength, 1e-6, 0.8)
    _finite(min_gain, 1e-6, 1e6)
    _finite(max_interference, 0, 1e6)
    if not isinstance(protect, (list, tuple)) or len(protect) > 4:
        raise ValueError("Use up to four protected inputs")
    if relation is not None:
        m._check(relation)
        if verify_on is None or not protect:
            raise ValueError(
                "Directional control requires verify_on and at least one protected input"
            )
    elif verify_on is not None or protect:
        raise ValueError("Supply a learned relation to test transfer or protection")
    labels = getattr(m._backend, "labels", None)
    classifier = labels is not None
    if classifier:
        if choices is not None:
            raise ValueError("Classifier sensitivity uses all model labels")

        def encode(x):
            return m._ids(x), list(range(len(labels)))

    else:
        labels = _choices(choices)

        def encode(x):
            return _encode(m, x, labels)

    if target not in labels:
        options = ", ".join(repr(v) for v in labels[:6])
        raise ValueError(
            "Choose an exact target from the receiver labels. Available examples: "
            + options
        )
    index = labels.index(target)
    group = [
        encode(x)
        for x in [source, donor]
        + ([verify_on, *protect] if relation is not None else [])
    ]
    seqs = [tuple(ids) for ids, _ in group]
    if len(set(seqs)) != len(seqs):
        raise ValueError(
            "Source, donor, verification and protected inputs must tokenize differently"
        )
    if any(indices != group[0][1] for _, indices in group):
        raise ValueError("Choices must have identical token IDs across the panel")
    indices = group[0][1]

    def score(z):
        v = np.asarray(z, dtype=float)[indices]
        top = int(v.argmax())
        return dict(
            scores=v.tolist(),
            margin=float(v[index] - np.delete(v, index).max()),
            winner=labels[top] if (v == v[top]).sum() == 1 else None,
            top_id=int(np.argmax(z)),
        )

    def change(z, ref):
        r = score(z)
        return dict(
            **r, gain=r["margin"] - ref["margin"], flipped=r["winner"] != ref["winner"]
        )

    def same(a, b):
        return np.array_equal(a, b)

    def fail():
        m.close()
        raise RuntimeError("Restore check failed, session closed")

    def run(i, edit=None, observe=False):
        return m._run(group[i][0], edit=edit, receiver=observe)[:2]

    h, z = run(0, observe=True)
    d, w = run(1, observe=True)
    base = score(z)
    ref = change(w, base)
    sites = []
    controls = []
    diagnostics = ()
    if relation is not None:
        from .inverse import solve, ReconstructionError

        try:
            estimate = solve(
                {0: np.stack([h[k] for k in m.layers])},
                [(0, [relation])],
                m.profile,
                m.layers,
                m.width,
                0.05,
            )
            diagnostics = estimate.diagnostics
        except ReconstructionError as exc:
            diagnostics = exc.diagnostics
    clean = [z, w] + [run(i)[1] for i in range(2, len(group))]

    def replay(i):
        if not same(run(i)[1], clean[i]):
            fail()

    # Check local activation substitution against its identity and clean replay.
    try:
        for layer in dict.fromkeys((*m.layers, m._backend.depth)):
            x, y = h[layer][0], d[layer][0]
            identity = run(0, (layer, Replacement(x)))[1]
            if not same(identity, z):
                fail()
            edited = run(0, (layer, Replacement(y)))[1]
            replay(0)
            effect = change(edited, base)
            sites.append(
                dict(
                    layer=layer,
                    final=layer == m._backend.depth,
                    distance=float(np.linalg.norm(y.astype(float) - x)),
                    identity_max_error=0.0,
                    restored=True,
                    donor=effect,
                    sensitive=bool(effect["gain"] >= min_gain),
                    reached=bool(effect["gain"] >= min_gain and effect["margin"] > 0),
                    matches_reference=same(edited, w),
                )
            )
        if relation is not None:
            for site in sites:
                layer = site["layer"]
                if layer not in m.layers:
                    continue
                forward = m._edit(relation, strength, layer)
                reverse = m._edit(relation, -strength, layer)
                checks = []
                for i in (0, 2):
                    b = score(clean[i])
                    a = change(run(i, forward)[1], b)
                    r = change(run(i, reverse)[1], b)
                    replay(i)
                    checks.append(
                        dict(
                            before=b,
                            forward=a,
                            reverse=r,
                            passed=a["gain"] >= min_gain
                            and a["margin"] > 0
                            and a["gain"] > r["gain"],
                        )
                    )
                guards = []
                for i in range(3, len(group)):
                    b = score(clean[i])
                    a = change(run(i, forward)[1], b)
                    replay(i)
                    guards.append(
                        dict(
                            before=b,
                            forward=a,
                            passed=not a["flipped"]
                            and abs(a["gain"]) <= max_interference
                            and a["top_id"] == b["top_id"],
                        )
                    )
                controls.append(
                    dict(
                        layer=layer,
                        source=checks[0],
                        verification=checks[1],
                        protected=guards,
                        passed=all(r["passed"] for r in checks + guards),
                    )
                )
        replay(0)
    except BaseException:
        m.close()
        raise

    if not sites[-1]["matches_reference"]:
        action, reason = "inconclusive", "final_donor_mismatch"
    elif ref["winner"] != target or ref["gain"] < min_gain:
        action, reason = "inconclusive", "weak_or_wrong_donor"
    elif controls:
        passed = any(r["passed"] and s["sensitive"] for r, s in zip(controls, sites))
        action, reason = (
            ("local_control", "passed_panel")
            if passed
            else ("preserve", "control_failed")
        )
    elif any(s["sensitive"] for s in sites if not s["final"]):
        action, reason = "responsive", "measured_gain"
    else:
        action, reason = "preserve", "final_only"
    work = {k: v - initial[k] for k, v in m.work.items()}
    work["seconds"] = time.perf_counter() - start
    for row in controls:
        row["eligible"] = bool(
            action == "local_control"
            and row["passed"]
            and next(s["sensitive"] for s in sites if s["layer"] == row["layer"])
        )
    return SensitivityReport(
        action,
        reason,
        m.profile,
        "CLS" if classifier else "last",
        labels,
        target,
        base,
        ref,
        tuple(sites),
        tuple(controls),
        True,
        work,
        dict(strength=strength, min_gain=min_gain, max_interference=max_interference),
        diagnostics,
    )
