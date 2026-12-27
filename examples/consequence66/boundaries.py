"""Exploratory reuse of an audited service. Only the old catalog is queried in setup."""

from pathlib import Path
import sys, json, copy
from origami import Consequence, ConsequenceVerifier
from origami.evolve.consequence import _discover, _refine
from sqlite_probe import Catalog


def compare(r):
    fixture = r["fixture"]
    old = copy.deepcopy(fixture)
    old["thresholds"][1] = old["thresholds"][0]
    prior, now = Catalog(old), Catalog(fixture)
    try:
        panel = r["panel"]
        left, right = panel["statements"]
        axes = [Consequence(**v["probe"]) for v in panel["options"]]
        snapshot = ConsequenceVerifier.capture_boundaries(
            left, axes, lambda l, q, x: prior(l, l, q, x)[0], budget=24
        )
        ranked = _discover(panel, now, 8, 0, 31, "adaptive", snapshot)
        fixed = _refine([left, right], axes, now, 8, 0, 31, "fixed", snapshot)
        target = r["truth"][0] if r["truth"] else None
        assert ranked["witness"] == fixed["witness"] == target
        # Hold text and checked points fixed, replace the second policy with the first.
        initial = r["policies"]["adaptive"]
        checks = [
            prior(left, right, axes[int(t["axis"])], t["point"])
            for t in initial["steps"]
        ]
        same = checks == [t["observed"] for t in initial["steps"]]
        assert same == (initial["witness"] is None)
        return dict(
            setup=snapshot,
            ranked=ranked,
            fixed=fixed,
            truth=target,
            twin=checks,
            indistinguishable=same,
        )
    finally:
        prior.close()
        now.close()


def run(dest):
    root = Path(dest)
    for k in ("qwen", "smol"):
        rows = json.loads((root / (k + "-test.json")).read_text())["sql"]
        results = [compare(row) for row in rows]
        with (root / (k + "-boundaries.json")).open("x") as f:
            json.dump(results, f)
        for changed in (True, False):
            subset = [r for r in results if bool(r["truth"]) == changed]
            print(
                k,
                "changed" if changed else "equal",
                len(subset),
                "credits",
                {
                    mode: sum(r[mode]["spent"] for r in subset)
                    for mode in ("setup", "ranked", "fixed")
                },
                "witnesses",
                sum(bool(r["ranked"]["witness"]) for r in subset),
            )


if __name__ == "__main__":
    run(sys.argv[1])
