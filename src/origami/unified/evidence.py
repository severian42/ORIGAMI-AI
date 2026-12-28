"""Paired outcomes for arbitrary artifact generators. The caller owns the ground truth."""


def compare_outcomes(rows):
    """Each input is one role, capability, original success, proposed success."""
    result = {"target": {}, "protected": {}}
    for role, name, old, new in rows:
        counts = result[role].setdefault(
            name, dict(before=0, after=0, gained=0, lost=0, total=0)
        )
        counts["before"] += old
        counts["after"] += new
        counts["gained"] += new and not old
        counts["lost"] += old and not new
        counts["total"] += 1
    if not all(result.values()):
        raise ValueError("Require target and protected examples")
    passed = all(
        v["before"] and not v["lost"] for v in result["protected"].values()
    ) and all(v["gained"] and not v["lost"] for v in result["target"].values())
    return dict(passed=bool(passed), **result)


def artifacts(rows, *, check):
    """Compare paired artifacts with a trusted application callback, without executing outputs."""
    seen, results = set(), []
    for i, row in enumerate(rows):
        if (
            i >= 16384
            or not isinstance(row, dict)
            or set(row) != {"id", "role", "skill", "expected", "before", "after"}
            or row["role"] not in ("target", "protected")
            or not all(
                isinstance(row[k], str) and row[k].strip() for k in ("skill", "id")
            )
            or row["id"].strip() in seen
        ):
            raise ValueError("Use up to 16384 named, unique artifact comparisons")
        seen.add(row["id"].strip())
        scores = [check(row["expected"], row[k]) for k in ("before", "after")]
        if not all(type(v) is bool for v in scores):
            raise ValueError("Artifact checker must return a bool")
        results.append((row["role"], row["skill"], *scores))
    return compare_outcomes(results)
