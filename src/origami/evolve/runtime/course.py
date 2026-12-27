"""Compile paired corrections without guessing split boundaries or authority."""

from __future__ import annotations

from ..job import EvolveJob


def compile_course(
    records, *, kinds, settings=None, verifiers=None, verifier_versions=None
):
    """Compile an iterable of scenarios, including Hugging Face Dataset rows.

    Each record has skill, role, group and cases. Cases contain prompt and answer.
    The protected role uses skill=None. Probe groups may include restatements.
    Use EvolveJob.continual directly for flat records with explicit change labels.
    """
    from ..verification import equivalent

    def rows():
        for item in records:
            if not isinstance(item, dict) or set(item) - {
                "skill",
                "role",
                "group",
                "cases",
                "cost",
            }:
                raise ValueError(
                    "Expected skill, role, group, cases and optional probe cost"
                )
            if not {"skill", "role", "group", "cases"} <= item.keys():
                raise ValueError("Missing course fields")
            name, role, cases = item["skill"], item["role"], item["cases"]
            where = f"{name} {role} group {str(item['group'])[:80]!r}"
            if role not in (
                "teach",
                "dev",
                "practice",
                "probe",
                "test",
                "protected",
            ) or (role == "protected" and name is not None):
                raise ValueError(
                    f"{where}: Unknown skill or role. Use skill=None for protected"
                )
            probe = role == "probe"
            if not isinstance(cases, (list, tuple)) or not 2 <= len(cases) <= (
                16 if probe else 2
            ):
                raise ValueError(f"{where}: Use pairs or 2–16 probe variations")
            if role != "protected" and (not isinstance(name, str) or name not in kinds):
                raise ValueError(f"{where}: Missing verifier kind")
            if not probe and item.get("cost") is not None:
                raise ValueError(f"{where}: Only probes have a review cost")
            for i, case in enumerate(cases):
                if not isinstance(case, dict) or set(case) != {"prompt", "answer"}:
                    raise ValueError(
                        f"{where}: Each case needs a prompt and verified answer"
                    )
                row = dict(skill=name, role=role, group=item["group"], **case)
                if probe:
                    change = (
                        "base"
                        if not i
                        else (
                            "same"
                            if equivalent(
                                kinds[name], cases[0]["answer"], case["answer"]
                            )
                            else "flip"
                        )
                    )
                    row.update(
                        change=change,
                        cost=item["cost"] if item.get("cost") is not None else 1,
                    )
                yield row

    return EvolveJob.continual(
        rows(),
        kinds=kinds,
        settings=settings,
        verifiers=verifiers,
        verifier_versions=verifier_versions,
    )
