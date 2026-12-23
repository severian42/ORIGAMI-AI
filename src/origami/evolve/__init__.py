"""Verified local self-training and reversible adapter branches."""

from .engine import Evolve, EvolveConfig
from .evidence import validate_report
from .traces import numeric_answer

__all__ = ["Evolve", "EvolveConfig", "numeric_answer"]


def load_verified(
    model, fold, report, *, device="auto", max_weight_gb=4, backend="auto"
):
    """Load a local fold bound to its passing report. Use only trusted local files.

    This checks consistency and policy, not authorship or the truth of an external report.
    """
    import json
    from pathlib import Path
    from .evidence import digest_report

    path = Path(report)
    if path.stat().st_size > 8_000_000:
        raise ValueError("Oversized Evolve report")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema") != "origami.evolve.v1"
        or data.get("accepted") is not True
    ):
        raise ValueError("A passing Evolve audit is required")
    cfg = validate_report(data)
    fingerprint = digest_report(data) if "selective" in data["settings"] else ""
    session = Evolve(
        model,
        config=cfg,
        device=device,
        max_weight_gb=max_weight_gb,
        backend=(
            data.get("backend", "auto")
            if backend == "auto" and device == "auto"
            else backend
        ),
    )
    try:
        if session.mount(fold, audit_digest=fingerprint) != data["identifier"]:
            raise ValueError("Adapter differs from the audited fold")
        return session
    except BaseException:
        session.close()
        raise


__all__ += ["load_verified", "validate_report"]

from .git_rules import GitVerifier
from .omni import omni_lesson, omni_prompt

__all__ += ["GitVerifier", "omni_lesson", "omni_prompt"]

from .lesson import prepare, from_source, save_lesson, starter, validate, review_lesson

__all__ += [
    "prepare",
    "from_source",
    "save_lesson",
    "starter",
    "validate",
    "review_lesson",
]

from .guide import DecisionGuide

__all__ += ["DecisionGuide"]

from .predictive import LearningPlan, CorrectionForecast

__all__ += ["LearningPlan", "CorrectionForecast"]

from .rsi import RSI

__all__ += ["RSI"]
