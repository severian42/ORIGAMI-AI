"""Verified local self-training and reversible adapter branches."""

from .engine import Evolve, EvolveConfig
from .traces import numeric_answer

__all__ = ["Evolve", "EvolveConfig", "numeric_answer"]


def load_verified(model, fold, report, *, device="auto", max_weight_gb=4):
    """Load a local fold bound to its passing report. Use only trusted local files.

    This checks consistency and policy, not authorship or the truth of an external report.
    """
    import json
    from pathlib import Path
    from .engine import release_reasons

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
    cfg = EvolveConfig(**data["settings"])
    final = data["audit"]
    if (
        not isinstance(final, dict)
        or "target" not in final
        or len(final) < 2
        or final.keys() != data["baseline"].keys()
        or not any(r["promoted"] is True for r in data["rounds"])
        or data["identifier"] != data["rounds"][-1]["identifier"]
        or data["reasons"]
        or release_reasons(final, cfg)
    ):
        raise ValueError("Inconsistent Evolve audit")
    session = Evolve(model, config=cfg, device=device, max_weight_gb=max_weight_gb)
    try:
        if session.mount(fold) != data["identifier"]:
            raise ValueError("Adapter differs from the audited fold")
        return session
    except BaseException:
        session.close()
        raise


__all__ += ["load_verified"]

from .lesson import prepare, from_source, save_lesson, starter, validate

__all__ += ["prepare", "from_source", "save_lesson", "starter", "validate"]
