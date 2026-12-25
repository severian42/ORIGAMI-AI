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

from .inquiry import ProbeSpace, Strategy, Inquiry

__all__ += ["ProbeSpace", "Strategy", "Inquiry"]

from .recursive import RecursiveLearner

__all__ += ["RecursiveLearner"]

from .invariant import FormatCase, format_rows, order_readout, format_diagnostics

__all__ += ["FormatCase", "format_rows", "order_readout", "format_diagnostics"]

from .adaptive import StrategyEvidence, select_strategy

__all__ += ["StrategyEvidence","select_strategy"]

from .curriculum import curriculum_rows, predict_coordinates

__all__ += ["curriculum_rows", "predict_coordinates"]

from .mastery import MasteryGate, MasterySchedule, reciprocal_loss, reciprocal_readout
from .composition import RelationSpace

__all__ += ["MasteryGate", "MasterySchedule", "reciprocal_loss", "reciprocal_readout", "RelationSpace"]

from .discovery import DiscoveryFrame, StrategyDiscovery

__all__ += ["DiscoveryFrame", "StrategyDiscovery"]

from .receiver import ReceiverFrame, ReceiverPolicy

__all__ += ["ReceiverFrame", "ReceiverPolicy"]

from .receiver_session import ReceiverTrial

__all__ += ["ReceiverTrial"]

from .synthesis_session import SynthesizedReceiver

__all__ += ["SynthesizedReceiver"]

from .context_session import ContextualReceiver

__all__ += ["ContextualReceiver"]

from .crossed import CrossedReceiver

__all__ += ["CrossedReceiver"]

from .dynamics import DynamicsReceiver, discover_dynamics
from .dynamics_language import CommandReader

__all__ += ["DynamicsReceiver", "discover_dynamics", "CommandReader"]

from .dynamics_probe import ProbedCommands, resolve_commands

__all__ += ["ProbedCommands", "resolve_commands"]

from .identification import SystemModel, identify_system
from .system_grounding import GroundingTrial

__all__ += ["SystemModel", "identify_system", "GroundingTrial"]

from .observations import ObservationModel, discover_observations

__all__ += ["ObservationModel", "discover_observations"]

from .job import EvolveJob

__all__ += ["EvolveJob"]
