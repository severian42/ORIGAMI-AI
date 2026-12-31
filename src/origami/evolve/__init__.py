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

from .investigator import Investigator
from .coding_engineer import CodingEngineer, Draft
from .task_session import TaskSession
__all__ += ["Investigator", "CodingEngineer", "Draft", "TaskSession"]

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

from .nexus import ContinualLearner

__all__ += ["ContinualLearner"]

from .homeostasis import HomeostaticLearner, HomeostasisConfig
from .homeostasis_audit import verify_homeostasis

__all__ += ["HomeostasisConfig", "HomeostaticLearner", "verify_homeostasis"]

from .consolidation import ConsolidationConfig, InvariantLearner, score_families, verify_consolidation

__all__ += ["ConsolidationConfig", "InvariantLearner", "score_families", "verify_consolidation"]

from .binding import BindingConfig, BindingLearner, binding_contrast, score_bindings, verify_binding
__all__ += ["BindingConfig", "BindingLearner", "binding_contrast", "score_bindings", "verify_binding"]

from .binding_profile import binding_profile
__all__ += ["binding_profile"]

from .disentangle import OrderLearner, order_contrasts, order_event, order_profile
__all__ += ["OrderLearner", "order_contrasts", "order_event", "order_profile"]

from .position_projection import remove_position_bias
__all__ += ["remove_position_bias"]

from .correction import ReceiverCorrector
__all__ += ["ReceiverCorrector"]

from .receiver_verify import RelationalVerifier
__all__ += ["RelationalVerifier"]

from .adaptive_verify import AdaptiveVerifier

__all__ += ["AdaptiveVerifier"]

from .engram import DynamicEngram
__all__ += ["DynamicEngram"]

from .adaptive_consolidation import AdaptiveConsolidation
__all__ += ["AdaptiveConsolidation"]

from .boundary_discovery import BoundaryDiscovery
__all__ += ["BoundaryDiscovery"]
from .equivalence import RelationCase, SemanticEquivalence
__all__ += ["RelationCase", "SemanticEquivalence"]
from .consequence import Consequence, ConsequenceVerifier
__all__ += ["Consequence", "ConsequenceVerifier"]
from .invariant_memory import InvariantMemory, boundary_pair
__all__ += ["InvariantMemory", "boundary_pair"]

from .consolidate68 import InvariantConsolidator
__all__ += ["InvariantConsolidator"]

from .transport69 import RelationalTransport
__all__ += ["RelationalTransport"]

from .latent70 import LatentComposer
__all__ += ["LatentComposer"]

from .operator71 import RelationalOperator
__all__ += ["RelationalOperator"]

from .ground72 import ConceptGrounder
__all__ += ["ConceptGrounder"]

from .resolve73 import ConceptResolver, ResolutionProbe
__all__ += ["ConceptResolver", "ResolutionProbe"]

from .internalize74 import Discovery, EvidenceInquiry, EvidenceSource
from .imprint74 import EvidenceSkill
__all__ += ["Discovery", "EvidenceInquiry", "EvidenceSource", "EvidenceSkill"]

from .applicability75 import ApplicabilityRouter, InquiryRequest
__all__ += ["ApplicabilityRouter", "InquiryRequest"]

from .temporal76 import TemporalReceiver, TemporalProposal, TemporalBranches
__all__ += ["TemporalReceiver", "TemporalProposal", "TemporalBranches"]

from .lifecycle77 import LifecycleIntent, LifecycleReceiver, LifecycleReview, LifecycleSkills, MemoryChange, MemoryDecision, MemoryLifecycle
__all__ += ["LifecycleIntent", "LifecycleReceiver", "LifecycleReview", "LifecycleSkills", "MemoryChange", "MemoryDecision", "MemoryLifecycle"]

from .scope78 import ScopeBank, ScopeDecision, ScopeRouter, discover_scope, scope_worlds
__all__ += ["ScopeBank", "ScopeDecision", "ScopeRouter", "discover_scope", "scope_worlds"]

from .credit79 import CreditPolicy, RepairCredit, repair_credit
__all__ += ["CreditPolicy", "RepairCredit", "repair_credit"]

from .diagnosis80 import Diagnosis, DiagnosisPolicy
__all__ += ["Diagnosis", "DiagnosisPolicy"]

from .runtime import LearningRuntime, compile_course
__all__ += ["LearningRuntime", "compile_course"]

from .runtime import RelationalMasteryGate, LearningOutcome, verify_compounding

__all__ += ["RelationalMasteryGate", "LearningOutcome", "verify_compounding"]

from .contrast import Contrast, contrast_anchor, contrast_loss, contrast_profile

__all__ += ["Contrast", "contrast_anchor", "contrast_loss", "contrast_profile"]

from .verified_outcomes import Witness, consequence_loss, find_witness

__all__ += ["Witness", "consequence_loss", "find_witness"]

from .consequence_audit import Acquisition, consequence_profile

__all__ += ["Acquisition", "consequence_profile"]

from .lesson_discovery import LessonDecision, discover_lesson

__all__ += ["LessonDecision", "discover_lesson"]

from .lesson_selection import select_lessons

__all__ += ["select_lessons"]

from .relational_transform import RelationalTransform

__all__ += ["RelationalTransform"]

from .relational_policy import PolicyDecision, RelationalPolicy, mapped_signals, response_codes

__all__ += ["PolicyDecision", "RelationalPolicy", "mapped_signals", "response_codes"]
