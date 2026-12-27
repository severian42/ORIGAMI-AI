"""ORIGAMI Operational Relational Intelligence Framework."""

from .geometry import geometry
from .tangent import tangent_step_
from .safe_tangent import bounded_step_
from .transition_clock import agreement, fit_clock, predict_clock
from .witness import CautiousGate, witness_probe
from .relational_gate import GateRecipe, RelationalGate
from .spectral_control import SpectralController, SpectralRule, relation_probe
from .relational import Transport, supervise
from .grok_control import GrokController, Action
from .feedback import FeedbackController
from .order_aware import OrderController
from .placement import RankBudget, specificity as placement_scores
from .mlx_spectrum import lfm3_spectral_step
from .mlx_placement import Placement, plan_lfm3, lfm3_adapters
from .weight_control import WeightController
from .transformer_control import HiddenGrokController
from .recovery import recover_symmetry
from .quotient import compile_readout, permutation_labels
from .ml import Classifier, predict as _classifier_predict

__all__ = [
    "Config",
    "run",
    "forecast",
    "batches",
    "finetune",
    "schedule",
    "apply_recipe",
    "train",
    "Classifier",
    "predict",
    "geometry",
    "tangent_step_",
    "bounded_step_",
    "agreement",
    "fit_clock",
    "predict_clock",
    "CautiousGate",
    "witness_probe",
    "GateRecipe",
    "RelationalGate",
    "SpectralController",
    "SpectralRule",
    "relation_probe",
    "Transport",
    "supervise",
    "GrokController",
    "Action",
    "FeedbackController",
    "OrderController",
    "RankBudget",
    "placement_scores",
    "Placement",
    "plan_lfm3",
    "lfm3_adapters",
    "lfm3_spectral_step",
    "WeightController",
    "HiddenGrokController",
    "recover_symmetry",
    "compile_readout",
    "permutation_labels",
]
from .core import Config, run, forecast, batches


def finetune(
    model, data, out, config=Config(), *, compare=False, plan_only=False, **kwargs
):
    """Run a local causal-LM LoRA experiment from a JSONL directory."""
    from .llm import LanguageTask

    task = LanguageTask(
        model, data, seed=config.seed, include_test=not plan_only, **kwargs
    )
    return run(task, out, config, compare=compare, plan_only=plan_only)


def schedule(recipe, train_rows):
    """Return source-stratified row indices in the exact local draw order."""
    from pathlib import Path
    import json

    if not isinstance(recipe, dict):
        recipe = json.loads(Path(recipe).read_text(encoding="utf8"))
    train_rows = list(train_rows)
    if "train" in recipe.get("info", {}).get("sha256", {}):
        import hashlib

        digest = hashlib.sha256(
            json.dumps(list(train_rows), sort_keys=True).encode()
        ).hexdigest()
        if digest != recipe["info"]["sha256"]["train"]:
            raise ValueError("Training rows or order changed")
    pools = {k: [] for k in recipe["sources"]}
    for i, r in enumerate(train_rows):
        pools[r["source"]].append(i)
    expected = recipe.get("info", {}).get("counts", {}).get("train")
    if expected and expected != {k: len(v) for k, v in pools.items()}:
        raise ValueError("Source sizes differ from the recipe")
    if not recipe["steps"]:
        return []
    members = list(pools.values())
    return [
        members[s][j]
        for batch in batches(
            recipe["counts"], list(map(len, members)), recipe["steps"], recipe["seed"]
        )
        for s, j in batch
    ]


def apply_recipe(model, data, recipe, out, *, device="auto"):
    """Train from a locked recipe, without pilot, gate or test data."""
    from pathlib import Path
    import json
    from .llm import LanguageTask
    from .data import load

    r = json.loads(Path(recipe).read_text(encoding="utf8"))
    info = r["info"]
    if not r["steps"]:
        raise ValueError("The guard chose no update")
    if "sha256" not in info or "targets" not in info:
        raise ValueError("Need a language-model recipe")
    rows, meta = load(data, train_only=True)
    if meta["sha256"]["train"] != info["sha256"]["train"]:
        raise ValueError("Training rows or order changed")
    if sorted(meta["counts"]["train"]) != r["sources"]:
        raise ValueError("Source mismatch")
    if (
        len(r["counts"]) != len(r["sources"])
        or any(type(x) != int or x < 0 for x in r["counts"])
        or sum(r["counts"]) != r["config"]["batch"]
    ):
        raise ValueError("Invalid allocation")
    if r["steps"] != r["config"]["steps"] or type(r["steps"]) != int or r["steps"] < 1:
        raise ValueError("Invalid steps")
    if (
        not info.get("checkpoint_sha256")
        and Path(model).resolve().name != info["model"]
    ):
        raise ValueError("Use the same base-model directory name")
    target = Path(out)
    if target.exists() and any(target.iterdir()):
        raise ValueError("Choose a new output directory")
    task = LanguageTask(
        model,
        data,
        seed=r["seed"],
        device=device,
        train_only=True,
        **{k: info[k] for k in ("rank", "lr", "layers", "targets", "max_length")},
    )
    if (
        info.get("checkpoint_sha256")
        and task.info["checkpoint_sha256"] != info["checkpoint_sha256"]
    ):
        raise ValueError("Base checkpoint changed")
    if task.info["trainable"] != info["trainable"]:
        raise ValueError("Adapter shape mismatch")
    task.train(r["counts"], r["steps"], r["seed"])
    task.save(target)


def train(
    model,
    data,
    out,
    *,
    steps=24,
    batch=8,
    seed=42,
    policy="balanced",
    evaluate=True,
    **kwargs,
):
    """Fit on a loaded MLX Model, or use the legacy fixed allocation for a directory."""
    if isinstance(model, Model):
        if not evaluate:
            raise ValueError(
                "MLX training selects against validation. Supply a validation panel."
            )
        if policy == "balanced":
            policy = None
        if policy is not None and not isinstance(policy, Policy):
            raise ValueError("Use a Policy with MLX")
        return Trainer(model).train(
            data,
            out=out,
            steps=steps,
            batch_size=batch,
            seed=seed,
            policy=policy,
            **kwargs,
        )
    from pathlib import Path
    import numpy as np
    from .core import apportion, _json
    from .llm import LanguageTask

    if (
        policy not in ("balanced", "proportional")
        or type(steps) != int
        or type(batch) != int
        or min(batch, steps) < 1
    ):
        raise ValueError(
            "Choose balanced or proportional and positive integer steps and batch size"
        )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    task = LanguageTask(model, data, seed=seed, train_only=not evaluate, **kwargs)
    if policy == "balanced" and batch < len(task.sources):
        raise ValueError("Balanced batches need one slot per source")
    a = apportion(
        task.sizes if policy == "proportional" else [1] * len(task.sizes), batch
    )
    recipe = dict(
        sources=task.sources,
        counts=list(a),
        steps=steps,
        seed=seed,
        policy=policy,
        config=dict(steps=steps, batch=batch),
        info=task.info,
    )
    _json(out / "recipe.json", recipe)
    task.train(a, steps, seed)
    task.save(out / "model")
    result = dict(recipe=recipe, planning_steps=0, **task.work)
    if evaluate:
        scores = task.evaluate("test")
        result.update(test=scores, mean=float(np.mean(list(scores.values()))))
    _json(out / "metrics.json", result)
    return result


from .integrated import Model, Trainer, Policy, Report, Memory, paired, recommend

__version__ = "9.1.0"


def predict(path, x, **kwargs):
    """Pilot intervention forecast on a Model, or legacy NumPy classifier prediction."""
    if isinstance(path, Model):
        return path.predict(x, **kwargs)
    return _classifier_predict(path, x, **kwargs)


def measure(model, dataset, **kwargs):
    return model.measure(dataset, **kwargs)


def analyze(model, dataset, **kwargs):
    return model.analyze(dataset, **kwargs)


def infer(model, question, *, choices=None, **kwargs):
    return (
        model.generate(question, **kwargs)
        if choices is None
        else model.answer(question, choices, **kwargs)
    )


def verify(reference, candidate, **kwargs):
    return paired(reference, candidate, **kwargs)


def memory(documents=()):
    return Memory(documents)


__all__ += [
    "Model",
    "Trainer",
    "Memory",
    "Policy",
    "Report",
    "paired",
    "recommend",
    "measure",
    "analyze",
    "infer",
    "verify",
    "memory",
]

from .integrated.workflow import Workflow, diagnosis

__all__ += ["Workflow", "diagnosis"]

from .integrated.dashboard import dashboard

__all__.append("dashboard")

from .studio import Origami, Settings, Train, Inference, Compiler
__all__ += ["Origami", "Settings", "Train", "Inference", "Compiler"]

from .free import InferenceEngine, Timeline

__all__ += ["InferenceEngine", "Timeline"]
from .free import ScopedEngine
__all__.append("ScopedEngine")

from .receiver import ReceiverEngine

__all__.append("ReceiverEngine")

from .receiver.audit import audit_change

__all__.append("audit_change")

from .completion import CompletionEngine
from .completion.bindings import BindingEngine

__all__ += ["CompletionEngine", "BindingEngine"]

from .binding import AutonomousBinder
from .binding.factorial import measure_binding

__all__ += ["AutonomousBinder", "measure_binding"]

from .binding.stability import binding_stability
__all__.append("binding_stability")

from .adaptive import AdaptiveInference
__all__.append("AdaptiveInference")

from .intrinsic import Intrinsic, Desk, Evidence
__all__ += ["Intrinsic", "Desk", "Evidence"]

from .intrinsic import Continuous, RelationPage, Readout
__all__ += ["Continuous", "RelationPage", "Readout"]

from .intrinsic import RelationalEngine, RelationMemory, Relation, Question, Budget, fit_direction
__all__ += ["RelationalEngine", "RelationMemory", "Relation", "Question", "Budget", "fit_direction"]

from .portable.discovery import discover_models, resolve_checkpoint
from .portable.calibration import Calibration
__all__ += ["discover_models", "resolve_checkpoint", "Calibration"]
from .portable import from_pretrained, Transform
__all__ += ["from_pretrained", "Transform"]

from .portable.runtime import Runtime, Response as RuntimeResponse, autonomous, from_torch
__all__ += ["Runtime", "RuntimeResponse", "autonomous","from_torch"]

from .auditing import AuditResult, Receiver, ControlReport, load_evidence
__all__ += ["AuditResult", "Receiver", "ControlReport", "load_evidence"]

from .auditing.acceptance import AcceptanceSuite, AcceptanceReport
__all__ += ["AcceptanceSuite", "AcceptanceReport"]

from .anchoring import auto_plan, DeltaAnchor, selectivity_loss
from .bridge import fit_bridge
from .cache_check import check_cache
from .quantize import SalienceQuantizer
from .xray import xray

__all__ += [
    "auto_plan", "DeltaAnchor", "selectivity_loss", "fit_bridge",
    "check_cache", "SalienceQuantizer", "xray",
]

from .portable.classifier import from_classifier, ClassifierSession
from .portable.sensitivity import SensitivityReport
from .portable.inverse import ReconstructionError

__all__ += ["from_classifier", "ClassifierSession", "SensitivityReport", "ReconstructionError"]

from .evolve import DecisionGuide, Evolve, EvolveConfig

__all__ += ["DecisionGuide", "Evolve", "EvolveConfig"]

from .fusion import EvidenceIntegrator, EvidenceSession, EvidenceDecision
__all__ += ["EvidenceIntegrator", "EvidenceSession", "EvidenceDecision"]

from .consensus import ConsensusGate
__all__ += ["ConsensusGate"]

from .evolve.predictive import LearningPlan, CorrectionForecast
__all__ += ["LearningPlan", "CorrectionForecast"]

from .evolve import RSI, RecursiveLearner, ProbeSpace, Strategy, Inquiry
__all__ += ["RSI", "RecursiveLearner", "ProbeSpace", "Strategy", "Inquiry"]

from .evolve import EvolveJob

__all__ += ["EvolveJob"]

from .evolve import ContinualLearner

__all__ += ["ContinualLearner"]

from .evolve import HomeostaticLearner, HomeostasisConfig
from .evolve import verify_homeostasis

__all__ += ["HomeostasisConfig", "HomeostaticLearner", "verify_homeostasis"]

from .evolve import ConsolidationConfig, InvariantLearner, score_families, verify_consolidation

__all__ += ["ConsolidationConfig", "InvariantLearner", "score_families", "verify_consolidation"]

from .evolve import BindingConfig, BindingLearner, binding_contrast, score_bindings, verify_binding
__all__ += ["BindingConfig", "BindingLearner", "binding_contrast", "score_bindings", "verify_binding"]

from .evolve import binding_profile
__all__ += ["binding_profile"]

from .evolve import OrderLearner, order_contrasts, order_event, order_profile
__all__ += ["OrderLearner", "order_contrasts", "order_event", "order_profile"]

from .evolve import remove_position_bias
__all__ += ["remove_position_bias"]

from .evolve import ReceiverCorrector
__all__ += ["ReceiverCorrector"]

from .evolve import RelationalVerifier
__all__ += ["RelationalVerifier"]

from .evolve import AdaptiveVerifier

__all__ += ["AdaptiveVerifier"]

from .evolve import DynamicEngram
__all__ += ["DynamicEngram"]

from .evolve import AdaptiveConsolidation
__all__ += ["AdaptiveConsolidation"]

from .evolve import BoundaryDiscovery
__all__ += ["BoundaryDiscovery"]
from .evolve import RelationCase, SemanticEquivalence
__all__ += ["RelationCase", "SemanticEquivalence"]
from .evolve import Consequence, ConsequenceVerifier
__all__ += ["Consequence", "ConsequenceVerifier"]
from .evolve import InvariantMemory, boundary_pair
__all__ += ["InvariantMemory", "boundary_pair"]

from .evolve import InvariantConsolidator
__all__ += ["InvariantConsolidator"]

from .evolve import RelationalTransport
__all__ += ["RelationalTransport"]

from .evolve import LatentComposer
__all__ += ["LatentComposer"]

from .evolve import RelationalOperator
__all__ += ["RelationalOperator"]

from .evolve import ConceptGrounder
__all__ += ["ConceptGrounder"]

from .evolve import ConceptResolver, ResolutionProbe
__all__ += ["ConceptResolver", "ResolutionProbe"]

from .evolve.internalize74 import Discovery, EvidenceInquiry, EvidenceSource
from .evolve.imprint74 import EvidenceSkill
__all__ += ["Discovery", "EvidenceInquiry", "EvidenceSource", "EvidenceSkill"]

from .evolve import ApplicabilityRouter, InquiryRequest
__all__ += ["ApplicabilityRouter", "InquiryRequest"]

from .evolve import TemporalReceiver, TemporalProposal, TemporalBranches
__all__ += ["TemporalReceiver", "TemporalProposal", "TemporalBranches"]

from .evolve import LifecycleIntent, LifecycleReceiver, LifecycleReview, LifecycleSkills, MemoryChange, MemoryDecision, MemoryLifecycle
__all__ += ["LifecycleIntent", "LifecycleReceiver", "LifecycleReview", "LifecycleSkills", "MemoryChange", "MemoryDecision", "MemoryLifecycle"]

from .evolve import ScopeBank, ScopeDecision, ScopeRouter, discover_scope, scope_worlds
__all__ += ["ScopeBank", "ScopeDecision", "ScopeRouter", "discover_scope", "scope_worlds"]

from .evolve import CreditPolicy, RepairCredit, repair_credit
__all__ += ["CreditPolicy", "RepairCredit", "repair_credit"]

from .evolve import Diagnosis, DiagnosisPolicy
__all__ += ["Diagnosis", "DiagnosisPolicy"]

from .evolve import LearningRuntime, compile_course
__all__ += ["LearningRuntime", "compile_course"]

from .evolve import RelationalMasteryGate, LearningOutcome, verify_compounding

__all__ += ["RelationalMasteryGate", "LearningOutcome", "verify_compounding"]
