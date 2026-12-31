"""Render the public signature index from an installed ORIGAMI distribution."""

import argparse
import inspect
from pathlib import Path

import origami
from origami.unified import (
    CapabilityTracking,
    ReceiverVerification,
    receiver_change,
    receiver_family,
    ConsolidationWindows,
    Homeostasis,
    LocalModel,
    Run,
    SkillMemory,
)
from origami.unified.diagnosis import DiagnosisReport, Repair
from origami.unified.shared import SharedResult
import origami.evolve as evolve
from origami.evolve.harness import Harness
from origami.portable.session import Session


def signature(obj):
    sig = inspect.signature(obj)
    params = list(sig.parameters.values())
    if params and params[0].name == "self":
        sig = sig.replace(parameters=params[1:])
    return str(sig)


def source(obj):
    file = Path(inspect.getfile(inspect.unwrap(obj)))
    package = Path(origami.__file__).parent
    return "../src/origami/" + file.relative_to(package).as_posix()


def render():
    lines = [
        "# Python signature index",
        "",
        "[API contracts](API.md) · [Developer guide](DEVELOPER_GUIDE.md)",
        "",
        "Generated from the installed package with `python tools/api_index.py`. "
        "Use the same version as the checkout. Names link to their implementations. "
        "The first two sections cover both export lists. Selected session methods follow. "
        "Exports include experimental and compatibility interfaces. "
        "For new integrations start with the [API guide](API.md).",
        "",
        "[Evolve exports](#origamievolve) · [Root exports](#origami) · "
        "[RSI](#rsi-methods) · [Evolve](#evolve-methods) · [Session](#session-methods) · "
        "[Runtime](#runtime-methods) · [Compiler](#compiler-methods) · "
        "[Transform](#transform-methods)",
    ]
    for module in (evolve, origami):
        lines.extend(("", "## " + module.__name__, ""))
        for name in sorted(module.__all__, key=str.casefold):
            obj = getattr(module, name)
            lines.append(f"- [`{name}`]({source(obj)}) `{signature(obj)}`")
    lines.extend(
        (
            "",
            "## Consolidation controls",
            "",
            f"- [`ReceiverVerification`]({source(ReceiverVerification)}) `{signature(ReceiverVerification)}`",
            f"- [`receiver_change`]({source(receiver_change)}) `{signature(receiver_change)}`",
            f"- [`receiver_family`]({source(receiver_family)}) `{signature(receiver_family)}`",
            f"- [`CapabilityTracking`]({source(CapabilityTracking)}) `{signature(CapabilityTracking)}`",
            f"- [`ConsolidationWindows`]({source(ConsolidationWindows)}) `{signature(ConsolidationWindows)}`",
            f"- [`Homeostasis`]({source(Homeostasis)}) `{signature(Homeostasis)}`",
        )
    )
    for cls in (
        origami.Nexus,
        origami.Model,
        LocalModel,
        Run,
        SharedResult,
        origami.Geometry,
        origami.Verify,
        SkillMemory,
        origami.Workbench,
        DiagnosisReport,
        Repair,
        origami.RelationalMasteryGate,
        origami.LearningOutcome,
        origami.LearningRuntime,
        origami.AdaptiveVerifier,
        origami.RelationalVerifier,
        origami.ReceiverCorrector,
        origami.OrderLearner,
        origami.BindingLearner,
        origami.InvariantLearner,
        origami.HomeostaticLearner,
        origami.ContinualLearner,
        origami.EvolveJob,
        origami.RSI,
        origami.RecursiveLearner,
        origami.Investigator,
        origami.CodingEngineer,
        origami.TaskSession,
        origami.Draft,
        origami.ProbeSpace,
        evolve.GitVerifier,
        Harness,
        evolve.RelationalTransform,
        evolve.RelationalPolicy,
        origami.ConsensusGate,
        origami.EvidenceIntegrator,
        origami.EvidenceSession,
        origami.EvidenceDecision,
        origami.Evolve,
        origami.LearningPlan,
        Session,
        origami.Runtime,
        origami.Compiler,
        origami.Transform,
    ):
        lines.extend(("", f"## {cls.__name__} methods", ""))
        for name, obj in inspect.getmembers(cls, callable):
            if not name.startswith("_"):
                lines.append(f"- [`{name}`]({source(obj)}) `{signature(obj)}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / "docs" / "SYMBOLS.md"
    text = render()
    if args.check:
        if output.read_text(encoding="utf-8") != text:
            raise SystemExit(
                "Stale API index. Regenerate with python tools/api_index.py"
            )
    else:
        output.write_text(text, encoding="utf-8")
