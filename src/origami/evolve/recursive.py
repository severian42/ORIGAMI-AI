"""Learn a bounded acquisition and rehearsal policy across fresh adapters."""

from __future__ import annotations
import json
import math
from pathlib import Path
from time import perf_counter

from .artifacts import write_once
from .evidence import digest_report
from .inquiry import ProbeSpace, Strategy
from .rsi import RSI

# A fixed action set, not a mutable verifier, evaluation panel or release threshold.
EXPERTS = (
    Strategy((0, 0, 1, 0, 0), 0.0, "paired"),
    Strategy((0.60, 0.32, 0, 0, 0.08), 0.5, "paired"),
    Strategy(),
)
FORMAT = "origami.recipe/1"


def utility(rounds):
    """Mean retained validation utility. Rejected candidates earn no incremental credit."""
    if not rounds:
        raise ValueError("Expected validation rounds")
    scores = []
    for row in rounds:
        t = row["retained"]["target"]
        if not (
            0 < t["pairs"]
            and 0 <= 2 * t["both"] <= t["correct"] <= t["n"] == 2 * t["pairs"]
        ):
            raise ValueError("Need complete validation pairs")
        scores.append(0.75 * t["both"] / t["pairs"] + 0.25 * t["correct"] / t["n"])
    return sum(scores) / len(scores)


def _mix(totals):
    # Exponential weights with bounded rewards and a temperature fixed before learning.
    scale = 4
    weights = [math.exp(scale * (x - max(totals))) for x in totals]
    p = [w / sum(weights) for w in weights]

    def mean(values):
        return min(1.0, sum(a * b for a, b in zip(p, values, strict=True)))

    return Strategy(
        tuple(mean(c) for c in zip(*(e.weights for e in EXPERTS))),
        mean(e.counterfactual for e in EXPERTS),
        (
            "adaptive"
            if mean(e.rehearsal == "adaptive" for e in EXPERTS) > 0.5
            else "paired"
        ),
    )


def _contract(task, space):
    if not isinstance(task, RSI) or not isinstance(space, ProbeSpace):
        raise TypeError("Use (RSI, ProbeSpace) skills")
    d = task.lesson()
    if {x.get("pair") for x in d["discover"]} != set(space._keys):
        raise ValueError("Practice and inquiry IDs must match")
    # Bind fixed settings. Prompts of old protected capabilities may be shared.
    settings = {
        k: v
        for k, v in d["settings"].items()
        if k not in ("counterfactual", "rehearsal", "seed")
    }
    rows = (
        d["lessons"]
        + d["discover"]
        + d["calibration"]
        + d["validation"]["target"]
        + d["test"]["target"]
    )
    for group in (task._development or {}, task._transfer or {}):
        for panel in group.values():
            rows.extend(panel)
    prompts = sorted(
        {digest_report(" ".join(x["prompt"].casefold().split())) for x in rows}
    )
    return digest_report(settings), prompts


def _check_hash(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("Invalid fingerprint")


class RecursiveLearner:
    """Experimental, offline strategy transfer. An instance contains no adapter or test outcomes."""

    def __init__(self, *, budget):
        if type(budget) is not int or not 1 <= budget <= 512:
            raise ValueError("Invalid review budget")
        self._budget = budget
        self._totals = [0.0] * len(EXPERTS)
        self._seen = set()
        self._history = []
        self._model = None
        self._contract = None

    @property
    def strategy(self):
        """Current mixture. The empty history gives the equal-weight control."""
        return _mix(self._totals)

    @property
    def strongest_fixed(self):
        """Best cumulative source expert. Ties choose the earlier expert."""
        return EXPERTS[self._totals.index(max(self._totals))]

    def _guard(self, contract, prompts):
        if self._contract is not None and contract != self._contract:
            raise ValueError("Keep the lesson settings and acceptance rules fixed")
        if self._seen.intersection(prompts):
            raise ValueError("Target prompts overlap prior source skills")

    def _update(self, row):
        for key in ("task", "model", "contract", "space", "trials"):
            _check_hash(row[key])
        if self._model is not None and self._model != row["model"]:
            raise ValueError("Cannot pool different base models")
        if not row["prompts"]:
            raise ValueError("Missing target fingerprints")
        for h in row["prompts"]:
            _check_hash(h)
        self._guard(row["contract"], row["prompts"])
        scores = row["utilities"]
        if len(scores) != len(EXPERTS) + 1 or any(
            type(x) not in (int, float) or not 0 <= x <= 1 for x in scores
        ):
            raise ValueError("Invalid source utilities")
        if row["before"] != self.strategy.as_dict():
            raise ValueError("Broken strategy history")
        self._totals = [x + y for x, y in zip(self._totals, scores[:-1], strict=True)]
        self._model = row["model"]
        self._contract = row["contract"]
        self._seen.update(row["prompts"])
        self._history.append(row)

    def _state(self):
        return dict(
            format=FORMAT,
            budget=self._budget,
            history=self._history,
            strategy=self.strategy.as_dict(),
            strongest_fixed=self.strongest_fixed.as_dict(),
        )

    @classmethod
    def fit(
        cls,
        model,
        skills,
        *,
        out,
        budget=2,
        seed=42,
        backend="auto",
        device="auto",
        max_weight_gb=8,
        progress=None,
    ):
        """Compare three fixed experts and the previous mixture on each source skill.
        Only fixed experts update the mixture. The fourth trial is a prospective check.
        Each run starts fresh and stops at validation. Supply labelled, disjoint lessons.
        """
        if not 2 <= len(skills) <= 32:
            raise ValueError("Use 2–32 disjoint source skills")
        skills = tuple(skills)
        learner = cls(budget=budget)
        seen = set()
        settings = set()
        for task, space in skills:
            contract, prompts = _contract(task, space)
            settings.add(contract)
            if seen.intersection(prompts) or len(settings) > 1:
                raise ValueError(
                    "Use disjoint target prompts and identical fixed settings"
                )
            seen.update(prompts)
        dest = Path(out)
        dest.mkdir(parents=True, exist_ok=False)
        started = perf_counter()
        for i, (task, space) in enumerate(skills):
            trials = []
            contract, prompts = _contract(task, space)
            before = learner.strategy
            for j, strategy in enumerate((*EXPERTS, before)):
                result = task.run(
                    model,
                    mode="inquiry",
                    budget=budget,
                    inquiry=space.inquiry(strategy),
                    out=dest / f"source-{i}-{j}",
                    settings={"seed": seed},
                    backend=backend,
                    device=device,
                    max_weight_gb=max_weight_gb,
                    development_only=True,
                    expected_model=learner._model if not trials else trials[0]["model"],
                )
                trials.append(
                    dict(
                        model=result["identity"]["model"],
                        utility=utility(result["development"]["rounds"]),
                        decision=digest_report(result),
                    )
                )
            row = dict(
                task=task._fingerprint(),
                model=trials[0]["model"],
                contract=contract,
                space=space.fingerprint(),
                prompts=prompts,
                trials=digest_report(trials),
                utilities=[x["utility"] for x in trials],
                before=before.as_dict(),
            )
            learner._update(row)
            if progress:
                progress(
                    dict(
                        source=i,
                        utilities=list(row["utilities"]),
                        strategy=learner.strategy.as_dict(),
                        seconds=perf_counter() - started,
                    )
                )
        state = learner._state()
        write_once(
            dest / "recipe.json",
            json.dumps(
                dict(state=state, sha256=digest_report(state)),
                allow_nan=False,
                indent=2,
            ).encode(),
        )
        return learner

    @classmethod
    def load(cls, path):
        """Replay a locally trusted recipe. Digests detect accidental edits, not malicious rewrites."""
        path = Path(path)
        if path.stat().st_size > 32_000_000:
            raise ValueError("Oversized strategy file")
        try:
            doc = json.loads(path.read_bytes())
            state = doc["state"]
            if (
                doc["sha256"] != digest_report(state)
                or state["format"] != FORMAT
                or not 2 <= len(state["history"]) <= 32
            ):
                raise ValueError("Invalid strategy file")
            learner = cls(budget=state["budget"])
            for row in state["history"]:
                learner._update(row)
            if learner._state() != state:
                raise ValueError("Strategy replay mismatch")
            return learner
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError("Malformed strategy file") from exc

    def run(
        self,
        model,
        task,
        space,
        *,
        out,
        backend="auto",
        device="auto",
        seed=42,
        max_weight_gb=8,
        control=None,
        records=True,
        verify=None,
        review=None,
    ):
        """Learn a fresh skill with a frozen recipe. Never feed the audit back into fit."""
        if not self._history:
            raise ValueError("Fit or load a recipe first")
        self._guard(*_contract(task, space))
        recipes = {
            None: self.strategy,
            "initial": _mix([0.0] * len(EXPERTS)),
            "fixed": self.strongest_fixed,
            "uncertainty": EXPERTS[0],
            "frozen": self.strategy,
        }
        if control not in recipes:
            raise ValueError("Unknown control")
        return task.run(
            model,
            out=out,
            mode="inquiry",
            budget=self._budget,
            inquiry=space.inquiry(recipes[control], frozen=control == "frozen"),
            backend=backend,
            device=device,
            settings={"seed": seed},
            records=records,
            verify=verify,
            review=review,
            max_weight_gb=max_weight_gb,
            expected_model=self._model,
        )

    def verify_sources(self, directory):
        """Recompute the outer update from local source decisions without loading a model.

        The receipt binds the saved validation counters. It does not rerun generation.
        """
        root = Path(directory)
        trials_count = updates = 0
        seconds = 0.0
        try:
            for i, row in enumerate(self._history):
                trials = []
                for j, strategy in enumerate((*EXPERTS, Strategy(**row["before"]))):
                    dest = root / f"source-{i}-{j}"
                    p = dest / "decision.json"
                    if p.stat().st_size > 64_000_000:
                        raise ValueError("Oversized source decision")
                    d = json.loads(p.read_bytes())
                    identity = d["identity"]
                    q = identity["inquiry"]
                    if (
                        d["status"] != "developed"
                        or d["accepted"] is not False
                        or "report" in d
                        or (dest / "report.json").exists()
                        or (dest / "skill.safetensors").exists()
                        or d["task_sha256"] != row["task"]
                        or identity["model"] != row["model"]
                        or identity["review_budget"] != self._budget
                        or q["frozen"] is not False
                        or q["strategy"] != strategy.as_dict()
                        or q["space"] != row["space"]
                    ):
                        raise ValueError("Inconsistent development run")
                    trials.append(
                        dict(
                            model=identity["model"],
                            utility=utility(d["development"]["rounds"]),
                            decision=digest_report(dict(d, report=None)),
                        )
                    )
                    seconds += d["seconds"]
                    updates += d["work"]["updates"]
                    trials_count += 1
                if (
                    digest_report(trials) != row["trials"]
                    or [t["utility"] for t in trials] != row["utilities"]
                ):
                    raise ValueError("Source receipt mismatch")
        except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError("Malformed source records") from exc
        return dict(
            skills=len(self._history),
            trials=trials_count,
            updates=updates,
            seconds=seconds,
        )
