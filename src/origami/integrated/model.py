"""One offline interface for inference, diagnostics and pilot-based decisions."""

from pathlib import Path
from dataclasses import asdict
import time, math
import numpy as np
from .runtime import MLX
from .memory import Memory
from .data import rows, render, softmax
from .views import observe, readout
from .chat import ChatScorer, extractive, chat
from .assessment import Report, Policy, evaluate, paired, recommend


class Model:
    """Local bounded learning and the original integrated inference interface."""

    @staticmethod
    def load(model, *, directory="origami-run", backend="auto"):
        """Bind a local checkpoint for verified learning. No downloads or training."""
        from ..unified import LocalModel

        return LocalModel(model, directory=directory, backend=backend)

    def __init__(self, engine):
        self.engine = engine
        self.memory = Memory()
        self.policy = Policy("full", 3, 1, "native")
        self.verification = False
        self.budget = 1.0
        self.use_chat = False
        self.last = None
        self.last_pilot = None

    @classmethod
    def from_pretrained(cls, model, *, backend="mlx", adapter=None, **kwargs):
        if backend != "mlx":
            raise ValueError("This interface supports the local MLX backend")
        try:
            runtime = MLX(model, **kwargs)
        except ImportError as e:
            raise ImportError(
                "Install origami-local[apple] on Apple Silicon for this interface"
            ) from e
        if adapter is not None:
            runtime.load(adapter)
        return cls(runtime)

    def enable_relational_inference(
        self,
        *,
        memory=True,
        reconstruction=True,
        verification=True,
        compute_budget=2.0,
        k=3,
        method=None,
        chat_mode=True,
    ):
        """Budget in prompt-view equivalents, not seconds. A fractional remainder cannot fund a full rotation."""
        if not 1 <= compute_budget <= 8:
            raise ValueError("compute_budget must be in [1,8]")
        if isinstance(memory, Memory):
            self.memory = memory
        elif not isinstance(memory, bool):
            raise TypeError("Expected Memory or bool")
        self.budget = compute_budget
        self.verification = verification
        self.use_chat = chat_mode
        self.policy = Policy(
            method
            or (
                "none"
                if memory is False
                else "relational" if reconstruction else "bm25"
            ),
            k,
            int(compute_budget) if verification else 1,
            "mean",
        )
        return self

    def _observe(self, data, policy):
        runtime = ChatScorer(self.engine) if self.use_chat else self.engine
        tr, work = observe(
            runtime, data, policy.method, policy.k, policy.views, self.memory
        )
        work.update(chat=self.use_chat, setup=self.engine.setup)
        return tr, work

    def measure(self, dataset, *, policy=None):
        """Label-free signals, with aligned option logits, evidence IDs and hidden-state drift."""
        data = rows(dataset, labels=False)
        return self._observe(data, policy or self.policy)

    def analyze(self, dataset, *, capabilities=None, policy=None):
        data = rows(dataset)
        if capabilities is not None:
            missing = set(capabilities) - {r["skill"] for r in data}
            if missing:
                raise ValueError(f"Unknown skills {sorted(missing)}")
            data = [r for r in data if r["skill"] in capabilities]
        if not data:
            raise ValueError("Select at least one skill")
        pol = policy or self.policy
        if not all(r["choices"] for r in data):
            if any(r["choices"] for r in data):
                raise ValueError("Evaluate text and choices separately")
            from .training import text_report

            return text_report(self, data, pol)
        tr, work = self._observe(data, pol)
        return evaluate(data, tr, work, pol)

    def predict(
        self,
        dataset,
        *,
        policies=None,
        protect=(),
        max_harm=0.0,
        budget=None,
        min_gain=0.0,
    ):
        """Predict a deployment policy using a representative labeled calibration set."""
        data = rows(dataset)
        policies = policies or [
            Policy("full", 3, 1, "native"),
            Policy("bm25", 3, 1),
            Policy("expand", 2, 2),
            Policy("relational", 2, 2),
            Policy("graph", 3, 2),
        ]
        start = time.perf_counter()
        reports = [self.analyze(data, policy=p) for p in policies]
        self.last_pilot = reports
        plan = recommend(
            reports,
            protect=protect,
            max_harm=max_harm,
            budget=budget,
            min_gain=min_gain,
        )
        plan.update(
            acquisition_seconds=time.perf_counter() - start,
            acquisition_positions=sum(r.work["padded"] for r in reports),
            chat=self.use_chat,
        )
        return plan

    def use_plan(self, plan):
        if not plan["chosen"]:
            raise ValueError("No feasible policy")
        self.policy = Policy(**plan["chosen"]["policy"])
        self.use_chat = plan["chat"]
        self.verification = self.policy.views > 1
        self.budget = self.policy.views
        return self

    def verify(self, base, candidate, *, protect=(), max_harm=0.0):
        result = paired(base, candidate)
        delta = {
            k: candidate.skills[k]["accuracy"] - v["accuracy"]
            for k, v in base.skills.items()
        }
        result.update(
            skill_effects=delta, protected=all(delta[k] >= -max_harm for k in protect)
        )
        return result

    def answer(
        self,
        question,
        choices,
        *,
        documents=(),
        policy=None,
        extract=False,
        abstain=False,
    ):
        """One finite-choice decision. Extractive overrides are explicit and never silently enabled."""
        row = rows(
            dict(prompt=question, choices=choices, documents=documents), labels=False
        )[0]
        pol = policy or self.policy
        tr, work = self._observe([row], pol)
        t = tr[0]
        p = readout(t, pol.rule)
        selected = int(p.argmax())
        source = "model"
        if extract:
            if not documents:
                row["documents"] = self.memory.documents
            index = extractive(t, row)
            if index is not None:
                selected = index
                source = "unique_mention"
        if abstain and source == "model" and (len(t["logits"]) < 2 or not t["stable"]):
            selected = None
            source = "abstain"
        result = dict(
            answer=choices[selected] if selected is not None else None,
            index=selected,
            source=source,
            model_probabilities=p.tolist(),
            trace=t,
            work=work,
            policy=asdict(pol),
        )
        self.last = result
        return result

    def generate(
        self,
        question,
        *,
        documents=(),
        max_tokens=64,
        chat_mode=None,
        return_details=False,
        abstain=False,
    ):
        """Greedy text. Optional second check estimates support, never a correctness guarantee."""
        start = time.perf_counter()
        e = self.engine
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a question")
        mode = self.use_chat if chat_mode is None else chat_mode
        mem = Memory(documents) if documents else self.memory
        docs = mem.retrieve(question, self.policy.k, self.policy.method)
        prompt = render(dict(prompt=question, choices=[]), docs)
        if mode:
            prompt = chat(e.kind, prompt)
        result = e.complete(prompt, max_tokens)
        result.update(
            evidence=[d["id"] for d in docs],
            paths=[d["path"] for d in docs],
            check="disabled",
            support_probability=None,
            check_tokens=0,
        )
        if self.verification and docs:
            result["check"] = "budget"
            audit = (
                "Use only the records. Is the proposed answer supported?\n"
                + render(dict(prompt=question, choices=[]), docs)
                + "\nProposed answer: "
                + result["text"]
                + "\nA. Yes\nB. No"
            )
            audit = (chat(e.kind, audit) if mode else audit) + "Answer:"
            length = len(e.encode(audit))
            if length <= min(
                e.max_length,
                (self.budget - 1) * (result["prompt_tokens"] + result["generated"]),
            ):
                logits, _, _ = e.scores([audit])
                support = float(softmax(logits[0, :2])[0])
                result.update(
                    check="supported" if support > 0.5 else "uncertain",
                    support_probability=support,
                    check_tokens=length,
                )
        if abstain and result["check"] != "supported":
            result["text"] = None
        result["total"] = time.perf_counter() - start
        self.last = result
        return result if return_details else result["text"]

    def load_adapter(self, path):
        self.engine.load(path)
        return self

    def detach(self):
        self.engine.detach()
        return self
