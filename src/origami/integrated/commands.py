"""Integrated workflow commands. The original CLI stays available."""

import json
from pathlib import Path
from . import Model, Policy, Report, Trainer, Memory, paired
from .workflow import Workflow


def register(cmd):
    for name, helptext in [
        ("ask", "Generate text or answer a choice question using local evidence"),
        ("audit", "Measure capability and response to changes on labeled examples"),
        ("calibrate", "Select a retrieval policy and verify on separate cases"),
        ("tune", "Fit and select a local MLX LoRA adapter"),
        ("compare", "Compare two paired reports without loading a model"),
    ]:
        p = cmd.add_parser(name, help=helptext, description=helptext)
        p.set_defaults(integrated=True)
        if name == "compare":
            p.add_argument("reference")
            p.add_argument("candidate")
            p.add_argument("--html", help="Create a local paired report")
            continue
        p.add_argument(
            "--model", required=True, help="smol, lfm or local checkpoint directory"
        )
        p.add_argument("--memory-limit", default="24GB")
        p.add_argument("--max-length", type=int, default=2048)
        p.add_argument(
            "--plain",
            action="store_true",
            help="Use raw completion prompts instead of chat formatting",
        )
        if name != "tune":
            p.add_argument("--adapter")
        if name != "calibrate":
            p.add_argument(
                "--method",
                choices=["full", "bm25", "expand", "graph", "relational", "none"],
                default="relational" if name == "ask" else "full",
            )
            p.add_argument("-k", type=int, default=2)
        if name in ("ask", "audit"):
            p.add_argument("--views", type=int, default=1)
            p.add_argument(
                "--rule", choices=["mean", "native", "prob", "robust"], default="mean"
            )
            p.add_argument("--memory", help="JSON array of evidence passages")
            p.add_argument("--plan", help="Apply a saved calibration plan")
        if name == "ask":
            p.add_argument("question")
            p.add_argument("--choice", action="append")
            p.add_argument("--max-tokens", type=int, default=64)
            p.add_argument("--extract", action="store_true")
            p.add_argument("--abstain", action="store_true")
        else:
            p.add_argument("--data", required=True)
            p.add_argument("--out", required=True)
        if name in ("tune", "calibrate"):
            p.add_argument("--protect", action="append", default=[])
            p.add_argument("--max-harm", type=float, default=0.0)
        if name == "calibrate":
            p.add_argument("--check", required=True)
            p.add_argument("--budget", type=float)
            p.add_argument("--all", action="store_true")
        if name == "tune":
            p.add_argument("--validation", required=True)
            p.add_argument(
                "--objective",
                choices=["auto", "ce", "hard", "relational"],
                default="auto",
            )
            for flag, default in [
                ("steps", 24),
                ("interval", 8),
                ("batch", 8),
                ("rank", 8),
                ("layers", 4),
                ("seed", 42),
            ]:
                p.add_argument("--" + flag, type=int, default=default)
            p.add_argument("--lr", type=float, default=0.0004)


def run(a):
    if a.command == "compare":
        if a.html:
            from .dashboard import dashboard

            dashboard(Report.load(a.reference), Report.load(a.candidate), a.html)
        print(
            json.dumps(
                paired(Report.load(a.reference), Report.load(a.candidate)), indent=2
            )
        )
        return
    model = Model.from_pretrained(
        a.model,
        adapter=getattr(a, "adapter", None),
        memory_limit=a.memory_limit,
        max_length=a.max_length,
    )
    model.use_chat = not a.plain
    if a.command == "tune":
        info = Trainer(model).train(
            a.data,
            validation=a.validation,
            out=a.out,
            steps=a.steps,
            batch_size=a.batch,
            method=a.objective,
            protect=a.protect,
            max_harm=a.max_harm,
            interval=a.interval,
            rank=a.rank,
            layers=a.layers,
            seed=a.seed,
            learning_rate=a.lr,
            policy=Policy(a.method, a.k, 1),
        )
        print(json.dumps({k: v for k, v in info.items() if k != "training"}, indent=2))
        return
    if a.command == "calibrate":
        w = Workflow(model, protect=a.protect, max_harm=a.max_harm, budget=a.budget)
        print(json.dumps(w.calibrate(a.data), indent=2))
        print(
            json.dumps(
                w.check(a.check, out=a.out, all_policies=a.all)["effect"], indent=2
            )
        )
        return
    if a.memory:
        model.memory = Memory.load(a.memory)
    model.policy = Policy(a.method, a.k, a.views, a.rule)
    model.budget = a.views
    model.verification = a.views > 1
    if a.plan:
        plan = json.loads(Path(a.plan).read_text())
        if "state" in plan and plan["state"]["model"] != model.engine.kind:
            raise ValueError("Plan targets a different architecture")
        model.use_plan(plan)
    if a.command == "audit":
        r = model.analyze(a.data)
        r.save(a.out)
        r.show()
        return
    if a.choice:
        result = model.answer(
            a.question, a.choice, extract=a.extract, abstain=a.abstain
        )
    else:
        if a.extract:
            raise ValueError("Extraction requires choices")
        result = model.generate(
            a.question, max_tokens=a.max_tokens, return_details=True, abstain=a.abstain
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
