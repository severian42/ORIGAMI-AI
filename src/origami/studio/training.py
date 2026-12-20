"""Train candidate profiles and adapters without changing the active receiver."""

from ..compiler.graph import graph
from time import perf_counter
from ..compiler import Compiler
from ..compiler.adapt import adapt
from ..integrated import Trainer, Policy
from .data import read, separate, groups, aligned, materialize
from .inference import RETRIEVAL
from .storage import staging, seal


class Train:
    def __init__(self, app):
        self._app = app

    def __call__(self, data, *, strategy="ce", preserve_capabilities=(), **options):
        """Train a candidate without deploying it. Preserve specified validation skills."""
        if strategy not in ("ce", "hard", "relational", "adaptive"):
            raise ValueError("Choose ce, hard, relational or adaptive")
        if not isinstance(preserve_capabilities, (list, tuple)):
            raise TypeError("Name protected validation skills in a list")
        if strategy == "adaptive":
            data = materialize(data)
            rows = read(data)
            strategy = (
                "relational"
                if all(r["choices"] for r in rows)
                and any(len(g) > 1 for g in groups(rows))
                else "hard"
            )
            options["adaptive_training"] = True
        return self.lora(
            data, method=strategy, protect=preserve_capabilities, **options
        )

    def compiler(self, data, *, update=False, contrast=0.0, **settings):
        start = perf_counter()
        rows = read(data)
        aligned(rows)
        history = separate(rows, self._app._history)
        if any(r["documents"] or not r["choices"] for r in rows):
            raise ValueError("Use named stories with choices")

        def item(r):
            return dict(
                text=r["prompt"],
                choices=r["choices"],
                answer=r["answer"],
                group=r["group"],
            )

        blocks = groups(rows)
        if any(len(b) > 48 for b in blocks):
            raise ValueError("Limit compiler groups to 48 examples")
        # A gold choice must be reachable in temporal order. Otherwise log-loss
        # clips it to a constant and the example cannot teach the compiler.
        for r in rows:
            g = graph(r["prompt"], r["choices"])
            reachable = {g["query"]}
            for _, edges in reversed(g["segments"]):
                reachable |= {v for u, v, _ in edges if u in reachable}
            if g["m"] + r["answer"] not in reachable:
                raise ValueError(f"Unreachable labeled choice in row {r['id']}")
        if update:
            if any(len(b) != 2 for b in blocks):
                raise ValueError("Adaptation requires exactly two examples per group")
            if len(rows) > 96:
                raise ValueError("Adapt up to 48 pairs at once")
            candidate = adapt(
                self._app.compiler,
                [[item(r) for r in b] for b in blocks],
                contrast=contrast,
                **settings,
            )
        else:
            candidate = Compiler.fit(
                [item(r) for r in rows], contrast=contrast, **settings
            )
            candidate.article = self._app.compiler.article
        return self._app._derive(
            profile=candidate,
            history=history,
            report=dict(
                operation="adapt" if update else "fit",
                contrast=contrast,
                examples=len(rows),
                groups=len(blocks),
                settings=settings,
                seconds=perf_counter() - start,
            ),
        )

    def lora(
        self,
        data,
        *,
        validation,
        out,
        method="ce",
        retrieval="direct",
        protect=(),
        **options,
    ):
        app = self._app
        if app._adapter:
            raise ValueError("Start a new LoRA fit from the frozen base")
        if not app.model_id:
            raise ValueError("Select a local model first")
        if retrieval not in ("direct", *RETRIEVAL):
            raise ValueError("Invalid training retrieval policy")
        if method not in ("ce", "hard", "relational"):
            raise ValueError("Choose ce, hard or relational")
        allowed = {
            "steps",
            "batch_size",
            "rank",
            "layers",
            "seed",
            "learning_rate",
            "weight",
            "max_harm",
            "interval",
            "adaptive_training",
        }
        if set(options) - allowed:
            raise ValueError(
                "Unexpected training options: " + str(sorted(set(options) - allowed))
            )
        if not isinstance(protect, (list, tuple)):
            raise TypeError("Pass protected skills as a list")
        start = perf_counter()
        train, valid = read(data), read(validation)
        history = separate(valid, separate(train, app._history))
        if set(protect) - {r["skill"] for r in valid}:
            raise ValueError("Missing protected skills in validation")
        if method == "relational":
            aligned(train)
            if any(not r["choices"] for r in train) or not any(
                len(b) > 1 for b in groups(train)
            ):
                raise ValueError("Use aligned choice groups for relational training")
        if len({bool(r["choices"]) for r in train + valid}) != 1:
            raise ValueError("Separate choice and text training")
        if retrieval != "direct" and any(not r["documents"] for r in train + valid):
            raise ValueError("Provide documents on every row for retrieval training")
        policy = Policy(
            "full" if retrieval == "direct" else retrieval, app.k, 1, "native"
        )
        with staging(out) as root, app._lock:
            app.clear_cache()
            model = app._model()
            e = model.engine
            if e.adapter is not None:
                raise ValueError("An adapter is already attached")
            try:
                stats = Trainer(model).train(
                    train,
                    validation=valid,
                    out=root / "adapter",
                    method=method,
                    protect=tuple(protect),
                    policy=policy,
                    **options,
                )
                step = stats["selected_step"]
                report = dict(
                    operation="lora",
                    method=method,
                    step=step,
                    selected="adapter" if step else "base",
                    steps=stats["steps"],
                    protected=list(protect),
                    retrieval=retrieval,
                    training_positions=sum(v["padded"] for v in stats["training"]),
                    validation_positions=stats["validation_positions"],
                    trainable=stats["trainable"],
                    monitor=stats["monitor"],
                    settings=stats["config"],
                    learning_rate=stats["learning_rate"],
                    seconds=perf_counter() - start,
                )
                # Zero-step selection really uses the frozen path. Do not deploy a zero LoRA.
                adapter = root / "adapter"
                if not step:
                    adapter.rename(root.parent / "unselected")
                    adapter = None
                child = app._derive(history=history, report=report)
                child.enable(
                    adaptive_inference=False,
                    cache_bytes=0,
                    relational_memory=False,
                    context_management=False,
                    require_evidence=False,
                    verification=False,
                )
                child._base = e.fingerprint
                child._adapter = adapter
                child._retrieval = retrieval
                seal(root, child.compiler, child._config(), adapter)
            finally:
                e.detach()
        return type(app).load(out)
