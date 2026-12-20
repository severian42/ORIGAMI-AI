"""Composition root. Sessions own their receiver and load it only when needed."""

import threading
from pathlib import Path
from copy import deepcopy
from ..compiler import Compiler
from ..integrated import Model
from ..integrated.runtime import byte_limit, digest
from .assessment import calibrate, category, evaluate
from .inference import Inference, RETRIEVAL, ROUTES
from .training import Train
from .storage import verified, staging, seal
from .data import hash_json


from .product import Product


class Origami(Product):
    def __init__(
        self,
        model=None,
        *,
        profile=None,
        k=2,
        memory_limit="24GB",
        max_length=2048,
        settings=None
    ):
        if model is not None and (
            not isinstance(model, (str, Path)) or not str(model).strip()
        ):
            raise ValueError("Use a local model name or directory")
        if type(k) != int or not 1 <= k <= 128:
            raise ValueError("k must be in [1,128]")
        if type(max_length) != int or not 32 <= max_length <= 131072:
            raise ValueError("Invalid context length")
        byte_limit(memory_limit)
        self._model_id = None if model is None else str(model)
        self._options = dict(memory_limit=memory_limit, max_length=max_length)
        self._k = k
        self._compiler = (
            deepcopy(profile)
            if isinstance(profile, Compiler)
            else Compiler.load(profile)
        )
        self._adapter = None
        self._manifest = None
        self._base = None
        self._receiver = None
        self._history = []
        self._plan = {}
        self._report = {}
        self._retrieval = "direct"
        self._lock = threading.RLock()
        self.train = Train(self)
        self.inference = Inference(self)
        self._init_product(settings)

    @property
    def model_id(self):
        return self._model_id

    @property
    def k(self):
        return self._k

    @property
    def compiler(self):
        return self._compiler

    @property
    def report(self):
        return deepcopy(self._report)

    @property
    def plan(self):
        return deepcopy(self._plan)

    def _model(self):
        if not self.model_id:
            raise ValueError("No model configured")
        if self._receiver is None:
            model = Model.from_pretrained(self.model_id, **self._options)
            if self._base and model.engine.fingerprint != self._base:
                raise ValueError("Model differs from the recorded checkpoint")
            if self._adapter:
                verified(self._adapter.parent, self._manifest)
                model.load_adapter(self._adapter)
            model.use_chat = True
            self._receiver = model
        return self._receiver

    def close(self):
        with self._lock:
            self.clear_cache()
            self._receiver = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _identity(self):
        c = self.compiler
        return hash_json([c.weights.tolist(), sorted(c.known), c.threshold, c.article])

    def _derive(self, *, history, report, profile=None, plan=None):
        other = type(self)(
            self.model_id, profile=profile or self.compiler, k=self.k, **self._options
        )
        other._settings = self.settings
        other._skills = self._skills
        other._base = self._base or (
            self._receiver.engine.fingerprint if self._receiver else None
        )
        other._adapter = self._adapter
        other._manifest = self._manifest
        other._retrieval = self._retrieval
        other._history = history
        other._report = deepcopy(report)
        other._plan = deepcopy(plan or {})
        if plan:
            other._binding = other._identity()
        return other

    def _policy(self, r):
        if self._plan:
            if self._binding != self._identity():
                raise ValueError("Profile changed after calibration")
            return self._plan.get(category(r), dict(route="abstain"))
        if not self.model_id:
            return dict(
                route="compiler" if r["choices"] and not r["documents"] else "abstain"
            )
        return dict(route=self._retrieval if r["documents"] else "direct")

    def ask(
        self,
        prompt,
        choices=(),
        *,
        documents=(),
        skill="default",
        route="auto",
        max_calls=None,
        token_budget=None,
        max_tokens=64,
        explain=False,
        at=None,
        history=False
    ):
        """Answer a choice or generate text. Always inspect status before using an answer."""
        return self.inference.ask(
            prompt,
            choices,
            documents=documents,
            skill=skill,
            route=route,
            max_calls=max_calls,
            token_budget=token_budget,
            max_tokens=max_tokens,
            explain=explain,
            at=at,
            history=history,
        )

    def evaluate(self, *args, **kw):
        with self._lock:
            return evaluate(self, *args, **kw)

    def calibrate(self, *args, **kw):
        with self._lock:
            return calibrate(self, *args, **kw)

    def _config(self, include_memory=False):
        if self._plan and self._binding != self._identity():
            raise ValueError("Profile changed after calibration")
        return dict(
            model=self.model_id,
            k=self.k,
            **self._options,
            history=self._history,
            plan=self._plan,
            report=self._report,
            retrieval=self._retrieval,
            base=self._base
            or (self._receiver.engine.fingerprint if self._receiver else None),
            has_adapter=bool(self._adapter),
            product=self._product_config(include_memory)
        )

    def save(self, out, *, include_memory=False):
        with self._lock, staging(out) as root:
            if self._adapter:
                verified(self._adapter.parent, self._manifest)
            seal(root, self.compiler, self._config(include_memory), self._adapter)
        return Path(out).expanduser()

    @classmethod
    def load(cls, path, **options):
        if (
            isinstance(path, str)
            and path.casefold()
            in (
                "smol",
                "smollm3-3b",
                "huggingfacetb/smollm3-3b",
                "lfm",
                "lfm3",
                "lfm3-1.7b-mlx-8bit",
                "liquidai/lfm3-1.7b-mlx-8bit",
            )
            and not (Path(path) / "manifest.json").exists()
        ):
            return cls.from_pretrained(path, **options)
        if options:
            raise ValueError(
                "Bundles restore their saved settings. Use from_pretrained for a model path."
            )
        root, x = verified(path)
        app = cls(
            x["model"],
            profile=root / "profile.json",
            k=x["k"],
            memory_limit=x["memory_limit"],
            max_length=x["max_length"],
        )
        if x["retrieval"] not in ("direct", *RETRIEVAL):
            raise ValueError("Unknown retrieval setting")
        for v in x["plan"].values():
            if (
                not isinstance(v, dict)
                or v.get("route") not in ROUTES
                or v["route"] == "auto"
            ):
                raise ValueError("Invalid route in bundle")
            if v.get("tokens") is not None and (
                type(v["tokens"]) != int or v["tokens"] <= 0
            ):
                raise ValueError("Invalid token limit")
        app._plan = x["plan"]
        app._history = x["history"]
        app._report = x["report"]
        app._retrieval = x["retrieval"]
        app._base = x["base"]
        app._adapter = root / "adapter" if x["has_adapter"] else None
        app._manifest = digest(root / "manifest.json")
        app._binding = app._identity()
        if "product" in x:
            app._restore_product(x["product"])
        return app

    def compare(self, reference, data, **options):
        from .assessment import compare

        return compare(self, reference, data, **options)

    def describe(self):
        return dict(
            model=self.model_id,
            settings=self._product_config()["settings"],
            skills=list(self._skills),
            notes=self.snapshot,
            cache_bytes=self._bank.bytes if self._bank else 0,
            loaded=self._receiver is not None,
            adapter=bool(self._adapter),
            checkpoint=self._base,
            profile=deepcopy(self.compiler.meta),
            profile_hash=self._identity(),
            routes=self.plan,
            retrieval=self._retrieval,
            report=self.report,
        )
