"""The v1 session surface. A single reader, optional private history, explicit budgets."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from copy import deepcopy
from .data import request, read, string, materialize
from ..integrated.runtime import byte_limit


@dataclass(frozen=True)
class Settings:
    """Optional operations. A read is a prompt sequence, not a generated token."""

    context_management: bool = False
    relational_memory: bool = False
    verification: bool = False
    adaptive_inference: bool = False
    policy: str = "basic"
    mode: str = "auto"
    cache_bytes: int = 0
    require_evidence: bool = False

    def __post_init__(self):
        for name in (
            "context_management",
            "relational_memory",
            "verification",
            "adaptive_inference",
            "require_evidence",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} expects a boolean")
        if self.mode not in (
            "auto",
            "expand",
            "bm25",
            "graph",
            "full",
            "joint",
            "coverage",
            "tail",
            "relational",
        ):
            raise ValueError("Unknown context mode")
        if self.policy not in ("orig", "basic", "heuristic", "confidence"):
            raise ValueError("Unknown adaptive policy")
        if type(self.cache_bytes) is not int or self.cache_bytes < 0:
            raise ValueError("Use a nonnegative integer cache size")


class Product:
    def _init_product(self, settings):
        from ..free.context import Timeline

        self._bank = None
        self._notes = Timeline()
        self._skills = ()
        self._settings = Settings()
        if settings is not None:
            if not isinstance(settings, Settings):
                raise TypeError("Use Settings or enable()")
            self.enable(**asdict(settings))

    @classmethod
    def from_pretrained(cls, model, **options):
        """Lazy local checkpoints. Never download weights."""
        return cls(model, **options)

    @property
    def settings(self):
        return self._settings

    def enable(self, **features):
        """Apply one validated settings change atomically and evict stale prefixes."""
        with self._lock:
            updated = replace(self.settings, **features)
            if self._options["max_length"] < 64 and (
                updated.context_management
                or updated.relational_memory
                or updated.cache_bytes
                or updated.verification
                or updated.require_evidence
            ):
                raise ValueError("These features need a context of at least 64 tokens")
            if updated.cache_bytes > byte_limit(self._options["memory_limit"]):
                raise ValueError("Cache exceeds memory limit")
            if updated.cache_bytes and self._adapter:
                raise ValueError("Prefix reuse requires frozen weights")
            if updated.adaptive_inference and self._adapter:
                raise ValueError("Adaptive measurements require a frozen model")
            if updated != self.settings:
                self.clear_cache()
                self._settings = updated
        return self

    def clear_cache(self):
        with self._lock:
            if self._bank is not None:
                self._bank.clear()
            self._bank = None

    @property
    def snapshot(self):
        with self._lock:
            return len(self._notes)

    def remember(self, text, **fields):
        with self._lock:
            if self._options["max_length"] < 64:
                raise ValueError("Memory needs a context of at least 64 tokens")
            index = self._notes.add(text, **fields)
            if not self.settings.relational_memory:
                self.enable(relational_memory=True)
            return index

    def forget(self):
        from ..free.context import Timeline

        with self._lock:
            self.clear_cache()
            self._notes = Timeline()

    def _timeline(self, documents, at=None, history=False):
        from ..free.context import Timeline

        if type(history) is not bool:
            raise TypeError("history must be boolean")
        if documents:
            if at is not None or history:
                raise ValueError("Snapshots refer to session memory only")
            return Timeline(documents)
        if self.settings.relational_memory:
            return self._notes
        if at is not None or history:
            raise ValueError("Enable relational_memory for snapshots")
        return Timeline()

    def _context(self, timeline, *, portable=False):
        from ..free.engine import InferenceEngine
        from ..free.cache import PrefixBank

        opts = self._options
        engine = InferenceEngine(
            None if portable else self.model_id,
            memory=timeline,
            k=self.k,
            context=opts["max_length"],
            cache_bytes=self.settings.cache_bytes,
            memory_limit=opts["memory_limit"],
        )
        if self.model_id and not portable:
            e = self._model().engine
            if self._bank is None or self._bank.engine is not e:
                self._bank = PrefixBank(e, self.settings.cache_bytes)
            engine._reader = e
            engine._bank = self._bank
        return engine

    def preview(
        self,
        prompt,
        choices=(),
        *,
        documents=(),
        at=None,
        history=False,
        portable=True,
        budget=None,
    ):
        """Inspect context without decoding. Portable plans count UTF-8 bytes."""
        with self._lock:
            r = request(prompt, choices, documents)
            tl = self._timeline(r["documents"], at, history)
            return self._context(tl, portable=portable).plan(
                prompt,
                choices,
                mode=self.settings.mode,
                at=at,
                history=history,
                budget=budget,
            )

    def generate(self, prompt, **kwargs):
        """Use the same policy and structured outcome as ask, without choice scoring."""
        return self.ask(prompt, (), **kwargs)

    def chat(self, prompt, **kwargs):
        """Append only completed turns. Keep one session per private conversation."""
        if (
            kwargs.get("at") is not None
            or kwargs.get("history")
            or kwargs.get("documents")
            or kwargs.get("route", "auto") not in ("auto", "context")
        ):
            raise ValueError(
                "Use ask for explicit evidence, routes or historical queries"
            )
        with self._lock:
            if self._plan:
                raise ValueError("Use an uncalibrated session for chat")
            self.enable(relational_memory=True)
            out = self.generate(prompt, **kwargs)
            if out["status"] == "ok":
                string(out["answer"], "answer")
                self._notes.add(prompt, role="user")
                self._notes.add(out["answer"], role="assistant")
            return out

    def compile(self, data, *, update=False, **options):
        """Learn a portable CPU capability, preserving the caller's model and state."""
        with self._lock:
            data = materialize(data)
            rows = read(data)
            source = type(self)(profile=self.compiler)
            source._history = list(self._history)
            cap = source.train.compiler(data, update=update, **options)
            cap._skills = tuple(sorted({r["skill"] for r in rows}))
            return cap

    def attach(self, capability):
        """Install a CPU capability for its named story skills. Clear stale calibration."""
        if isinstance(capability, (str, Path)):
            capability = type(self).load(capability)
        if (
            not isinstance(capability, type(self))
            or capability.model_id
            or capability._adapter
            or not capability._skills
        ):
            raise ValueError("Attach the CPU capability returned by compile()")
        with capability._lock:
            profile = deepcopy(capability.compiler)
            skills = capability._skills
            marks = list(capability._history)
        with self._lock:
            self._compiler = profile
            self._skills = skills
            self._history = sorted(set(self._history).union(marks))
            self._plan = {}
            self._report = dict(
                operation="attach", skills=list(skills), profile=self._identity()
            )
        return self

    def batch(self, requests, *, max_reads, max_tokens_total=None):
        """Ordered independent requests. No hidden retries or automatic chat writes."""
        if (
            type(max_reads) is not int
            or max_reads < 0
            or (
                max_tokens_total is not None
                and (type(max_tokens_total) is not int or max_tokens_total < 1)
            )
        ):
            raise ValueError("Invalid batch budget")
        if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= 1024:
            raise ValueError("Supply 1–1024 requests")
        rows = []
        for r in requests:
            if not isinstance(r, dict):
                raise TypeError("Use request dictionaries")
            rows.append(request(**r))
        with self._lock:
            out = []
            reads = tokens = 0
            for row in rows:
                remaining = (
                    None if max_tokens_total is None else max_tokens_total - tokens
                )
                if remaining == 0:
                    remaining = None
                    cap = 0
                else:
                    cap = min(self.inference.default_calls(row), max_reads - reads)
                response = self.ask(**row, max_calls=cap, token_budget=remaining)
                reads += response["calls"]
                tokens += response["prompt_tokens"] + response["generated_tokens"]
                out.append(response)
            return dict(
                results=out,
                calls=reads,
                tokens=tokens,
                answered=sum(x["answer"] is not None for x in out),
            )

    def _product_config(self, include_memory=False):
        if type(include_memory) is not bool:
            raise TypeError("include_memory must be boolean")
        return dict(
            settings=asdict(self.settings),
            skills=list(self._skills),
            notes=[asdict(n) for n in self._notes] if include_memory else [],
        )

    def _restore_product(self, obj):
        if (
            not isinstance(obj, dict)
            or set(obj) != {"settings", "skills", "notes"}
            or not all(isinstance(obj[k], list) for k in ("skills", "notes"))
            or not isinstance(obj["settings"], dict)
        ):
            raise ValueError("Invalid session settings")
        self.enable(**obj["settings"])
        self._skills = tuple(string(v, "skill") for v in obj["skills"])
        for row in obj["notes"]:
            self._notes.add(**row)

    def promote(
        self,
        reference,
        data,
        *,
        out,
        protect=(),
        min_coverage=1.0,
        max_errors=0,
        **limits,
    ):
        """Validate an independent set before writing a deployable bundle. No in-place promotion."""
        from .data import separate, hash_json

        if not isinstance(reference, type(self)) or reference is self:
            raise ValueError("Use a separate reference session")
        if (
            type(min_coverage) not in (int, float)
            or not 0 <= min_coverage <= 1
            or type(max_errors) is not int
            or max_errors < 0
        ):
            raise ValueError("Invalid deployment limits")
        dest = Path(out).expanduser()
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        data = materialize(data)
        rows = read(data)
        # Acquire locks in a stable order even when two callers compare opposite directions.
        left, right = sorted((self, reference), key=id)
        with left._lock, right._lock:
            if self.snapshot or reference.snapshot:
                raise ValueError(
                    "Use clean sessions with explicit test evidence for promotion"
                )
            comparison = self.compare(reference, data, protect=protect, **limits)
            c = comparison["candidate"]
            reasons = []
            if c["answered"] == 0 or c["answered"] / c["rows"] < min_coverage:
                reasons.append("coverage")
            if c["errors"] > max_errors:
                reasons.append("errors")
            if comparison["lost"]:
                reasons.append("lost_correct")
            if comparison["new_errors"]:
                reasons.append("new_errors")
            if comparison["protected_damage"]:
                reasons.append("protected_damage")
            if not reasons:
                child = self._derive(
                    history=separate(rows, self._history),
                    plan=self.plan,
                    report=dict(
                        operation="promotion",
                        previous=self.report,
                        checks=hash_json(rows),
                        metrics=c,
                        protected=list(protect),
                        max_errors=max_errors,
                        min_coverage=min_coverage,
                        limits=limits,
                    ),
                )
                child.save(dest)
            return dict(
                accepted=not reasons,
                reasons=reasons,
                saved=str(dest) if not reasons else None,
                comparison=comparison,
            )
