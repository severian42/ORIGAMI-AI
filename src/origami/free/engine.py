"""Lazy local controller. No compiler profiles or fitted routing tables."""
from ..limits import TokenBudgetExceeded

import threading
from time import perf_counter
import numpy as np
from .context import Timeline, Planner
from .cache import PrefixBank, execute
from .readout import batch, corrections


class InferenceEngine:
    """One private timeline and optional frozen MLX reader per session."""

    def __init__(
        self,
        model=None,
        *,
        memory=None,
        context=2048,
        k=6,
        cache_bytes=0,
        memory_limit="24GB"
    ):
        if type(context) != int or not 64 <= context <= 131072:
            raise ValueError("Invalid context")
        if type(cache_bytes) != int or cache_bytes < 0:
            raise ValueError("Invalid cache limit")
        if type(k) != int or not 1 <= k <= 128:
            raise ValueError("Invalid span count")
        if memory is not None and not isinstance(memory, Timeline):
            raise TypeError("Expected Timeline")
        self.memory = memory if memory is not None else Timeline()
        self._id = model
        self._context = context
        self._k = k
        self._cap = cache_bytes
        self._limit = memory_limit
        self._reader = None
        self._bank = None
        self._lock = threading.RLock()

    def remember(self, text, **fields):
        with self._lock:
            return self.memory.add(text, **fields)

    def _load(self):
        if not self._id:
            raise ValueError("Select smol or lfm for native generation, or use plan()")
        if self._reader is None:
            from ..integrated.runtime import MLX

            self._reader = MLX(
                self._id, memory_limit=self._limit, max_length=self._context
            )
            self._bank = PrefixBank(self._reader, self._cap)
        return self._reader

    def plan(
        self,
        question,
        choices=(),
        *,
        mode="auto",
        at=None,
        history=False,
        budget=None,
        k=None,
        encode=None
    ):
        with self._lock:
            kind = None
            if self._id:
                reader = self._load()
                encode = reader.encode
                kind = reader.kind
            return Planner(self.memory).plan(
                question,
                choices,
                mode=mode,
                at=at,
                history=history,
                budget=self._context if budget is None else budget,
                k=self._k if k is None else k,
                encode=encode,
                kind=kind,
            )

    def ask(
        self,
        question,
        choices=(),
        *,
        mode="auto",
        max_tokens=64,
        token_budget=None,
        feedback=False,
        cache=None,
        history=False,
        at=None,
        k=None,
        explain=False,
        require_evidence=False
    ):
        start = perf_counter()
        if type(max_tokens) != int or max_tokens < 1:
            raise ValueError("Positive output allowance required")
        if token_budget is not None and (type(token_budget) != int or token_budget < 1):
            raise ValueError("Invalid token budget")
        if feedback and not choices:
            raise ValueError("Depth feedback supports choices only")
        policy = (
            cache
            if cache is not None
            else ("prefix" if self._cap and not feedback else "off")
        )
        if feedback and policy != "off":
            raise ValueError("Use either feedback or cache")
        if policy == "prefix" and not self._cap:
            raise ValueError("Set cache_bytes before enabling reuse")
        limit = min(self._context, token_budget or self._context) - (
            0 if choices else max_tokens
        )
        if limit <= 0:
            raise TokenBudgetExceeded("No room for prompt")
        with self._lock:
            e = self._load()
            p = self.plan(
                question, choices, mode=mode, k=k, history=history, at=at, budget=limit
            )
            out = dict(
                mode=mode,
                sources=p["sources"],
                flags=p["flags"],
                spans=p["spans"],
                prompt_tokens=p["tokens"],
                cache=policy,
            )
            if explain:
                out["plan"] = p
            if require_evidence and (
                not p["sources"]
                or "no_lexical_anchor" in p["flags"]
                or "partial_path" in p["flags"]
            ):
                return dict(
                    out,
                    answer=None,
                    status="insufficient_evidence",
                    calls=0,
                    seconds=perf_counter() - start,
                )
            if feedback:
                z, a, duration = batch(e, [e.encode(p["prompt"])], feedback=True)
                c = corrections(a[0, : len(choices)], z[0, : len(choices)])
                result = dict(
                    scores=c["feedback"],
                    reader_seconds=duration,
                    prefill=p["tokens"],
                    generated=0,
                    reused=0,
                    cache_bytes=self._bank.bytes,
                )
                out["feedback"] = c
            else:
                result = execute(
                    self._bank, p["prompt"], question, len(choices), max_tokens, policy
                )
            prediction = (
                choices[int(np.argmax(result["scores"]))]
                if choices
                else result.pop("text") or None
            )
            out.update(result)
            if not explain:
                out.pop("scores", None)
            return dict(
                out,
                status="ok" if prediction else "empty_generation",
                answer=prediction,
                calls=1,
                seconds=perf_counter() - start,
            )

    def chat(self, question, **options):
        """Append a turn only after a successful answer. Assistant messages remain attributed."""
        if options.get("at") is not None:
            raise ValueError("Use ask() for a historical snapshot")
        with self._lock:
            r = self.ask(question, **options)
            if r["answer"]:
                from ..studio.data import string

                string(r["answer"], "answer")
                self.memory.add(question, role="user")
                self.memory.add(r["answer"], role="assistant")
            return r

    def clear_cache(self):
        with self._lock:
            if self._bank:
                self._bank.clear()

    def close(self):
        with self._lock:
            self.clear_cache()
            self._reader = None
            self._bank = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
