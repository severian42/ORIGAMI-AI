"""Budgeted routing. A route can abstain but cannot retry outside the caller's budget."""

from time import perf_counter
from .data import request
from ..limits import TokenBudgetExceeded

EXTENDED = ("context", "adaptive", "consensus")


class Routing:
    def _route(self, r, route, at, history):
        a = self.session
        cfg = a.settings
        if route != "auto":
            return route
        if a._plan:
            if cfg.require_evidence or (cfg.verification and r["choices"]):
                raise ValueError(
                    "Calibrated policies cannot override verification or evidence requirements. Choose a compatible explicit route."
                )
            if (
                at is not None
                or history
                or (not r["documents"] and a.snapshot and cfg.relational_memory)
            ):
                raise ValueError(
                    "Choose context explicitly for memory outside a calibrated policy"
                )
            return route
        docs = r["documents"]
        opts = r["choices"]
        memory = not docs and (cfg.relational_memory or at is not None or history)
        if cfg.require_evidence and not (docs or memory):
            return "context"
        if opts and cfg.verification:
            return "consensus" if docs or memory else "verify"
        if (
            not docs
            and opts
            and r["skill"] in a._skills
            and at is None
            and not history
            and not cfg.require_evidence
        ):
            return "compiler"
        if memory and (
            a.snapshot or history or at is not None or not opts or cfg.require_evidence
        ):
            return "context"
        if not docs and opts and a._skills:
            return (
                "compiler"
                if r["skill"] in a._skills
                else ("direct" if a.model_id else "abstain")
            )
        if (
            cfg.adaptive_inference
            and docs
            and len(opts) == 2
            and not cfg.require_evidence
        ):
            from ..binding.core import literal

            if all(any(literal(c).search(d) for d in docs) for c in opts):
                return "adaptive"
        if cfg.require_evidence or cfg.context_management or cfg.cache_bytes:
            return "context"
        return route

    def default_calls(self, r):
        return {"adaptive": 4, "consensus": 2}.get(
            self._route(r, "auto", None, False), 1
        )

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
        history=False,
    ):
        from .inference import check_budget, ROUTES

        start = perf_counter()
        a = self.session
        if route not in (*ROUTES, *EXTENDED):
            raise ValueError("Unknown route")
        check_budget(0, token_budget, max_tokens)
        if type(explain) is not bool or type(history) is not bool:
            raise TypeError("explain and history must be boolean")
        r = request(prompt, choices, documents, skill)
        with a._lock:
            method = self._route(r, route, at, history)
            cap = {"adaptive": 4, "consensus": 2}.get(method, 1)
            calls = cap if max_calls is None else max_calls
            if type(calls) is not int or not 0 <= calls <= cap:
                raise ValueError(f"max_calls must be in [0,{cap}] for this route")
            if a.settings.require_evidence and method not in ("context", "consensus"):
                raise ValueError("Evidence requirements need context or consensus")
            if (
                a.settings.verification
                and choices
                and method not in ("verify", "consensus")
            ):
                raise ValueError("Verification requires verify or consensus")
            if method not in ("context", "consensus") and (at is not None or history):
                raise ValueError("Use the context route for history or snapshots")
            if method not in EXTENDED:
                z = self._classic(
                    prompt,
                    choices,
                    documents=documents,
                    skill=skill,
                    route=method,
                    max_calls=calls,
                    token_budget=token_budget,
                    max_tokens=max_tokens,
                    explain=explain,
                )
                z["requested"] = route
                z["seconds"] = perf_counter() - start
                return z

            base = dict(
                requested=route,
                policy=method,
                answer=None,
                route="abstain",
                calls=0,
                prompt_tokens=0,
                generated_tokens=0,
                evidence=[],
            )

            def stop(status):
                return dict(base, status=status, seconds=perf_counter() - start)

            if method == "consensus" and not choices:
                raise ValueError("Consensus requires answer choices")
            if method == "adaptive" and (len(choices) != 2 or not documents):
                raise ValueError("Adaptive needs two choices and explicit documents")
            if calls < (1 if method == "context" else 2):
                return stop("call_budget")
            if method != "adaptive":
                timeline = a._timeline(documents, at, history)
                if a.settings.require_evidence and not timeline.view(
                    at, history=history
                ):
                    return stop("insufficient_evidence")
            if not a.model_id:
                return stop("no_model")
            if method == "adaptive":
                return self._adaptive(r, base, calls, token_budget, explain, start)
            engine = a._context(timeline)
            cfg = a.settings

            def run(c, budget):
                return engine.ask(
                    prompt,
                    c,
                    mode=cfg.mode,
                    max_tokens=max_tokens,
                    at=at,
                    history=history,
                    token_budget=budget,
                    require_evidence=cfg.require_evidence,
                    explain=explain,
                )

            limit = token_budget
            if method == "consensus" and limit is not None:
                limit = limit // 2
                if not limit:
                    return stop("token_budget")
            try:
                left = run(choices, limit)
            except TokenBudgetExceeded:
                return stop("token_budget")
            base.update(
                calls=left["calls"],
                evidence=left["sources"],
                prompt_tokens=left["prompt_tokens"] if left["calls"] else 0,
                generated_tokens=left.get("generated", 0),
                flags=left["flags"],
                source_scope="request" if documents else "session",
                reused=left.get("reused", 0),
                cache_bytes=left.get("cache_bytes", 0),
            )
            if explain:
                base["diagnostics"] = left
            if not left["answer"]:
                return stop(left["status"])
            if method == "consensus":
                try:
                    right = run(list(reversed(choices)), limit)
                except TokenBudgetExceeded:
                    return stop("token_budget")
                base["calls"] += right["calls"]
                if right["calls"]:
                    base["prompt_tokens"] += right["prompt_tokens"]
                base["reused"] += right.get("reused", 0)
                base["cache_bytes"] = right.get("cache_bytes", base["cache_bytes"])
                if explain:
                    base["verification"] = right
                if (
                    right.get("spans") != left.get("spans")
                    or right["sources"] != left["sources"]
                    or right["answer"] != left["answer"]
                ):
                    return stop("reader_disagrees")
            return dict(
                base,
                route=method,
                status="ok",
                answer=left["answer"],
                seconds=perf_counter() - start,
            )

    def _adaptive(self, r, base, calls, token_budget, explain, start):
        from ..adaptive.engine import inputs, plan, profile, observe, decide, finish

        a = self.session
        if a._adapter:
            raise ValueError("Adaptive reads require frozen weights")
        e = a._model().engine
        cfg = profile({"smollm3": "smol", "lfm3": "lfm"}[e.kind], a.settings.policy)
        x = inputs(dict(r, question=r["prompt"]))
        try:
            pl = plan(e, x, cfg["front"], e.max_length)
        except TokenBudgetExceeded:
            return dict(base, status="token_budget", seconds=perf_counter() - start)
        costs = [sum(len(tokens) for tokens, sign in arm) for arm in pl["arms"]]
        if token_budget is not None and costs[0] > token_budget:
            return dict(base, status="token_budget", seconds=perf_counter() - start)
        first, bill = observe(e, [pl], [0])
        trace, actions = decide([x], [pl], first, cfg, 1, False)
        requested = act = actions[0]
        if calls < 4 or (
            token_budget is not None and costs[0] + costs[act] > token_budget
        ):
            act = 0
        extra = None
        if act:
            other, tail = observe(e, [pl], [act])
            extra = other[0]
            for k in ("tokens", "padded", "batches"):
                bill[k] += tail[k]
        result = finish(x, act, first[0], extra, trace[0], pl, explain)
        if explain:
            base["diagnostics"] = result
        return dict(
            base,
            answer=result["answer"],
            action=result["action"],
            route="adaptive",
            status="ok",
            budget_limited=requested != act,
            calls=result["views"],
            batches=bill["batches"],
            prompt_tokens=bill["tokens"],
            padded=bill["padded"],
            evidence=list(range(len(r["documents"]))),
            source_scope="request",
            controller=a.settings.policy,
            seconds=perf_counter() - start,
        )
