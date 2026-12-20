"""One route per request. No automatic network calls or silent unsupported guesses."""

from time import perf_counter
import numpy as np
from .data import request, string
from ..compiler.core import lookup, choice_prompt, article_prompt
from ..integrated.data import render
from ..integrated.chat import chat
from ..integrated.memory import Memory

RETRIEVAL = ("bm25", "expand", "graph", "relational")
ROUTES = (
    "auto",
    "direct",
    "compiler",
    "lookup",
    "verify",
    "hybrid",
    "abstain",
    *RETRIEVAL,
)


def check_budget(calls, tokens, limit):
    if type(calls) != int or calls not in (0, 1):
        raise ValueError("max_calls must be 0 or 1")
    if tokens is not None and (type(tokens) != int or tokens < 1):
        raise ValueError("Invalid token budget")
    if type(limit) != int or not 1 <= limit <= 2048:
        raise ValueError("Invalid maximum generation length")


def present(r, method, k, kind):
    docs = Memory(r["documents"]).retrieve(
        r["prompt"], k, "full" if method == "direct" else method
    )
    text = render(r, docs)
    if r["choices"]:
        text = (
            chat(
                kind,
                "Use the evidence and select the best answer. Give just the letter.\n"
                + text.removesuffix("\nAnswer:"),
            )
            + "Answer:"
        )
    else:
        text = chat(kind, text)
    return text, [d["id"] for d in docs]


from .routing import Routing


class Inference(Routing):
    def __init__(self, session):
        self.session = session

    def _classic(
        self,
        prompt,
        choices=(),
        *,
        documents=(),
        skill="default",
        route="auto",
        max_calls=1,
        token_budget=None,
        max_tokens=64,
        explain=False
    ):
        t = perf_counter()
        check_budget(max_calls, token_budget, max_tokens)
        r = request(prompt, choices, documents, skill)
        if route not in ROUTES:
            raise ValueError("Unknown route")
        app = self.session
        original = route
        if route == "auto":
            selected = app._policy(r)
            route = selected["route"]
            if selected.get("tokens") is not None:
                token_budget = min(
                    selected["tokens"], token_budget or selected["tokens"]
                )
        info = dict(
            requested=original,
            policy=route,
            route="abstain",
            answer=None,
            status="abstain",
            evidence=[],
            calls=0,
            prompt_tokens=0,
            generated_tokens=0,
        )

        def result(reason, answer=None, via="abstain"):
            return dict(
                info,
                status=reason,
                answer=answer,
                route=via,
                seconds=perf_counter() - t,
            )

        if route == "abstain":
            return result("policy_abstained")
        comp = None
        if route in ("compiler", "lookup", "verify", "hybrid"):
            if r["documents"] or not r["choices"]:
                raise ValueError(
                    "Compiler routes need choices and a self-contained story"
                )
            comp = app.compiler.compile(prompt, r["choices"])
            info.update(compiler_status=comp["status"], mass=comp["mass"])
            if explain:
                info["diagnostics"] = comp
            if comp["status"] == "ready":
                if route in ("compiler", "hybrid"):
                    return result("ok", comp["candidate"], "compiler")
            elif route == "hybrid":
                route = "direct"
            else:
                return result(comp["status"])
        if route in RETRIEVAL and not r["documents"]:
            raise ValueError("Retrieval requires documents")
        if not max_calls:
            return result("call_budget")
        if app.model_id is None:
            return result("no_model")
        with app._lock:
            e = app._model().engine
            if route in ("lookup", "verify"):
                text = choice_prompt(e.kind, lookup(comp, r["choices"]), r["choices"])
            else:
                text, info["evidence"] = present(r, route, app.k, e.kind)
            n = len(e.encode(text))
            info["required_tokens"] = n + (0 if r["choices"] else max_tokens)
            if info["required_tokens"] > min(
                e.max_length, token_budget or e.max_length
            ):
                return result("token_budget")
            info.update(calls=1, prompt_tokens=n)
            if r["choices"]:
                logits, _, _ = e.scores([text])
                logits = logits[0, : len(choices)]
                if not np.isfinite(logits).all():
                    raise FloatingPointError("Invalid choice scores")
                answer = choices[int(np.argmax(logits))]
                if explain:
                    info["logits"] = logits.tolist()
                if route == "verify" and answer != comp["candidate"]:
                    return result("reader_disagrees")
            else:
                generated = e.complete(text, max_tokens)
                info["generated_tokens"] = generated["generated"]
                answer = generated["text"].strip()
                if not answer:
                    return result("empty_generation")
            return result("ok", answer, route)

    def ask_articles(
        self, question, docs, *, max_calls=1, token_budget=None, max_tokens=12
    ):
        start = perf_counter()
        check_budget(max_calls, token_budget, max_tokens)
        string(question, "question")
        selected = self.session.compiler.select(question, docs)
        for d in docs:
            string(d["title"], "title")
            for s in d["sentences"]:
                string(s, "sentence")
        out = dict(
            answer=None,
            evidence=[selected["index"]],
            title=selected["title"],
            calls=0,
            route="abstain",
            prompt_tokens=0,
            generated_tokens=0,
        )

        def finish(status):
            return dict(out, status=status, seconds=perf_counter() - start)

        if not max_calls:
            return finish("call_budget")
        if self.session.model_id is None:
            return finish("no_model")
        with self.session._lock:
            e = self.session._model().engine
            text = article_prompt(e, question, docs[selected["index"]])
            n = len(e.encode(text))
            if n + max_tokens > min(token_budget or e.max_length, e.max_length):
                return finish("token_budget")
            r = e.complete(text, max_tokens)
            out.update(
                answer=r["text"].strip() or None,
                calls=1,
                prompt_tokens=n,
                generated_tokens=r["generated"],
            )
            if not out["answer"]:
                return finish("empty_generation")
            out["route"] = "articles"
            return finish("ok")
