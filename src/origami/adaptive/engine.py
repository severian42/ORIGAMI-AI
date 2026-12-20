"""Budgeted cascades. Model observations for unselected actions are never required."""
from ..limits import TokenBudgetExceeded

from time import perf_counter
import numpy as np
from ..binding.core import link, views, literal
from ..free.readout import batch
from ..studio.data import request
from .policy import ACTIONS, forecast, allocate, margin
from .weights import PROFILES


def profile(name, policy):
    if name not in PROFILES:
        raise ValueError("Supported readers are smol and lfm")
    if policy == "heuristic":
        return dict(kind="orig", front=PROFILES[name]["orig"]["front"])
    if policy not in PROFILES[name]:
        raise ValueError("Unknown policy")
    return PROFILES[name][policy]


def inputs(row):
    v = request(row["question"], row["choices"], row["documents"])
    if len(v["choices"]) != 2:
        raise ValueError("Exactly two choices required")
    return dict(question=v["prompt"], documents=v["documents"], choices=v["choices"])


def plan(e, row, front, limit):
    # Encode alternatives for budgeting and charge this cost even if we stop.
    q, d, c = row["question"], row["documents"], row["choices"]
    a = link(q, d, c)
    use_entity = front == "entity" and a is not None
    factual, _, _ = views(e.kind, q, d, c, "pointer" if use_entity else "vote")
    exchange, _, mode = views(e.kind, q, d, c, "bridge" if use_entity else "exchange")
    can_edit = mode in ("bridge", "exchange")
    first = [factual[0], factual[3]]
    investigate = [factual[1], factual[2]]
    intervene = exchange[2:] if can_edit else investigate
    prompts = [first, investigate, intervene]
    arms = [[(e.encode(text), s) for text, s in x] for x in prompts]
    width = max(len(tokens) for arm in arms for tokens, _ in arm)
    if width > limit or width > 2048:
        raise TokenBudgetExceeded("Both candidates and all facts must fit every view")
    return dict(
        arms=arms,
        width=width,
        anchor=a,
        can_edit=can_edit,
        edit=mode if can_edit else None,
        entity=use_entity,
    )


def observe(e, plans, actions, width=None):
    if len(plans) != len(actions) or not plans:
        raise ValueError("Unmatched model requests")
    queries = [p["arms"][a] for p, a in zip(plans, actions)]
    packed = [seq for q in queries for seq, _ in q]
    w = width or max(map(len, packed))
    step = min(len(packed), 4096 // w)
    if not step:
        raise ValueError("Prompt too large")
    z = []
    sec = 0
    for i in range(0, len(packed), step):
        arr, _, t = batch(e, packed[i : i + step], w)
        z.append(arr[:, :2])
        sec += t
    arr = np.vstack(z).reshape(len(plans), 2, 2)
    rows = []
    for q, raw in zip(queries, arr):
        rows.append(
            dict(
                logits=raw.tolist(),
                aligned=[float(x[0] - x[1]) * sign for x, (_, sign) in zip(raw, q)],
                lengths=[len(x) for x, s in q],
            )
        )
    return rows, dict(
        reader=sec,
        width=w,
        padded=w * len(packed),
        batches=len(z),
        tokens=sum(map(len, packed)),
    )


def decide(rows, plans, first, config, slots, force):
    # No tail observation can enter this function.
    forecasts = []
    for row, p, x in zip(rows, plans, first):
        t = forecast(row, x["aligned"], p["anchor"], config)
        if not p["can_edit"]:
            if "order" in config:
                t["priority"][0] = max(t["priority"])
            t["priority"][1] = -3.0
        forecasts.append(t)
    return forecasts, allocate(forecasts, slots, force)


def finish(row, action, first, extra, forecast, plan, explain):
    if (action == 0) != (extra is None):
        raise ValueError("Unexpected follow-up")
    score = margin(first["aligned"], None if extra is None else extra["aligned"])
    index = int(score < 0)
    out = dict(
        answer=row["choices"][index],
        index=index,
        action=ACTIONS[action],
        margin=score,
        views=2 if action == 0 else 4,
        edit=plan["edit"] if action == 2 else None,
        entity=plan["entity"],
        tie=score == 0,
        tokens=sum(first["lengths"]) + (sum(extra["lengths"]) if extra else 0),
    )
    if explain:
        out.update(
            forecast=forecast, first=first, followup=extra, anchors=plan["anchor"]
        )
    return out


class AdaptiveInference:
    """Explicit binary inference. The reader remains frozen. Policies are local."""

    def __init__(self, model, *, policy="orig", context=384, memory_limit="24GB"):
        self.config = profile(model, policy)
        if type(context) != int or not 64 <= context <= 2048:
            raise ValueError("Use a context from 64 to 2048")
        self.model = model
        self.policy = policy
        self.context = context
        self.memory_limit = memory_limit
        self._reader = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._reader = None

    def solve_many(self, requests, *, max_followups=None, explain=False):
        start = perf_counter()
        if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= 64:
            raise ValueError("Provide 1–64 requests")
        rows = [inputs(r) for r in requests]
        cap = (len(rows) + 1) // 2 if max_followups is None else max_followups
        if type(cap) != int or not 0 <= cap <= len(rows):
            raise ValueError("Invalid follow-up budget")
        if self._reader is None:
            from ..integrated.runtime import MLX

            self._reader = MLX(
                self.model, memory_limit=self.memory_limit, max_length=self.context
            )
        e = self._reader
        if e.adapter is not None:
            raise ValueError("Requires a frozen model")
        plans = [plan(e, r, self.config["front"], self.context) for r in rows]
        first, s = observe(e, plans, [0] * len(rows))
        before = perf_counter()
        forecasts, actions = decide(rows, plans, first, self.config, cap, False)
        gate = perf_counter() - before
        chosen = [j for j, a in enumerate(actions) if a]
        more = {}
        if chosen:
            extra, t = observe(
                e, [plans[j] for j in chosen], [actions[j] for j in chosen]
            )
            more = dict(zip(chosen, extra))
            for k in ("reader", "padded", "batches", "tokens"):
                s[k] += t[k]
        results = [
            finish(
                r, actions[j], first[j], more.get(j), forecasts[j], plans[j], explain
            )
            for j, r in enumerate(rows)
        ]
        return dict(
            results=results,
            policy=self.policy,
            views=2 * (len(rows) + len(chosen)),
            followups=len(chosen),
            tokens=s["tokens"],
            padded=s["padded"],
            batches=s["batches"],
            reader_seconds=s["reader"],
            gate_seconds=gate,
            seconds=perf_counter() - start,
        )

    def solve(
        self, question, documents, choices, *, allow_followup=True, explain=False
    ):
        if type(allow_followup) != bool:
            raise ValueError("Expected a boolean")
        report = self.solve_many(
            [dict(question=question, documents=documents, choices=choices)],
            max_followups=int(allow_followup),
            explain=explain,
        )
        return dict(
            **report["results"][0],
            seconds=report["seconds"],
            batches=report["batches"],
            policy=self.policy
        )
