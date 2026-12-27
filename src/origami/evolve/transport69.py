"""Write independently recovered symbols into a second, frozen receiver pass."""

from itertools import product
import numpy as np
from .ports69 import run

DEFAULT_CONTEXTS = ("Value: ", "Input: ", "Score: ", "ID: ", "Number: ", "Amount: ")


class RelationalTransport:
    """Reusable two-symbol transport attached to a live InvariantConsolidator."""

    def __init__(self, receiver, *, codes=("1", "3"), blank="0", sites=(1, 2), cap=0.5):
        receiver._open()
        if (
            not isinstance(sites, (list, tuple))
            or not 1 <= len(sites) <= 8
            or any(
                type(v) is not int or not 1 <= v < len(receiver._layer.m.layers)
                for v in sites
            )
            or tuple(sites) != tuple(sorted(set(sites)))
        ):
            raise ValueError("Choose 1..8 unique increasing internal sites")
        if type(cap) not in (float, int) or not 0.01 <= cap <= 0.5:
            raise ValueError("Use a per-site cap in [0.01, 0.5]")
        if not isinstance(codes, (tuple, list)) or len(codes) != 2:
            raise ValueError("Supply two codes in receiver label order")
        self._receiver = receiver
        self._sites = tuple(sites)
        self._cap = cap
        self._steps = None
        self._verified = set()
        self._tokens = []
        tok = self._tok
        special = set(getattr(tok, "all_special_ids", ()))
        if hasattr(tok, "native"):
            special.update(
                i for i, v in tok.native.get_added_tokens_decoder().items() if v.special
            )
        for v in (*codes, blank):
            if not isinstance(v, str) or not v.strip() or len(v) > 64:
                raise ValueError("Empty or invalid symbol")
            ids = tok.encode(v, add_special_tokens=False)
            if len(ids) != 1 or ids[0] in self._tokens or ids[0] in special:
                raise ValueError("Use three distinct single tokens")
            self._tokens.append(ids[0])

    @property
    def _tok(self):
        self._receiver._open()
        return self._receiver._layer.n.tok

    def _encode(self, s):
        if not isinstance(s, str) or len(s) > 2048:
            raise ValueError("Template too large")
        return list(self._tok.encode(s, add_special_tokens=False))

    def fit(self, contexts=DEFAULT_CONTEXTS):
        """Match isolated code activations. No arithmetic or downstream targets."""
        if not isinstance(contexts, (tuple, list)) or not 2 <= len(contexts) <= 8:
            raise ValueError("Need 2..8 short contexts")
        rows = []
        slots = []
        labels = []
        seen = set()
        tail = self._encode(".")
        if len(tail) != 1:
            raise ValueError("Need a single punctuation token")
        for prompt in contexts:
            ids = self._encode(prompt)
            if not ids or len(ids) > 64 or tuple(ids) in seen:
                raise ValueError("Empty, long or duplicate context")
            seen.add(tuple(ids))
            for i in (0, 1):
                for token in (self._tokens[i], self._tokens[2]):
                    rows.append(ids + [token] + tail)
                    slots.append([len(ids)])
                labels.append(i)
        steps, info, _ = run(
            self._receiver._layer, rows, slots, labels, self._sites, self._cap
        )
        self._verified.clear()
        self._steps = steps
        return dict(
            sites=self._sites,
            cap=self._cap,
            parameters=sum(v.size for v in steps.values()),
            **info,
        )

    def _read(self, requests, mode="internal"):
        if self._steps is None:
            raise RuntimeError("Call fit first")
        if mode not in ("internal", "blank", "text", "reverse"):
            raise ValueError("Unknown route")
        if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= 32:
            raise ValueError("Supply 1..32 (template, labels) rows")
        slots = []
        choices = []
        rows = []
        receiver = self._receiver
        for template, labels in requests:
            if (
                not isinstance(template, str)
                or len(template) > 2048
                or not isinstance(labels, (tuple, list))
                or not 1 <= len(labels) <= 4
                or template.count("{}") != len(labels)
                or (slots and len(labels) != len(slots[0]))
            ):
                raise ValueError("Use 1..4 {} slots, same arity throughout")
            row = []
            index = []
            values = []
            chunks = template.split("{}")
            for part, symbol in zip(chunks, labels):
                if not isinstance(symbol, str) or symbol not in receiver.labels:
                    raise ValueError("Unknown source symbol")
                k = receiver.labels.index(symbol)
                row.extend(self._encode(part))
                index.append(len(row))
                row.append(self._tokens[k if mode == "text" else 2])
                values.append(1 - k if mode == "reverse" else k)
            row.extend(self._encode(chunks[-1]))
            if (
                len(row) > min(receiver._layer.n.cfg.max_length, 256)
                or index[-1] == len(row) - 1
            ):
                raise ValueError("Need a suffix and at most 256 tokens")
            slots.append(index)
            choices.append(values)
            rows.append(row)
        sites = self._sites if mode in ("internal", "reverse") else ()
        _, info, h = run(
            receiver._layer, rows, slots, choices, sites, self._cap, self._steps
        )
        return dict(answers=[self._tok.decode([v]) for v in info["ids"]], **info), h

    def read(self, requests, *, mode="internal"):
        """Trace native next-token decisions from externally supplied symbols."""
        return self._read(requests, mode)[0]

    def check(self, template, *, verify, mode="internal"):
        """Exercise all source tuples with a trusted predicate. Store no answer key."""
        if (
            not callable(verify)
            or not isinstance(template, str)
            or not 1 <= template.count("{}") <= 4
        ):
            raise ValueError("Supply a template and an independent predicate")
        if mode not in ("internal", "text"):
            raise ValueError("Only certify live routes")
        self._verified.discard((template, mode))
        rows = [
            (template, p)
            for p in product(self._receiver.labels, repeat=template.count("{}"))
        ]
        # Mirror the one-row serving layout, including accumulation precision.
        results = [self.read([row], mode=mode) for row in rows]
        held = [
            verify(p, trace["answers"][0]) is True
            for (_, p), trace in zip(rows, results)
        ]
        if all(held):
            if len(self._verified) >= 64:
                raise ValueError("Template budget exhausted")
            self._verified.add((template, mode))
        return dict(
            passed=all(held), correct=sum(held), total=len(rows), traces=results
        )

    def select(self, templates, *, verify, mode="internal"):
        """Try equivalent renderings in order. No templates or results enter the learner."""
        if (
            not isinstance(templates, (tuple, list))
            or not 1 <= len(templates) <= 4
            or any(
                not isinstance(t, str) or len(t) > 2048 or not 1 <= t.count("{}") <= 4
                for t in templates
            )
            or len({t.count("{}") for t in templates}) != 1
            or len(set(templates)) != len(templates)
        ):
            raise ValueError("Supply 1..4 distinct templates with the same arity")
        attempts = []
        for template in templates:
            trial = self.check(template, verify=verify, mode=mode)
            attempts.append(
                dict(template=template, correct=trial["correct"], total=trial["total"])
            )
            if trial["passed"]:
                return dict(action=mode, template=template, attempts=attempts)
        return dict(action="abstain", template=None, attempts=attempts)

    def compose(
        self,
        template,
        sources,
        *,
        min_margin=0.0,
        version=None,
        mode="internal",
        require_check=False,
    ):
        """Recover symbols from independent requests. Abstain on missing evidence."""
        r = self._receiver
        if type(min_margin) not in (int, float) or not 0 <= min_margin < float("inf"):
            raise ValueError("Use a finite nonnegative confidence threshold")
        if (
            not isinstance(sources, (tuple, list))
            or not 1 <= len(sources) <= 4
            or not isinstance(template, str)
            or template.count("{}") != len(sources)
        ):
            raise ValueError("Supply one request per {} slot")
        if (
            mode not in ("internal", "text", "blank", "reverse")
            or type(require_check) is not bool
        ):
            raise ValueError("Invalid route or check option")
        r._open()
        if self._steps is None:
            raise RuntimeError("Call fit first")
        if require_check and (template, mode) not in self._verified:
            return dict(action="abstain", reason="unchecked template", answer=None)
        if not np.any(r._weights(version)):
            return dict(action="abstain", reason="no learned receiver", answer=None)
        trace = r.predict(sources, version=version, trace=True)
        if any(abs(v) <= min_margin for v in trace["margins"]):
            return dict(
                action="abstain", reason="uncertain source", answer=None, source=trace
            )
        result = self.read([(template, trace["answers"])], mode=mode)
        return dict(
            action=mode, answer=result["answers"][0], source=trace, receiver=result
        )
