"""Optional inference workflows. No model, data, or tuning is loaded on import."""

from time import perf_counter
import numpy as np
from .semantic import (
    PairSelector,
    pair_bank,
    texts,
    demonstration_bank,
    exemplars,
    combine,
)
from .integrated.chat import chat
from .inquiry.reader import pack


class SemanticWorkflow:
    """A caller owns the encoder, the optional frozen model, and all calibration rows."""

    def __init__(self, encoder, model=None):
        self.encoder = encoder
        self.model = model
        self.ranker = None

    def fit_pairs(self, train, development, *, relational=True):
        """Each row has question, docs and support (a pair of zero-based IDs)."""
        train = list(train)
        development = list(development)
        if not train or not development:
            raise ValueError("Need separate fitting and calibration cases")
        if {r["question"].strip().casefold() for r in train} & {
            r["question"].strip().casefold() for r in development
        }:
            raise ValueError("Duplicate question across fit and calibration")

        def bank(rows):
            # Each case has exactly ten candidate passages. Encode in groups to reduce setup.
            out = []
            for i in range(0, len(rows), 32):
                block = rows[i : i + 32]
                if any(len(r["docs"]) != 10 for r in block):
                    raise ValueError("Need ten documents per case")
                x = self.encoder([t for r in block for t in texts(r)]).reshape(
                    len(block), 11, -1
                )
                out.extend(pair_bank(r, v) for r, v in zip(block, x))
            return out

        self.ranker = PairSelector(relational).fit(
            bank(train),
            [r["support"] for r in train],
            bank(development),
            [r["support"] for r in development],
        )
        return self

    def _engine(self):
        if self.model is None:
            raise ValueError("Pass a local origami.Model for this readout")
        return self.model.engine

    def documents(
        self, question, docs, *, choices=None, retrieve_only=False, max_tokens=12
    ):
        """Rank before looking at options. Use short-answer or restricted choice readout."""
        t = perf_counter()
        if self.ranker is None:
            raise ValueError("Fit the pair ranker first")
        row = dict(question=question, docs=docs)
        if len(docs) != 10:
            raise ValueError("Expected ten candidates")
        ids = self.ranker.retrieve(row, self.encoder)
        result = dict(
            evidence=ids,
            ranker=self.ranker.chosen,
            retrieval_seconds=perf_counter() - t,
        )
        if retrieve_only:
            return result
        e = self._engine()
        if choices is None:
            evidence = "\n".join(e.tok.decode(v) for v, _ in pack(e.tok, row, ids))
            p = chat(
                e.kind,
                "Give only the shortest correct name or phrase, or yes or no. No explanation.\n"
                + evidence
                + "\nQuestion: "
                + question,
            )
            completion = e.complete(p, max_tokens)
            result.update(answer=completion["text"], work=completion)
        else:
            block = "\n".join(texts(row)[i + 1] for i in ids)
            scores, work = self._read(
                "Answer the science question.", block, question, choices
            )
            result.update(
                answer=choices[int(scores.argmax())], logits=scores.tolist(), work=work
            )
        result["seconds"] = perf_counter() - t
        return result

    def _read(self, instruction, block, query, choices):
        if not 2 <= len(choices) <= 8 or len(set(choices)) != len(choices):
            raise ValueError("Supply 2–8 distinct choices")
        e = self._engine()
        options = "\n".join(chr(65 + i) + ". " + c for i, c in enumerate(choices))
        prompt = (
            chat(
                e.kind,
                instruction
                + " Give just the letter.\n"
                + block
                + "\nQuery: "
                + query
                + "\n"
                + options,
            )
            + "Answer:"
        )
        z, _, work = e.scores([prompt])
        return z[0, : len(choices)], work

    def route(
        self,
        query,
        examples,
        choices,
        *,
        method="ridge",
        weight=1.0,
        instruction="Route the request to the desk matching the examples. Desk codes are local to this request."
    ):
        """Examples are (text, label index). Weight one skips the LLM."""
        t = perf_counter()
        if len(choices) < 2 or len(set(choices)) != len(choices):
            raise ValueError("Supply distinct choices")
        if not 0 <= weight <= 1:
            raise ValueError("Weight must be in [0,1]")
        examples = list(examples)
        if not examples:
            raise ValueError("Need labeled examples")
        values, labels = zip(*examples)
        r = dict(question=query, examples=values, labels=labels, choices=choices)
        bank = demonstration_bank(r, self.encoder(texts(r)))
        if method not in bank:
            raise ValueError("Unknown demonstration selector")
        ids = exemplars(r, bank, method)
        scores = bank[method][0]
        result = dict(
            evidence=ids,
            method=method,
            retrieval_seconds=perf_counter() - t,
            example_scores=scores.tolist(),
            reader_weight=1 - weight,
        )
        if weight < 1:
            block = "\n".join(
                "Example: " + values[i] + "\nLabel: " + choices[labels[i]] for i in ids
            )
            logits, work = self._read(instruction, block, query, choices)
            scores = combine(logits, scores, weight)
            result.update(logits=logits.tolist(), work=work)
        result.update(answer=choices[int(scores.argmax())], seconds=perf_counter() - t)
        return result
