"""Single-turn, non-thinking local chat wrappers. No checkpoint-supplied code is run."""

import re
import numpy as np


def chat(kind, text):
    if "<|im_" in text or "<|startoftext|>" in text:
        raise ValueError("Reserved chat markers in input")
    prefix = "<|startoftext|>" if kind == "lfm3" else ""
    end = "<think></think>" if kind == "lfm3" else "<think>\n\n</think>\n"
    if kind=="qwen2":
        end=""
    return (
        prefix
        + "<|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n"
        + end
    )


class ChatScorer:
    """Same choice label readout as the plain path, with a short chat instruction."""

    def __init__(self, engine):
        self.engine = engine

    def scores(self, texts):
        return self.engine.scores(
            [
                chat(
                    self.engine.kind,
                    "Use the evidence and select the best answer. Give just the letter.\n"
                    + s.removesuffix("\nAnswer:"),
                )
                + "Answer:"
                for s in texts
            ]
        )


def extractive(trace, row):
    """Only use on extractive tasks. Require one distinct verbatim option in retrieved passages."""
    present = []
    for i, c in enumerate(row["choices"]):
        if any(
            re.search(
                r"(?<!\w)" + re.escape(c) + r"(?!\w)",
                row["documents"][j],
                re.IGNORECASE,
            )
            for j in trace["evidence"]
        ):
            present.append(i)
    return present[0] if len(present) == 1 else None
