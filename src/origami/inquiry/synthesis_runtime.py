"""Inspectable, bounded frozen-model question answering for trusted short passages."""
from time import perf_counter
from .reader import Frozen, LIMIT, STEPS
from .synthesis import DIRECT, condition, direct, pair, represent, result, select


def validate(case):
    """Reject ambiguous or malformed inputs rather than silently dropping documents."""
    if not isinstance(case, dict):
        raise ValueError("Expected an object containing question and docs")
    docs = case.get("docs")
    if not isinstance(docs, list) or len(docs) != 10:
        raise ValueError("Supply ten titled documents")
    fields = [case.get("question")]
    for doc in docs:
        if not isinstance(doc, dict):
            raise ValueError("Document must contain title and sentences")
        sentences = doc.get("sentences")
        if not isinstance(sentences, list) or not sentences:
            raise ValueError("Expected at least one sentence per document")
        fields.extend([doc.get("title"), *sentences])
    if any(not isinstance(s, str) or not s.strip() or '<|' in s for s in fields):
        raise ValueError("Use nonempty text without model control markers")


class FrozenSynthesis:
    """Keep the checkpoint loaded across queries. No stored prompts or online fitting."""
    def __init__(self, model, tokenizer, walk, selection):
        self.reader = Frozen(model, tokenizer)
        self.walk = walk
        self.selection = selection

    def answer(self, case, method="ordinary"):
        if method not in ("direct", "ordinary", "residual"):
            raise ValueError("Choose direct, ordinary or residual")
        start = perf_counter()
        validate(case)
        key = pair(case, self.walk)
        representations = represent(case, key)
        setting = self.selection["options"][method]
        reader = self.reader
        t = reader.t
        prompts = [
            direct(t, case, key, name) if name in DIRECT
            else condition(t, case, key, representations, name)
            for name in setting["bank"]
        ]
        prepared = perf_counter()
        tokens, scores, _ = reader.generate(prompts)
        decoded = perf_counter()
        proposals = [dict(result(reader, y, p), method=k, pair=key)
                     for k, y, p in zip(setting["bank"], tokens, scores, strict=True)]
        chosen = select(case, proposals, setting["weights"])
        binding = None
        if method != "direct":
            binding = representations[method]
            source = case["docs"][binding["anchor"]]
            dest = case["docs"][binding["target"]]
            binding = dict(binding,
                           source_title=source["title"], target_title=dest["title"],
                           source_text=source["sentences"][binding["source_sentence"]],
                           target_text=dest["sentences"][binding["target_sentence"]])
        notes = []
        if binding and not binding["observed"]:
            notes.append("No shared mention found. Used a title as a fallback.")
        if not proposals[chosen]["finished"]:
            notes.append("Selected output reached the generation limit.")
        if "<think>" in proposals[chosen]["text"]:
            notes.append("The model returned a reasoning fragment.")
        if len(set(a["text"] for a in proposals)) > 1:
            notes.append("Candidates disagree. Check the sources.")
        done = perf_counter()
        return dict(answer=proposals[chosen]["text"], method=method, selected=chosen,
                    documents=key, binding=binding, candidates=proposals, warnings=notes,
                    positions=len(prompts)*(LIMIT+STEPS-1),
                    seconds=dict(prepare=prepared-start, model=decoded-prepared,
                                 decide=done-decoded, total=done-start))
