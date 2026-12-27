# Evolve 6.5 · Semantic Relational Equivalence

**Did the same thing happen, did the people trade roles, or did the action change?** This local Python preview learns that distinction on a frozen decoder. It produces evidence to review before a policy or memory update. No base parameters, adapters or Evolve jobs are changed.

| Reference | Statement | Desired judgment |
| --- | --- | --- |
| Mia sent a letter to Theo. | Theo received a letter from Mia. | same |
| Mia sent a letter to Theo. | Mia received a letter from Theo. | reversed |
| Mia sent a letter to Theo. | Mia wrote a letter about Theo. | other |

These are illustrative judgments about the directed event. Define what details matter in your application. Sending and receiving can differ for a lost letter. Avoid symmetric events, cases where both directions can hold, numeric precision checks and actions with more than two participants unless you have independently verified those uses.

[Measured results](EVOLVE65_RESULTS.md) · [Run the tutorial and comparison](../examples/semantics65/README.md)

## Build a reader

From a checkout install `python -m pip install '.[apple]'` or `python -m pip install '.[hf]'`. Run the [demo](../examples/semantics65/demo.py) to exercise the lifecycle. Use a fresh independent audit before deploying any reader.

~~~python
from origami import RelationCase, SemanticEquivalence

def panel(rows):
    return [
        (RelationCase(row["reference"], row["statement"],
                      row["name1"], row["name2"]), row["judgment"])
        for row in rows
    ]

with SemanticEquivalence(model_path, backend="mlx") as reader:
    reader.fit(panel(teaching_rows), calibrate=panel(calibration_rows))
    print(reader.report)
    result = reader.compare(
        "Mia sent a letter to Theo.",
        "Theo received a letter from Mia.",
        first="Mia", second="Theo", trace=True, min_margin=0.2,
    )
    print(result["label"], result["scope"], result["direction"])
    print(result["interaction"])
    reader.save("private-reader.json")
~~~

Use `backend="hf", device="cpu"` for CPU PyTorch. The caller supplies a reference, statement and two identity strings. The order of those two names is arbitrary. Neither name is designated the agent or recipient. Both names must occur exactly once in each sentence. Matching is case sensitive and checks word boundaries. Use standalone participant names separated by spaces in the reference. Coreference, entity extraction and identity resolution stay with the caller.

Fit takes 3–256 externally labeled examples per split with all three judgments in each. Calibration selects among readouts and thresholds. It is training data. Include close false friends and vary who appears first, the voice and the predicate. Reserve a third panel of entirely separate expressions and report performance on both assignments. The implementation rejects repeated normalized two-name permutations across teaching and calibration. Only the caller can ensure that source documents, underlying events and families remain independent.

`predict(cases, trace=True)` accepts up to 256 cases at a time. Each prompt is limited to 256 tokens including the scaffold. Each input field is limited to 1,024 characters. Requires a dense local Evolve decoder with a bias-free head and four distinct standalone tokens after a space. By default these are Alice, Bob, Yes and No. Use the `anchors` and `answers` constructor options for compatible tokenizers. Avoid those name placeholders elsewhere in the text. The default weight limit is 4 GB.

## Four readings of the same claim

The engine binds the two people to neutral placeholders. It reads the statement followed by a restatement of the reference and a yes/no question. For each input it repeats the computation using four assignments.

| Index | Reference names | Statement names | Sign |
| --- | --- | --- | ---: |
| 0 | original | original | +1 |
| 1 | original | exchanged | −1 |
| 2 | exchanged | original | −1 |
| 3 | exchanged | exchanged | +1 |

It reads four final-layer vectors per view, immediately before both reference names, at the end of the question and at the end of the preceding context. Three signed logit differences measure the two expected names versus the alternative and the yes/no answer. The trace includes the four rows of three scores. No answer text is generated.

For a measurement h the average and joint interaction are

~~~text
average      = (h00 + h01 + h10 + h11) / 4
interaction  = (h00 − h01 − h10 + h11) / 4
~~~

Any additive effect of one assignment alone cancels from the interaction by direct subtraction. Exchanging one pair of names negates the interaction. Exchanging both leaves it unchanged. This identity says nothing about whether the measurement contains the correct semantics. The measured direction can be confidently wrong.

For two examples let K be the four-by-four matrix of view similarities. Average similarity uses the sum of all entries divided by 16. Signed similarity uses sᵀKs / 16 with s = (1, −1, −1, 1). We normalize self-products with a floor. The reader combines contextual, task-response and lexical kernels and chooses ridge regression settings using balanced calibration recall. The signed projection is closely related to ordinary symmetry augmentation. The study includes that control.

- **Scope** measures support for the same underlying relationship in either direction. Negative favors `other`.
- **Direction** measures whether the assignment agrees, conditional on the scope. A positive score favors `same`. A negative score favors `reversed`.
- **Margin** is absolute scope for an unrelated call and the smaller absolute score for a related call. Scores at or below `min_margin` return `review`. The default is zero. These scores are not probabilities. No threshold certifies correctness.
- **Interaction** reports three raw four-view contrasts. The final judgment also uses learned kernels over hidden states and surface features. Do not interpret one contrast as the entire decision.

The default isolated inference batch contains exactly the four views of a case. `predict(..., isolated=False)` packs up to 16 prompts as in the primary experiment. Padding can affect low-precision hidden states. Isolated inference reduces dependence on the other cases in the batch. Fit always uses packed batches.

## When the values are already extracted

~~~python
with SemanticEquivalence(model_path, backend="mlx") as reader:
    result = reader.align_values(
        ("indoor", "outdoor"), ("outside", "inside"), trace=True
    )
    print(result["label"], result["similarities"])
~~~

This narrower option requires no fitting. Supply two ordered pairs known to describe the same binary attribute, with a one-to-one correspondence. It reads four input embeddings, averages tokens within a value and normalizes each resulting vector. It uses the cosine between the two directed differences. Positive favors the supplied order. Negative favors reversing it. An exact tie, degenerate contrast or insufficient margin returns `review`. Each value is limited to 32 known tokens. This method cannot decide whether two unrelated attributes belong together or extract the values from prose.

The numerator expands to the score of the straight pairing minus the score of the crossed pairing. It therefore chooses exactly the same assignment as maximizing total cosine similarity, apart from ties and roundoff. This simple calculation makes the two-value problem easier to audit.

## Updating and replay

A successful `fit` activates the new supervised reader and keeps one previous reader in memory. `rollback()` restores that previous reader or clears an initial fit. Failed fits leave the last successful reader active. Use `restore(path)` with the same model, backend, name anchors and answer tokens to refit the saved examples. Private logs contain raw text and labels, use exclusive creation and have a checksum for accidental corruption. Only restore trusted files. There is no independent truth verifier, automatic deployment, modification of the base model or automatic change to the [6.4 boundary engine](EVOLVE64.md).
