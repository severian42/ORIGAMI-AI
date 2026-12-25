# Evolve 3.8 · Contextual Relational Synthesis

> Eric warned Owen. Did someone warn Eric? **No.**
>
> Owen warned Eric. Did someone warn Eric? **Yes.**

A word counter sees the same thing twice. A useful reader has to distinguish what changed **for this question**. This experimental API learns a small binary classifier over frozen model activations. It checks whether a new way of reading those activations helps on separate examples before using it. No gradient updates, generation edits or export. The classifier lives inside the Evolve session.

[Run the local demo](../examples/context38/README.md) · [Results and controls](CONTEXT38_RESULTS.md) · [Complete example](../examples/context38/local.py)

## Choose the information you actually have

| What arrives at prediction time | API | Cost per decision |
|---|---|---|
| One story and a question | `contextual_receiver` | One prompt, one binary answer |
| Two versions of a story and two questions with a known one-to-one assignment | `crossed_receiver` | Four prompts, one binary assignment |

If two people could both be right, both be wrong or have unknown status, use the first API. The second requires an external guarantee. ORIGAMI can check the layout and the teaching labels. It cannot verify that constraint on an unlabeled request.

```python
from origami.evolve import Evolve, EvolveConfig

# Use the four labeled lists described below. Each split gets different sources.
with Evolve(model_path, backend="mlx", max_weight_gb=8,
            config=EvolveConfig(tokens=6, candidates=0, depth=2, batch=24)) as engine:
    panels = dict(train=train, development=dev, verification=verify,
                  protected=protect, labels=[" no", " yes"])
    reader = engine.contextual_receiver(**panels)
    print(reader.accepted, reader.explain())
    result = reader.predict([dict(id="new-1", text="Owen warned Eric.\nDid someone warn Eric?")])
    print(result["rows"][0]["answer"], result["work"])
```

Use `backend="hf", device="cpu"` for the PyTorch version. The example sentence illustrates input shape. Wording outside the training distribution can fail. Provide two distinct single-token labels in negative, positive order. A tie returns `index=-1` and `answer=None`. A rejected proposal still answers using the previous score reader. `reader.report` contains the selected configuration, development scores, decision, measured work and numeric storage size. `reader.verify()` checks session state and local record integrity. A passing integrity check says nothing about predictive quality.

## Supply contrasts during fitting

```python
row = dict(
    id="incident-17-eric", group="incident-17", y=0,
    x=["Eric warned Owen.\nWas Eric warned?", "Owen warned Eric.\nWas Eric warned?"],
    alt=["Eric warned Owen.\nDid Eric receive a warning?",
         "Owen warned Eric.\nDid Eric receive a warning?"],
)
```

- `y` is the label index for the first ordering in each form. The other ordering must have the **opposite** answer. The application supplies this ground truth. Avoid ambiguous cases.
- Keep identical words, punctuation and model token counts within each pair. The token sequence must change. A different initial token can break token equality even when words match. Use a common prefix when needed. Put the identical question on the final line with a token-stable newline boundary.
- Use `x` and `alt` for teaching and development. Verification and protection need only `x`. Use unique IDs, group all questions about the same event together and keep groups and prompts disjoint across panels. Check semantic duplicates yourself.
- Use at least eight independent groups per panel. Maximum 192 teaching rows and 512 rows in each other panel or prediction call. A small set can leave insufficient evidence for promotion. Hold out a separate final evaluation.
- With `engine.crossed_receiver(**panels, exclusive=True)`, always supply two consecutive rows per group in the same story order with complementary questions and opposite labels. At prediction, omit `y` and `alt`. Pass both rows with `group`, distinct `id` and `x`. `out["assignments"][0]["diagonal"]` is 1 for yes on both diagonal entries, 0 for yes on the other diagonal and −1 for a tie. A margin is a score, never a calibrated probability.

## What the receiver measures

The model supplies label scores and contextual vectors. Compare the final token, whole prompt mean, question mean, last clause mentioning a question term, a linked clause sharing a further term, local minus global mean, and a concatenated view. Common terms are estimated from teaching prompts. Missing matches fall back to context pooling. A lexical lookup can explain much of the success on structured records.

The individual reader fits ordinary ridge or a paired loss. Arrange each teaching residual as two orders in each of two phrasings. In an orthonormal sum/difference basis the loss weights are 0.15 for the common offset, 1 for order, 2 for phrasing and 2 for their interaction. This penalizes changes across wording while keeping the supervised order contrast. Test a linear kernel and `k + 0.5 k²` on centered, normalized representations. The reader never subtracts a test partner.

The crossed reader can take the difference of differences on scores or directly on vectors. Let `sij` denote question i with story j.

```text
interaction = ((s00 - s01) - (s10 - s11)) / 4
```

Any additive question bias plus story bias cancels algebraically. Reversing either axis reverses the sign. On vectors, compare a normalized linear or odd cubic readout. A spurious interaction also survives. A genuine signal that depends on only one axis disappears. One-to-one matching is essential.

## Keep or reject

Select by development performance, favoring simpler fits on tied objectives. The fallback is the better development choice of raw and calibrated label margins for individual prompts, or the raw four-score interaction for assignments. Keep it if it already scores at least 90%, development fails to improve, verification gain falls below two percentage points, the one-sided grouped sign test fails at 0.05/8, or any protected correct answer is lost. Require at least one protected hit. Measure the protected answers in the same units the API serves. This guard covers only the supplied panel. Evaluate the returned policy on independent data before relying on it.
