# Relational Signal Preservation

A support ticket says “I was billed twice.” The correct queue is Billing. If you swap the order of *Billing* and *Delivery*, does your model change its answer from **A** to **B**? A model can understand what the ticket means and still prefer the token A enough to fail the second question.

Evolve 2.4 can penalize that preference during adapter training. Each customer still gets one model response. No extra generation or vote is required. Leave `interference=0.0` for the existing behavior. This is an experimental training option for verified binary tasks.

## Try it locally

From a checkout with the [model dependencies](START.md) installed, point the example at an existing local checkpoint. Pick one command and a fresh output folder. The tiny review fixture illustrates the workflow. It cannot establish effectiveness on your task.

```sh
python examples/v22/guided.py --family smol --backend hf --model "$SMOL_DIR" \
  --baseline uncertainty --counterfactual 0.4 --interference 0.4 --out trial-hf
python examples/v22/guided.py --family lfm --backend mlx --model "$LFM_OMNI_DIR" \
  --baseline uncertainty --counterfactual 0.4 --interference 0.4 --out trial-mlx
```

The selection policy chooses reviews for verification. The weights control how Evolve learns from the resulting labels. This example also checks a reworded test panel when interference is on. A rejected run still gives you a report. Use `--plan relational --preview` in place of `--baseline uncertainty --out ...` for a read-only [correction forecast](PREDICTIVE_LEARNING.md).

## Use your own data

Start with the [Python training workflow](DEVELOPER_GUIDE.md#train-from-python). Replace the corresponding settings in your configuration and supply **many** verified pairs like this one.

```python
from origami import EvolveConfig

config = EvolveConfig(
    candidates=0, rehearsal="paired", batch=8,
    counterfactual=0.4, interference=0.4,
)
example = [
    dict(pair="t1", prompt="Billed twice. A Billing / B Delivery. Letter?", answer="A"),
    dict(pair="t1", prompt="Billed twice. A Delivery / B Billing. Letter?", answer="B"),
]
```

- Keep the underlying fact fixed and reverse the answer key. Use the model's chat template. Each answer must round-trip through the tokenizer as one distinct token. Token checks cannot prove the two prompts actually mean the same thing. Verify both answers independently.
- Use supervised pairs, optionally with a [decision guide](DECISION_GUIDE.md), an even batch of at least four and `paired` or `adaptive` rehearsal. Keep teaching, validation and test cases separate by source identity. Supply paired target panels. Protect unrelated skills with the usual anchors.
- Both weights accept 0–2. Set either to zero to isolate the other. For a compatible JSON lesson use `origami evolve run --lesson lesson.json --model "$MODEL" --rehearsal paired --counterfactual 0.4 --interference 0.4 --check`. Keep `candidates` at zero in the file. Check the lesson before committing to a run.
- Use `preflight(..., transfer=panels)` and `audit(..., transfer=panels)` with the same held-out formats. Each panel maps a name to verified rows. Always evaluate free generation too. The transfer guard checks pairwise first-token margins. It cannot tell whether the model emits a third token, continues past the answer or stops correctly.

## What changes in the optimizer?

Let `a` and `b` be the **gold minus foil** logit margins in the two orders, measured at the answer boundary. Define signal `s = (a+b)/2` and signed offset `d = (a-b)/2`. Then `min(a,b) = s − |d|` exactly. If the margins are 6 and −2, the signal is +2 but the offset has magnitude 4. One decision fails. With margins 2 and 2, the signal is unchanged and both succeed.

Evolve adds the mean of the following terms to its supervised and preservation losses.

```text
counterfactual × softplus(1 − s)  +  interference × log(cosh(d))
```

The first term lifts both margins equally in margin space. The second has slope `tanh(d)` in the offset direction. Its equal and opposite margin gradients favor the weaker answer. The implementation uses `logaddexp(d,−d) − log(2)` for stability. The network shares parameters, so these local derivatives do not guarantee that a step improves both margins. Order effects can also reflect genuine asymmetry in the prompts. Avoid applying this objective to arbitrary text pairs.

Read `report["rounds"][i]["training"]["preservation"]` for the batch-averaged `signal`, `offset` (absolute), `weaker` and unweighted `regularizer` on the actual training draws. These are training diagnostics. They do not determine acceptance.

## Why did the model miss a correct answer?

For every supplied transfer panel, open `report["transfer"][name]["readout"]`. These counts come from the same forward passes as the margin check. The diagnostic adds an argmax over the vocabulary and leaves the acceptance rules unchanged.

| Field | Meaning |
| --- | --- |
| `before` and `after` → `both` | Cases where both first tokens are exactly right across the full vocabulary |
| `outside` | Individual prompts where the first token was neither allowed answer |
| `missed` | Cases that won both head-to-head comparisons but failed exact first-token output |
| `gained` and `lost` | Cases that changed full-vocabulary status between the two runs |

For instance, `[B` can be a single token. The model may prefer `B` over `A` and still begin with `[B`. An exact letter interface will reject that token. Check the full decoded text before interpreting a format failure as a reasoning error.

## How to tell if it helped

Compare with the **same swapped examples** and both weights set to zero. Also test each weight alone. Hold optimizer steps, batch order and retention settings fixed. Measure how many fresh cases produce the right answer in *both orders across every format*. Include the original frozen model. Check lost answers separately, inspect scope bypasses and keep normal export gates. A smaller offset can coexist with worse accuracy or weaker signal. Run this comparison before enabling the option on a new task.
