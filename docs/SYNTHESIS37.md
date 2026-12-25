# Receiver Synthesis · Evolve 3.7

Two support tickets get the same answer. The final choice tells you little about whether the model represented their differences earlier. A **receiver** turns those representations into a decision. In this experiment, you supply examples of a useful distinction, two ways to phrase the same question and a rule for reversing the answer. ORIGAMI looks for a small classifier that can use that distinction in a new format.

**The model stays frozen.** The classifier learns from labeled examples. It operates on two prompts per decision, with a fixed list of answer tokens. It does not teach the model to generate explanations. It can also learn a shortcut, which is why the separate verification and protection panels matter. See the [actual outcomes and failures](SYNTHESIS37_RESULTS.md).

## Try it

In a matching checkout with the `apple` or `evolve` extra installed, set `MODEL` to a supported local model directory. Choose either command.

~~~sh
python examples/synthesis37/local.py "$MODEL" --backend mlx
python examples/synthesis37/local.py "$MODEL" --backend hf --device cpu
~~~

The [ticket demo](../examples/synthesis37/local.py) uses artificial requests. Each panel holds out request phrases. IDs distinguish repeated templates, so this is a wiring test. The [research example](../examples/synthesis37/README.md) uses separate natural language and spatial sources.

## Your own task

Use a stable source ID, two prompts in `x` and the forward label index `y`. For teaching and development add a second wording of the same pair in `alt`. Here the customer needs access. The reverse prompt swaps the answer assignments. Both should send the ticket to the same team.

~~~python
row = dict(
    id="ticket-247",
    x=["Locked out. A access, B billing. Queue:",
       "Locked out. A billing, B access. Queue:"],
    alt=["Ticket: Locked out. Access [A], billing [B]. Letter:",
         "Ticket: Locked out. Billing [A], access [B]. Letter:"],
    y=0,
)
~~~

`labels=[" A", " B"]` specifies the actual tokens. `inverse=[1,0]` means that an A in the first prompt corresponds to B in the second. Select a permutation that undoes itself. Test the mapping and label tokenization on your checkpoint. A different valid example is reversing each direction in a spatial route.

| Panel | Rows | Purpose |
|---|---:|---|
| `train` | 8–256 | Fit candidate readouts on two formats |
| `development` | 8–512 | Choose an incumbent, candidate and optional switch threshold |
| `verification` | 8–512 | Check the chosen candidate on independent examples in a new format |
| `protected` | 8–512 | Check previously correct decisions within this task |
| `predict` | 1–512 per call | Use fresh unlabeled pairs in `x` |

These are interface limits. Eight examples can be far too few to pass verification. Keep every variation of a source in the same panel. Use reliable independent labels. Separate source documents, duplicates, paraphrases and shared templates when they would leak answers. The API checks IDs and duplicate prompts, including tokenized prompts. It cannot detect every semantic dependency.

~~~python
from origami.evolve import Evolve, EvolveConfig

settings = EvolveConfig(tokens=6, batch=8, depth=2, candidates=0)
with Evolve(model_dir, backend="mlx", config=settings, max_weight_gb=8) as model:
    reader = model.synthesize_receiver(
        train=teaching_rows, development=selection_rows,
        verification=confirmation_rows, protected=regression_rows,
        labels=[" A", " B"], inverse=[1, 0],
        selective=True,
    )
    reader.verify()
    print(reader.accepted, reader.explain())
    print(reader.report["collisions"])
    print(reader.report["retained_bytes"])
    predictions = reader.predict(fresh_pairs)
    print(predictions["rows"][0], predictions["work"])
~~~

Choose the mode before seeing verification outcomes. Use `backend="hf"` for PyTorch. Keep the Evolve session open and use it serially. Supply only matching tasks to the resulting receiver. A rejected receiver answers with the selected score-based incumbent, which may itself differ from the raw model. Prediction indices of −1 and answers of `None` denote ties. Omitting the receiver entirely preserves normal generation.

## How it works

1. **Measure the question pair.** In one causal forward per prompt the backend reads the last valid token, averages contextual states across valid positions, and records the corresponding mean input embedding. Causal right padding is excluded. The original vocabulary head supplies the label scores. The new readout runs outside the transformer.
2. **Locate ambiguity.** Fit the eight [existing frozen methods](RECEIVER36.md) on teaching data. Choose by individual development accuracy and then by fully correct sources. `collisions` lists identical pairs of discrete outputs associated with different correct first answers, with old and proposed counts. Those outputs can hide a distinction. The underlying continuous scores may still differ.
3. **Construct candidates.** Learn linear and second-order ridge readouts. Fit normalization on teaching examples only. Select by development performance with preference for the simpler conventional branch on equal scores. No optimizer updates to the model or its adapters.
4. **Confirm with independent outcomes.** An incumbent already at 90% development accuracy stays in place. Require a strict development gain, at least two percentage points of improvement on verification and a one-sided paired sign test at `0.05 / 8`. Count each source once by whether more of its orientations were correct. Omit tied sources. The fixed threshold budgets eight comparisons in the research panel. Repeated retries on the same labels invalidate this interpretation.
5. **Protect and retain.** Require at least one correct incumbent answer on protected data and zero previously correct orientations lost. A single lost answer blocks retention even when the average improves. Only the accepted transformation or the incumbent remains attached to the in-memory reader. `verify()` checks local consistency of the selected reader and report. It cannot authenticate labels, prove future safety or certify the model files. Test again on independent downstream inputs before relying on it.

### Two experiments, two distinct policies

**Whole-task synthesis** is the default experiment. Let `X` be a matrix of paired features from teaching formats A and B. For each source, form a row of `D` by subtracting B from A after common centering and scaling. The rows of `U` are up to eight leading right singular vectors of `D`. Test both `x` and `x − (x Uᵀ) U`, with unit normalization. The second choice removes directions that vary with wording. This can also remove useful information. Fit ridge with linear kernel `k` or `(2k + k²)/3`. Compare predicting the known label directly against correcting a half-strength incumbent vote. The vote is fixed for that receiver, with one quarter per aligned orientation. Score ties contribute no vote. The 96 recipes vary input, kernel, regularization, correction and suppression. The pooled input embedding is a separate study control.

**Selective synthesis** uses `selective=True`. Compute either the concatenation of both view features or their normalized difference. Try contextual states and input embeddings. When a swap negates the difference, its linear scores should swap and its quadratic scores should stay invariant under label reversal. For target vector `y` and reversal permutation `P`, split the target into

~~~text
even = (y + Py) / 2                  odd = (y − Py) / 2
score(x) = mean(even) + linear(x, odd) + quadratic(x, even − mean(even))
~~~

The quadratic term is optional. The two terms are separate ridge fits. A swap permutes the constrained scores because the linear part changes sign and the even part stays fixed. This identity covers the constrained branch before fallback. A swap need not have that effect on the unrestricted branch or incumbent. If both question versions have the same mean embedding, subtraction can erase the whole signal.

For each of 36 candidates, measure the top-two score gap on development. Place a threshold just above the largest gap at which replacing the answer destroyed any incumbent success. Use the candidate only above that threshold. This is an empirical risk screen. A distribution change can make a confidently wrong answer cross it. There is no guarantee of future preservation.

### Operational limits

- The receiver uses 2–32 distinct, single-token answers. It depends on the supplied inverse and class convention. Use a fresh session. There is no automatic model routing, persistence, export, serving authorization or background training.
- Both modes pay for two prompts per prediction. Training and development use four prompts per source. Separate work counters include padded positions, prompt tokens and wall time. Each split is limited to 48 million representation values and each native batch to 16,384 positions. Lower the batch size for long inputs. GPU and CPU workspace are additional.
- Linear readers store coefficients. Nonlinear readers can retain transformed teaching activations as kernel references. Treat those as private. `retained_bytes` counts the additional array buffers only, excluding the incumbent, report, capture and model. Rejected proposals retain diagnostics but no new coefficients. Closing the session disables prediction. Drop the Python object to release its data.
- Passing a probe means that the new receiver can use a signal under these conditions. It does not establish that the model used that signal in its own answer, that the representation is uniquely recoverable, or that the improvement extends to open-ended language.

[Implementation](../src/origami/evolve/synthesis.py) · [Selective correction](../src/origami/evolve/selective_receiver.py) · [Backend reads](../src/origami/evolve/synthesis_capture.py) · [Session](../src/origami/evolve/synthesis_session.py) · [Controls](../tests/test_synthesis37.py)
