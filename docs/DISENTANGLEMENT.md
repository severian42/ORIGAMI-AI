# NEXUS 1.4 · Relational disentanglement

**When should the model ignore order?** Consider the two records below.

| First record | Reordered record |
|---|---|
| X wrote the draft. | Y edited the draft. |
| Y edited the draft. | X wrote the draft. |

The writer stays X. The first person listed changes from X to Y. Teaching a model to ignore position everywhere could destroy the second skill.

[Local example and full experiment](../examples/disentangle14/README.md) · [Signatures](SYMBOLS.md#orderlearner-methods) · [Earlier binding study](BINDING.md)

## One case, two receivers

A receiver here means the task the model must answer using the same evidence. Each case crosses two orders, two assignments of participants to facts and two questions for each of two tasks. The code constructs 16 separately answered prompts.

```python
from origami import order_event, order_profile

case = order_event(
    "draft", ("X", "Y"),
    ("{name} wrote the draft.", "{name} edited the draft."),
    ("Who wrote it?", "Who edited it?"),
    ordinal=("Who is listed first?", "Who is listed last?"),
)

# A bad system always chooses the first person mentioned.
role = list("XXYYYYXX")
# It can still get all eight explicit order questions right.
ordinal = list("XYYXYXXY")
report = order_profile([case], role, ordinal)
print(report["flips"], report["role"], report["order"])  # 4, 4, 8
```

The builder inserts the participant exactly once per statement. For an order change the validator requires two adjacent lines to exchange places and all remaining text to stay identical. Supply verified role descriptions and unambiguous questions. The validator cannot certify semantic equivalence, detect every paraphrase leak or ensure that a prompt has no other cues.

## Try a local training run

This is an experimental MLX extension for full-attention dense SmolLM3 and Qwen3 checkpoints with tied embeddings. Install from the local alpha checkout. For a runnable example use the [demo](../examples/disentangle14/demo.py). The following snippet assumes the current directory is `examples/disentangle14` and `model_path` points at a compatible local checkpoint.

```python
from origami import OrderLearner, verify_binding
from records import panel, rehearsal

with OrderLearner(model_path, method="selective", steps=64) as learner:
    learner.fit(panel("train", 16), panel("dev", 6),
                rehearsal=rehearsal(n=6), folder="private-order-run")
    print(verify_binding("private-order-run")["picked"])
    screen = learner.screen("private-order-run",
                            panel("test", 4, paraphrase=True),
                            guards=rehearsal(54, 4))
    print(screen["passed"], screen["losses"])
    # The base is active again.
```

- `fit` trains one shared reversible LoRA and returns to the original model. Each step uses 16 paired rows and four replay rows. Use 1–64 unique events per split, at least two distinct rehearsal pairs and a fresh private output directory. Binding answers including a leading space must encode to one token. Keep training rows within 256 tokens. Each of four development checkpoints competes on the sum of complete role and ordinal tables, then exact rows, then earlier step. The stored checkpoint remains provisional.
- `load_candidate` explicitly enables that checkpoint, including rejected research candidates. `generate` is ordinary first-line greedy decoding. `audit` generates each answer without cross-prompt evidence. `reset` restores the original state. `screen` reloads the candidate, independently checks both states and always resets. It requires more fully solved role cases, no extra flips or invalid role outputs, at least one originally correct guard and no broken correct answer. Loss indices refer to all role answers, then all order answers, then guards. A pass applies only to this panel.
- `intervene` needs all 16 prompts for diagnostic comparison. It returns records alternating role and ordinal tables, plus a matrix of shape `[2 × cases, 3, hidden width]`. The axes are fixed mention position, role and ordinal. Ordinary generation never sees these edits. Use at most 100,000 prompt tokens per diagnostic call. `verify_binding` checks recorded schedules, checkpoint selection, inputs and adapter identity offline. It does not repeat the gradient steps.
- Keep prompts, states and model artifacts private. An interruption leaves a partial directory. Use a new directory for a retry. See the example for the separate held-out audit.

## What the objective changes

Use signs +1, −1 for the two values of layout L, assignment A and question Q. Code the first participant as +1, the other as −1. The desired answers on the two tasks have patterns A×Q and L×A×Q. Always selecting the first mention gives L×A. These three patterns are orthogonal on the balanced eight rows. `order_contrasts` takes their signed averages at the last prompt position. The resulting **vectors need not be orthogonal**. Orthogonality holds over the input table.

Full cross entropy trains all six adapted blocks, including the correct line ending. On the first three, take the model's final RMS normalization and tied output embedding as a fixed intermediate readout. Measure the score of the correct participant minus its rival. For two versions of the same query let `c` be their mean signed margin and `d` half their difference. Then

```text
min(m1, m2) = c − |d|
```

The objective smooths the absolute value. For a role query it encourages the same answer under both layouts. For an ordinal query the second signed margin is measured against the reversed target. The shared objective thus encourages opposite *raw* decisions where order matters. Internally the code enumerates the second ordinal layout with reversed questions to reuse the 1.3 answer contract, then restores the original query alignment before pairing.

On role prompts, the other three competing response patterns are fixed position, fixed identity and fixed semantic role. Their coefficients use L×Q, A×Q and Q on **correct-signed** margins because signing has already multiplied by A×Q. A detached softmax of the magnitudes allocates pressure toward stronger competitors for each observed event. No future examples enter that calculation.

The auxiliary weight is 0.12 by default. Within the auxiliary loss, 35% rewards individual margins, 30% rewards the worse layout, 20% penalizes competitors relative to the desired component, and 15% discourages excess differences in signed margins. The target gap is three score units, with a one-unit offset on the consistency penalty. These are engineering choices. The [implementation](../src/origami/evolve/disentangle_mlx.py) contains the exact terms.

| `method` | Matched control |
|---|---|
| `ce` | Conventional token supervision with identical augmented data |
| `point` | Individual hidden-state margin supervision |
| `output` | Same selective objective at the final vocabulary readout |
| `fixed` | Uniform weight across the three competing patterns |
| `blind` | Treat the ordinal swap as if the answer should stay fixed in the two paired terms |
| `selective` | Receiver-specific paired margins and adaptive competition |

## What the audit can establish

A flip requires a valid change from one participant to the other when only the two evidence lines swap. A constant response, blank output or invalid response can also lower this count. Report invalid responses, complete role cases, correct ordinal answers and complete 16-row cases alongside it.

During replay the library erases the fixed-position component, exchanges last-position residuals across orders, reverses role or ordinal interactions and compares perpendicular controls of the same length before rounding. It keeps the rest of the context intact and replays the real remaining blocks. Unedited scores must exactly match an independent forward pass with identical batch shapes. Restoring the original state must recover the original recorded output. Swapping the full final prompt state can move other information too. A change in prediction is evidence about that intervention and these inputs. It does not identify a unique semantic circuit.

This experiment tests separate statements that can move verbatim. The older 1.3 test often changed both syntax and order. Its rates cannot be directly compared with 1.4.

## When you can afford eight views

`remove_position_bias(scores)` accepts a length-eight vector of score differences between two fixed names, or an array of shape `(..., 8, width)` in which every column always denotes the same output. It removes the component along the fixed first-mention pattern `p = [+ + − − − − + +]`. No labels are required. The rows must be in natural order (layout, assignment, question), with the first row mentioning the first participant before the second.

```python
from origami import remove_position_bias

# Scores for X minus scores for Y, with a large first-mention bias.
raw = [4, 2, -4, -2, -2, -4, 2, 4]
print(remove_position_bias(raw))   # [ 1. -1. -1.  1.  1. -1. -1.  1.]
```

For each column this computes `x − p(pᵀx)/8`. Applying the operation twice is the same as applying it once. It preserves both the role pattern and the ordinal pattern in the scores because those patterns are orthogonal to `p`. The nonlinear top-token decision can still change in either direction. These guarantees concern the supplied balanced table only. An incomplete table, inconsistent token order, or a task where fixed first mention is the intended behavior invalidates the interpretation. This extra comparison was added after seeing early results. It is a diagnostic for multi-view workflows with aligned inputs. It is never applied in normal generation.

## What happened in the local comparison

We tested this with rank-8 adapters on SmolLM3-3B and Qwen3-1.7B. [The reproduction recipe](../examples/disentangle14/README.md) includes six methods, two development learning rates each and two new training seeds. Conventional cross entropy (CE) got the identical counterfactual examples, rehearsal and 224 steps per seed. Runtime varied. Each method saw 28 held-out participant pairs per seed. Each pair has eight role questions and eight questions about order.

| Model | Method | Correct role answers /448 | Wrong switches /224 | Invalid role answers /448 | Correct order answers /448 | All eight roles correct with explicit wording /56 |
|---|---|---:|---:|---:|---:|---:|
| SmolLM3 | CE | 205 | 82 | 85 | 264 | 9 |
| SmolLM3 | Selective | 157 | 52 | 172 | 249 | 17 |
| Qwen3 | CE | 239 | 105 | 43 | 347 | 44 |
| Qwen3 | Selective | 226 | 160 | 26 | 300 | 50 |

The first four metrics use indirect descriptions. No trained method got all eight role questions right on any indirect case. In the last column the descriptions name the roles explicitly. These are familiar relations with new names, wording and arrangements. The test is small, and some indirect descriptions rely on ordinary assumptions. For instance, the lender of a book might not own it.

**Why we keep the training objective experimental.** SmolLM3 looked less sensitive to reordering. On the 91 swaps where both systems answered with valid names in both layouts, CE switched 46 times and selective switched 49. Qwen3 also switched more on the shared valid subset (97 versus 139 out of 176). Both models lost some previously correct guard answers.

**A useful diagnostic.** On the CE checkpoints, removing the measured first-mention component from the last prompt state raised Qwen3’s correct role tokens from 239 to 258 and SmolLM3’s from 205 to 214 out of 448. The equal-length perpendicular edits scored 238 and 201. Erasure also broke 26 and 15 previously correct role tokens respectively. A simpler comparison that pools the scores of two layouts can also help when the answer options and task type are known. Neither replay nor pooling is a single-prompt training gain. Use the controls and a fresh preservation panel before considering an intervention.
