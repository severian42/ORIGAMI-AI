# NEXUS 1.3 · Intrinsic relational binding

A model that answers **L** when asked who sent a parcel might simply repeat the first name. Ask it who received the parcel. Exchange L and R. Describe the same event in the opposite order. A model that follows the relationship has to change its answer on some edits and keep it on others.

[Run the local example](../examples/binding13/README.md) · [API signatures](SYMBOLS.md#bindinglearner-methods) · [Earlier consolidation experiment](CONSOLIDATION.md)

### What a developer supplies

Two independently worded layouts of the same event. For each layout, cross two role assignments with the same two questions. Every row contains a prompt and a verified answer.

| Description | Who sent it? | Who received it? |
|---|---|---|
| L sent a parcel to R | L | R |
| R sent a parcel to L | R | L |
| R received a parcel from L | L | R |
| L received a parcel from R | R | L |

Read the table left to right, top to bottom. Each event is a dictionary with a unique `key` and eight `rows`. Each row has `prompt` and `answer`. The sequence of labels must be `A B B A A B B A` for any two distinct answers A and B. The learner rejects overlapping prompt text and repeated event IDs between splits. You still own the event semantics, the source labels and independence of the examples. Check that each swap really does change the requested relationship.

### Train, check, undo

Use a dense full-attention, tied-embedding SmolLM3 or Qwen3 checkpoint on Apple MLX. This is an opt-in experimental backend. Start in a local source checkout with the Apple dependencies. The public example includes both the event generator and guard prompts.

```python
# Run in examples/binding13 after installing the local package.
from origami import BindingConfig, BindingLearner, verify_binding
from dispatch import events
from demo import replay

with BindingLearner(model_path, config=BindingConfig(steps=64)) as model:
    model.fit(events("teach", 24), events("dev", 8),
              rehearsal=replay(400), folder="private-run")
    print(verify_binding("private-run")["picked"])
    check = model.screen("private-run", events("test", 8), guards=replay(500))
    print(check["complete"], check["losses"], check["passed"])
    # The frozen model is active again even if the screen failed.
```

- `fit` starts from the original model. It records a provisional LoRA checkpoint, then restores the base. Use a fresh private directory. The JSON includes verbatim examples. The adapter file is a research artifact and carries no permission to deploy.
- `screen` generates first lines independently on the eight rows and separate previously learned tasks. Passing requires an increase in complete events, at least one previously correct guard and zero lost correct rows anywhere. Loss indices count event rows first, then guard rows. A pass describes these inputs only. Reserve a fresh audit if you use the check to select a candidate.
- `load_candidate` explicitly enables a local candidate for analysis, including a rejected one. `generate` uses ordinary greedy decoding. `audit` tests full answers on unseen events. `reset` returns to the frozen base. To reopen a run, use the same model and `BindingConfig`.
- `intervene` needs the other prompts in each event. It returns per-row diagnostics and a matrix with two signed contrast vectors per event. It reruns the downstream computation and does not install the patches. These privileged edits never assist the scores from `generate` or `audit`.
- `verify_binding` works with NumPy on CPU. It checks the inputs, schedule, four development selections, losses and tensor checksums. It cannot attest to how examples were authored or independently reproduce gradients. Keep run files local and use trusted inputs.

### Inside the model

The default six adapted decoder blocks use rank eight updates on the query, value, attention output and two feed-forward projections. The original tensors remain frozen. At the final prompt position after three of those blocks, let `h` be the residual vector entering the remaining receiver. For a single layout measure

```text
D = (h00 − h01 − h10 + h11) / 4
```

A term depending only on assignment or only on question cancels. An interaction survives. This algebra applies to arbitrary vectors. A surviving interaction can still encode a shortcut. That is why the engine has separate tests for cross-layout transfer, interference and causal use.

The training readout applies the model's final RMS normalization at the intermediate site, then takes the signed difference between the correct and opposite tied embedding scores. Call these margins `m`. The average of four signed margins projects the interaction of **normalized** states onto the A-minus-B embedding direction. The causal edit uses **raw** states. Normalization is nonlinear, so these two operations generally differ.

For eight margins let `c` be their mean. A conservative lower bound on the smallest margin is

```text
B = c − sqrt((7/8) · sum_i (m_i − c)^2 + 1e-6)
```

The deviations sum to zero. Each deviation is a dot product of the centered margin vector with the corresponding coordinate axis minus the all-ones vector divided by eight. The latter has length √(7/8). Cauchy–Schwarz gives the bound. This is a bound on eight observed scores. It provides no guarantee on unseen inputs or even the next layer.

`binding` adds `weight × (0.85 mean softplus(4 − quartet mean) + 0.15 mean softplus(2 − B))` to ordinary full-vocabulary token cross entropy. The first term rewards the association in each wording. The second discourages concentrating success in one cell. Answer supervision follows the whole suffix. The auxiliary term acts only on the trainable blocks before the tap. All approaches train on both orders, both questions, both role assignments and the same rehearsal examples.

| Mode | What changes relative to the default |
|---|---|
| `ce` | Ordinary token training with all counterfactual examples |
| `point` | Intermediate supervision on individual margins |
| `mean` | Only the pooled quartet term |
| `output` | The structured objective applied at the final logits |
| `wrong` | Exchange intermediate axes between two disjoint events, keep correct CE labels |

For the diagnostic only, subtract `sD` at the prompt boundary to erase the interaction or `2sD` to reverse it, where `s` has signs `+ − − +`. Compare against a perpendicular perturbation of equal length before rounding and a transplant of the matching interaction from the second layout. Replay original residuals to verify restoration. This measures sensitivity to one set of interventions. Neither decoding the signal nor flipping an answer establishes that the model uses a uniquely semantic representation.

### Bounds and limitations

Use 2–128 training events, 1–128 development events and 2–128 rehearsal pairs with distinct answers within each pair. Each binding answer with its leading space must be one reversible token. Use at most 256 combined tokens per training row. The separate screen accepts 1–128 guard pairs. Choose 4–512 steps divisible by four. Place `STOP` in the run directory or its parent to halt at a training boundary. Each proposed update starts with two complete events and two rehearsal pairs. Four canonical teacher-forced evaluations select the most complete events, then most exact rows, then the earliest checkpoint. Full generation is evaluated independently.

Batch shape can affect low-precision activations. The intervention path groups identical prompt lengths as ordinary decoding does and checks every native logit against a separate unmodified forward. Training and development use a frozen prefix cache. Results from padded prompts, exact batches and single examples can differ. Always test the serving configuration.

This mechanism uses supervised examples of a named relation. It has no autonomous label source, no weight merge, no cross-task deployment gate and no promise of general-purpose reasoning improvement.

### Where did the answer come from?

After generation, `binding_profile(events, answers)` gives a descriptive decomposition of all eight responses. Use paired layouts where the first mention switches. Let L, A and Q each have values +1 and −1 for the two layouts, assignments and questions. Code the first answer name as +1, the other name as −1, any other response as 0. Average the coded output times each of the eight products of L, A and Q.

- `assignment_question` (A×Q) is the desired relationship. A coefficient of +1 means eight out of eight. A coefficient of −1 means every answer is reversed.
- `layout_assignment` (L×A) is a preference for a mention position if the second layout reverses name order. Either a first-name or a last-name strategy can yield all its energy here.
- `assignment` alone means sticking to one role regardless of the question. `constant` indicates a fixed name preference.

The squares of the eight coefficients sum to the fraction of responses that named either participant. Exact accuracy equals half that fraction plus half the signed A×Q coefficient. These identities follow from orthogonality on the eight binary combinations. Coefficients describe the pattern of answers. Establishing the internal cause requires an intervention. In the 1.3 study this analysis was added after the Qwen runs and is exploratory.


## What happened in the first comparison?

In a local, synthetic transfer task, each of two training seeds faced the same 56 new events. Within one model and method, these count as 112 event evaluations and 896 generated answers. They represent 28 name pairs reused across eight template pairs. There were six training methods, 256 updates each, identical counterfactual augmentation, and two equally budgeted rate trials per method and model. The primary success criterion was at least five percentage points more complete events on both models with a positive lower paired bound, both seeds improving and no increase in previous losses.

| Model and method | Exact answers /896 | Both sides of a role swap /448 | All eight /112 | Prior answers lost |
|---|---:|---:|---:|---:|
| SmolLM3-3B ordinary CE | 537 | 194 | 0 | 5 |
| SmolLM3-3B binding | 594 | 235 | 3 | 5 |
| Qwen3-1.7B ordinary CE | 584 | 231 | 13 | 9 |
| Qwen3-1.7B binding | 593 | 248 | 12 | 8 |

**Neither model demonstrated mastery or met the superiority criterion.** The paired 95% bootstrap intervals on complete-event differences were 0.0 to +6.25 points for SmolLM3 and −2.68 to 0.0 points for Qwen3. Intervals condition on the chosen templates and seeds. On SmolLM3 even the wrong-axis auxiliary control solved seven complete events. On Qwen3 all twelve complete binding successes were also solved by CE in the same seed. The protection check found regressions on each model. Keep candidates offline.

In activation replay, reversing the measured interaction moved the initially correct next token to the opposite participant in 195/594 SmolLM3 and 272/593 Qwen3 predictions. The equal-length orthogonal control did this in 4 and 8 respectively. Ordinary CE showed the same kind of sensitivity (108/537 and 233/584). This diagnostic finds an actionable direction. It does not establish that the auxiliary objective invented it or that the vector carries only the desired semantic relation.

A follow-up profile found that every response exactly followed a single mention position in 20/112 SmolLM3 and 19/112 Qwen3 binding events. That pattern gets four of eight right. One concrete use of the library is catching this failure before adopting an adapter. Use `binding_profile` for the pattern, `intervene` to test causal sensitivity and `screen` to check live regressions.
