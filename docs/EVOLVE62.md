# Evolve 6.2 · Dynamic Relational Engram

**Teach a local model a small decision, check what it breaks, then keep or undo it.** This Python preview works with two single-token answers. One receiver handles all the requests in its memory. It gets the prompt alone, without a task ID, partner prompt or list of demonstrations.

[Measured results](EVOLVE62_RESULTS.md) · [Two-lesson example](../examples/engram62/tickets.py) · [Reproduce the comparison](../examples/engram62/README.md)

## Try it on a private checkpoint

Use Python 3.12 and the 6.2 source tree. The study used dense Qwen2.5-0.5B and SmolLM2-360M on Apple silicon. Use a supported full-attention decoder with a bias-free head, RMS normalization and a single device. Keep one session per worker. This class uses the Evolve model loader and temporarily operates on its decoder.

~~~sh
python -m pip install '.[apple]'
python examples/engram62/tickets.py /path/to/model private-tickets.json --backend mlx
~~~

For Hugging Face and PyTorch install `'.[hf]'` and use `--backend hf`. The example checks the answers against a synthetic ticket ledger. It tries two lessons, prints the effects of each candidate, checks a new request from each team, reloads the memory and rolls back a version. Use a new file name each time. Keep that file private.

## Bring a real rule

Choose two labels that each tokenize to one token. Supply contrasting prompts as ordered pairs. In this example, A means that dispatch must act and B means the request is already resolved. In an application, implement the checker from independently recorded outcomes.

~~~python
from origami import DynamicEngram

teach = [
    ("Dispatch. Open ticket 21.", "Dispatch. Close ticket 22."),
    ("Dispatch. Start case 41.", "Dispatch. Resolve case 42."),
]
checks = [("Dispatch. Open case 71.", "Dispatch. Close case 82.")]
ledger = {p: y for a, b in teach + checks for p, y in ((a, "A"), (b, "B"))}

def verify(prompt, answer):
    return ledger.get(prompt) == answer

with DynamicEngram("/path/to/model", backend="mlx") as memory:
    print(memory.teach(teach, checks=checks, verify=verify))
    print(memory.predict(["Dispatch. Start ticket 95."], trace=True))
    memory.save("private-replay.json")
~~~

A small example can legitimately return `preserve`. For an actual qualification decision, collect independent cases with confusing wording, previously learned exceptions and different subjects. Keep a final audit outside the loop. A receiver can pass every development check and still lose an old answer on a new phrasing.

## What happens to a request

| Component | What the engine actually does |
| --- | --- |
| Multiscale memory | Indexes 1–4 token and 3–5 character sequences, then compares the mean and final hidden states to verified observations. |
| Internal intervention | Changes the last input position before the last decoder block on a second pass. The block, normalization and the model's own output rows determine the answer. |
| Receiver control | Sets a target A-minus-B margin, discounts weak support and limits the change relative to the residual norm. A change exceeding the cap after casting is discarded. |
| Verified writes | Checks the proposed answer and its alternative. Rebuilds candidates off to the side and checks each previously correct protection answer before activation. |
| Selective inheritance | Carries selected teaching contrasts to another session. Can rediscover which label applies with the destination's checker. The new session supplies fresh checks. |
| Consolidation | Competes a learned dense readout with the whole lookup table and a reduced index. The dense readout needs no stored support rows for prediction. Base weights stay fixed. |
| Recursive management | Keeps a bounded history. The active receiver drafts the next answers, new evidence can update the receiver, and a verifier can replay or undo the last event. |

### What the numbers mean

For each question the first pass produces the original logit margin `m`. The dense similarity `H` uses centered, unit-normalized pooled and last-position features with weights 0.75 and 0.25. The sparse similarity `L` weights token and character TF-IDF cosines by 0.35 and 0.65. Centers and document frequencies come from teaching prompts alone. The full kernel uses an elementwise interaction.

~~~text
K = 0.50 H + 0.37 L + 0.13 (H ⊙ L)
y = (+1, −1, +1, −1, …)
α = solve(K + 0.12 (I + Dᵀ D)⁻¹, y)
z = K(query, teach) α
~~~

Each row of D subtracts the two members of a pair. This is kernel ridge regression with an extra penalty on pair-difference errors. Pairing affects fitting. At inference a question is scored independently. The compact candidate uses H alone and stores its exact primal projection. The pruned candidate can drop up to a quarter of the teaching pairs from the serving index based on redundancy. The private replay history remains available for future fits.

The gate is `clip(7 |z| + 0.8 support, 0, 1)`. Support is the strongest full or local similarity, or `|z|` for the compact model. The requested shift is `gate × (6 tanh(3z) − m)`. These constants are fixed heuristics. This gate is **not a calibrated probability**.

With `site="block"`, the direction uses the difference of the two unembedding rows multiplied by the final RMS weights. The sender's RMS supplies the scale estimate. The final nonlinear block can change the result, so the engine measures the actual outgoing margin. With `site="readout"`, the change is after normalization, along the output-row difference. At this site projection gives the minimum Euclidean change for the requested margin, up to the cap. This identity does not apply through a nonlinear block.

`trace=True` reports `before`, `after`, `memory` (z), `gate`, the actual `relative` change and the history `version`. An exact margin tie picks the first label. Decisions are constrained to the two allowed rows. The engine does not generate free text.

### Use the simpler decision path

Pass `site="direct"` to bypass the second decoder pass. This mode fits only the full joint memory, applies the same development protection rule and uses the sign of z once a proposal is accepted. Before the first accepted update it uses the unmodified model. It is the mechanism behind the direct joint control in the study. An ordinary classifier can take this path when the answer is a routing code.

In all modes `trace["decision"]` is the score used for the answer. `trace["source"]` distinguishes the model from the external memory. In direct mode the model's `before` and `after` margins are identical, the dose and gate are zero, and the memory decision has its own scale. Choose the mode before evaluating a new domain.

## Writes, transfer and recovery

- `teach(pairs, checks=..., verify=...)` requires exactly one true and one false Boolean verdict per prompt, consistent with pair order. A candidate must improve either correct answers or complete pairs on new checks, regress on neither, and lose zero previously correct old checks. Ties favor compact, then pruned, then full. The active receiver stays unchanged on a veto.
- `correct(groups, checks=..., verify=...)` accepts the two opposing prompts in either order. It drafts answers, counts mistakes and asks the checker about both labels. All verified contrasts enter the proposal, including those already correct. Checks remain in label order.
- `target.inherit(source, events=[1], mode="relations", checks=..., verify=...)` selects one-based source events and relabels the contrasts under the target's rule. `mode="answers"` additionally requires the original labels and answer direction to remain correct. Start a fresh session with your labels alone to share only the output format. Transferred text still needs permission to cross scopes. This separate transfer API was tested with a reversed toy rule. The main experiment carries evidence within one session.
- By default a rejected lesson leaves no stored event. `teach(..., retain_evidence=True)` keeps independently checked examples and their check panel even on rejection. This is useful for joint rehearsal and was used in the study. The event counter then includes vetoes. A later proposal can use the retained examples. Never use this option for untrusted or withdrawn evidence.
- `save(path)` writes an exclusive private JSON replay record containing raw inputs and verifier-approved orientations. `restore(path, verify=...)` requires a fresh matching receiver, verifies the record digest, repeats the checks and reproduces each chosen action. The digest detects accidental changes. Use only trusted records. `rollback(verify=...)` rebuilds through the preceding event. File copies already saved remain on disk.
- Limits per session are 256 teaching and 256 checking pairs. Each prompt is bounded to 2,048 characters and 256 tokens including the decision suffix, subject to the model context. A prediction batch accepts up to 512 prompts. Normalized or token-identical prompts cannot cross stored teaching and validation sets. Separate real entities and templates yourself.

Use an independent checker and requalify after changing the model, domain or answer contract. The Python preview has no automatic deployment path. Existing Evolve jobs retain their behavior.
