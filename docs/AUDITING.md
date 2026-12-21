# Audit a decision, then challenge it

Use an isolated Python environment and a [supported checkpoint](PORTABLE.md). Install `python -m pip install "origami-local[hf]"` for this Qwen example. For MLX choose a [supported Apple checkpoint](START.md#mlx-on-apple-silicon). The example uses a cached Hugging Face alias. Replace it with a local model folder if needed.

~~~python
import origami

question = "Iris arrived after Chen. Noor arrived after Iris. Who was last?"
choices = ["Iris", "Chen", "Noor"]
receiver = origami.Receiver("Noor", min_gain=0.05, max_interference=0.10)

with origami.autonomous("qwen2.5") as model:
    ordinary = model.reflect(question, choices)
    print(ordinary.inspect())
    result = model.audit(question, choices)
    print(result.answer, result.verify(receiver))
    result.visualize("audit.html")
    result.export_evidence("case.evidence")

# No model needed from here on
case = origami.load_evidence("case.evidence")
print(case.inspect()["verification"])
~~~

The **receiver** defines a specific decision to measure. Here the caller wants to raise the score of Noor over its strongest competitor. The target is used for analysis after the audit. It never supplies an answer key to reflect. A wrong target can receive a higher score. Evaluate accuracy independently.

## Pick the right evidence level

| Result level | How to get it | What can be checked |
|---|---|---|
| trace | model.reflect | Recorded scores, bounded vote, tie handling, review decision. Reported restoration only. |
| causal | model.audit or model.reflect with audit=True | Raw activations, logits, independent SVD reconstruction, measured next input, parameter hashes, negative direction, transplantation, cancellation and fresh replay. |
| skipped | Neither mode has a usable contrast | Decision and reason only. No causal conclusion. |

For open questions omit choices. The agent compares two generated short drafts and may return the first or abstain. A full audit stores the draft token sequences and verifies the subsequent candidate decision. It does not independently regenerate the draft text or verify a tokenizer from an offline bundle. Two matching drafts do not prove truth. Full audit and the separate compare option cannot be combined.

Full capture runs under the session lock. Use the attached checkpoint exclusively in eval mode, without other writers or model hooks. Inference and reviewer decisions use the original profile. The optional controls use subsequent fresh forward passes. The integrated transplant and cancellation use the same loaded session. For a stricter test, load an independently initialized copy of the same checkpoint and call `model.replay_audit(case)`. Borrowed PyTorch sessions have session-specific identities. A different session cannot replay such a capture.

Inspect `result.work` for decision cost and `result.inspect()["audit_work"]` for additional work. With k supplied choices the decision uses 2k+2 prefills when it edits and two more for a disputed review. Full evidence adds 11 prefills on PyTorch or 12 on MLX, plus three streamed parameter hashes. Audit total_seconds includes the decision. Open questions add two capped drafts. A no-edit result still checks parameter hashes in audit mode. Full capture can be substantially slower than a normal request. Use short prompts. The boundary capture is limited to eight million position-by-width values. Exact replay can fail on nondeterministic devices. Never interpret a raised verification error as a pass.

## Observability

The sites list reports residual magnitude and the fraction remaining after nuisance reduction at each of three depths. Order winners show sensitivity to presentation. The full trajectory compares every last-token block output to its clean counterpart for the selected and opposite interventions. These are observable contrasts in a particular set of prompts. Large movement does not establish a semantic representation.

## Controllability

~~~python
with origami.autonomous("qwen2.5") as model:
    report = model.control(
        question, choices, receiver,
        verify_on="Chen came first, then Iris, then Noor. Who finished last?",
        protect=["Chen came first, then Iris, then Noor. Who finished first?"],
    )
    print(report.action, report.reason, report.selected)
    report.visualize("control.html")
~~~

The control test is deliberately separate from ordinary inference. It tests **whether a specified answer can be favored**. It must never be used to score an unsupervised accuracy benchmark with the correct answer as its target.

For a vector of label logits z, let M equal the target logit minus the maximum other logit. The receiver reads this margin. For the full audit, the odd response is half the difference of the positive and negative probe margins. The even response is their mean minus the original margin. An effect common to both directions can reflect disruption.

For the control experiment the engine derives three directions from one question. It measures both signs at up to four positive strengths per site. At each strength g, the reported slope is the central difference of M divided by 2g. It is a local finite difference, not a gradient guarantee. Selection requires a strictly positive new margin, a gain of at least min_gain, and improvement over both the baseline and the opposite sign. Choose the smallest absolute tested strength that qualifies. Break ties by higher gain, earlier depth and then scan order. This finds a feasible setting on a discrete grid. No continuous optimum is claimed.

## Receiver-specific verification

Freeze that one vector before reading the validation outcomes. Apply it without refitting to all cyclic orders of a new question. Each must meet the same margin requirements. Apply it separately to up to four protected questions using the original choice set and order. Require unchanged winners and bound the largest absolute pairwise score change by max_interference. The interference measure is the range of the change vector. The baseline must replay exactly. A different prompt need not share the original tangent plane. Do not extend the original geometric bound to an arbitrary receiver state.

Only a complete pass returns **verified**. A failed test returns **preserve**. No retry, automatic deployment, weight update or chat memory write follows. A selected trial on a rejected report is diagnostic. With no protection prompts the result gives no protection evidence. Choose independent paraphrases and protected questions. String distinctness alone cannot ensure independence. Repeatedly tuning against the same validation prompt makes it development data.

For k choices, s strengths and p protections the upper limit is 2k+2+6s+4(k+p) prompt evaluations. Early rejection costs less. Read report.work for actual expenditure. A report applies only to this model, operating point and explicit labels.

## Terminal and private exports

~~~sh
origami evidence run qwen2.5 "What is 8 plus 2?" --choice 9 --choice 10 --out math.evidence --html math.html
origami evidence verify math.evidence --target 10
origami evidence view math.evidence --html reviewed.html
origami evidence control qwen2.5 "What is 8 plus 2?" --choice 9 --choice 10 --target 10 --verify-on "Add two to eight." --protect "What is three squared?" --html control.html
~~~

Add `--backend hf --device cpu` to a live HF command to force CPU execution. The full audit HTML lets you switch targets after capture and compare native margins against the default 0.05 gain threshold. Use new output paths. The base install opens existing evidence and renders offline HTML without model dependencies. The returned verification level matters even when the command succeeds. CLI failures return nonzero. A trace-only run is available using --trace-only. The evidence directory uses schema origami.evidence/1.1 with UTF-8 JSON, standalone non-pickled NumPy arrays and a SHA-256 manifest. The loader rejects links, extra members, invalid arrays and inconsistent hashes. Keep directories immutable while open. Model output, prompts, token IDs and vectors are sensitive. The HTML includes text and, for full runs, measured activation coordinates. Use trusted local files. Checksums detect accidental changes and cannot certify authorship.

[Equations and implementation](ACTIVATION_AUDIT.md) · [Review policy](SELF_AUDIT.md) · [Compatibility](PORTABLE.md)

## Coverage since v1.0.1

For a causal bundle, `reverse_verified` requires agreement across the entire output vocabulary for the captured opposite read, a fresh negative edit and the next-block transplant. Cancelling the negative edit must reproduce the clean logits. A separate live `replay_audit` uses six additional passes on PyTorch or seven on MLX and two parameter hashes.

`overhead_verified` checks the expected audit counts against the prompt length, backend and protocol. `ledger_verified` also checks the ordered names of completed passes. Seven audit passes involve an intervention, counting cancellation as one pass even though it edits two sites. The MLX projection check shares one trunk. Decision work is separate. Timings are reported with a plausibility check only. No offline file proves elapsed time, provenance or actual hardware execution.

Older schema 1 causal bundles keep their original count checks under the older eight or nine pass schedule. They lack a per-pass ledger and an independent opposite read. Check both flags before using a reverse comparison. A legacy receiver reports `legacy_unchecked_reverse`. A trace or skipped probe supplies neither guarantee. Re-exporting an older capture retains its format. Run a new audit to get new controls.

For a domain claim, separately run [Relational Acceptance Testing](ACCEPTANCE.md). A controller score already includes calibration. Inspect the calibrated winner beside the proposal to isolate the vote. A change from the draft alone cannot identify its cause.
