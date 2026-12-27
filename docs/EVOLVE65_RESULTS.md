# Evolve 6.5 · What survived a change of wording?

[Python API and formulas](EVOLVE65.md) · [Reproduction](../examples/semantics65/README.md)

**The receiver learned useful direction information. It often confused different relationships involving the same people.** Use the trace to investigate disagreements. Keep an independent check between an equivalence judgment and an update to memory.

## Primary comparison

The two frozen models read exactly the same four name assignments for every native method. The three possible judgments were same, reversed and other. Balanced accuracy averages the three recalls. Correct pairs require getting both versions of a genuine relationship right. A reversed sign alone earns no credit.

| Locked packed evaluation | Qwen2.5-0.5B | SmolLM2-360M |
| --- | ---: | ---: |
| Direction sign correct when the relationship is known to match | 100 / 120 | 106 / 120 |
| Both assignments fully correct | 48 / 60 | 45 / 60 |
| Both correct on familiar families, new expressions | 24 / 32 | 24 / 32 |
| Both correct on additional directed relationships | 24 / 28 | 21 / 28 |
| Changed actions mistakenly accepted as same or reversed | 40 / 60 | 52 / 60 |
| Denials mistakenly accepted as same or reversed | 2 / 60 | 6 / 60 |
| Correct across all cases | 174 / 240 | 152 / 240 |
| Three-way balanced accuracy | **75.0%** | **67.2%** |

In the test, “sent a letter to” and “wrote a letter about” share a topic and participants. Only the first describes the transfer. This distinction was considerably harder than identifying a denial. Qwen wrongly labeled 21 of 120 unrelated cases as *same* and another 21 as *reversed*. SmolLM made 29 errors in each direction.

The predeclared targets per model were at least 80% correct direction on related cases, at least 75% complete pairs, at most 10% false links and at least 75% balanced accuracy. Both failed the false-link criterion. SmolLM also missed the accuracy target. A fixed 0.20 margin left 138 correct of 178 accepted for Qwen and 129 of 177 for SmolLM. Margin abstention alone does not resolve the issue.

## Which part helped?

| Receiver | Balanced Q / S | Complete pairs Q / S out of 60 |
| --- | ---: | ---: |
| Signed, receiver-selected comparison | 75.0% / 67.2% | 48 / 45 |
| Same four readings, conventional stacked ridge | 57.5% / 55.6% | 14 / 13 |
| Symmetry-augmented ridge | 70.0% / 66.7% | 41 / 43 |
| Learn direction from mention order and unsigned similarities | 67.2% / 49.4% | 41 / 29 |
| Hidden states only, same projection | 63.9% / 72.2% | 50 / 45 |
| Three response scores only | 56.7% / 51.7% | 29 / 31 |
| CPU lexical features only | 50.6% / 50.6% | 26 / 26 |
| Keep scope, use raw participant order | 52.8% / 45.0% | 28 / 25 |
| Keep scope, randomize direction signs | 53.9% / 48.3% | 16 / 15 |
| Keep scope, deliberately invert the binding | 29.4% / 25.0% | 7 / 7 |

The paired balanced advantage over conventional stacking was +14.58 percentage points, descriptive 95% interval [+7.22, +21.11]. Against augmentation it was +2.78 [−2.50, +8.89]. The hidden-only variant beat the default on SmolLM. The predeclared bar of a three-point lead over the strongest conventional method on each model with a positive lower bound was missed. The sign projection is closely related to ordinary group averaging. These results support measuring role interactions and give no evidence of exclusive access to that signal.

## Independent language check

We evaluated a deterministic 192-row subset of the public PAWS validation split. The input-only heuristic selected two repeated capitalized spans. These strings can denote places or other tokens and need not be the relevant participants. No PAWS labels were used for fitting or selection. This corpus has been used in earlier project work. Only *same* counts as paraphrase. PAWS supplies no gold role-reversal labels.

| Binary result | Qwen | SmolLM |
| --- | ---: | ---: |
| Correct | 101 / 192 | 105 / 192 |
| Correct positives | 78 / 86 | 65 / 86 |
| Correct negatives | 23 / 106 | 40 / 106 |
| Balanced accuracy | 56.2% | 56.7% |
| CPU lexical balanced accuracy | 59.1% | 59.1% |
| Direct yes/no token contrast, one of the four views | 49.8% | 50.0% |

Always answering *different* gets 106 right. The three-way reader did not improve raw accuracy over that simple baseline. This is a transfer stress test on a filtered sample, with a different answer contract from an official benchmark run.

## Follow-up after the false links

We changed one teaching choice. The original lesson used unrelated events from other topics. The new lesson used plausible alternative actions from the same topic, such as offering a house for sale instead of selling it. We swapped one negative per teaching and calibration family. We then scored the two approaches on 16 further hand-authored families, 128 cases. They include some related concepts and remain within the same style of test.

| Follow-up | Qwen original → closer alternatives | SmolLM original → closer alternatives |
| --- | ---: | ---: |
| False links out of 64 | 26 → 16 | 34 → 8 |
| Correct paired assignments out of 32 | 27 → 24 | 22 → 17 |
| Correct decisions out of 128 | 92 → 96 | 74 → 90 |
| Balanced accuracy | 76.0% → 75.0% | 61.5% → 64.6% |

The replacement lowered false links but lost correct pairs. Some gains in plain accuracy came from favoring *other*, which accounts for half the examples. Changing these negatives affected calibration as well as fitting. The example counts and forward budgets matched. Changed wording added 48 padded positions per model to the fit. No method received extra reviews.

## Why the older field problem remains open

In 24 new free-text statements based on six pairs of field values from 6.4, the default receiver got **2 of 24** right on each model. Even if told the underlying attribute matched, both got only 12 direction signs correct. The contrast between two assignments of a pair of attributes differs from the two-person actions in the teaching panel. This was a diagnostic with previous vocabulary, not a replication of the entire ticket test.

With the two old values and two new values **already extracted** and a known one-to-one correspondence, `align_values` matched all six earlier pairs and 21 of 24 fresh contrasts per model. Spelling similarity matched 16 of 24 new pairs. Comparing just the first original endpoint with both new endpoints matched 22 and 21. Total cosine assignment agreed exactly with the signed embedding calculation. These are small exploratory tests under stronger assumptions. Entity binding, extraction and detection of a change in attribute remain separate problems.

## Compute, replication and limits

- Fixed 64 externally labeled teaching cases across 16 families and 24 calibration cases across six other families. Test includes two withheld positive expressions and two negative forms in both participant assignments per family. The 30 families include 14 new reference predicates. Some share concepts with teaching. Labels specify the intended relationship in the fixture, with no formal guarantee of mutual logical entailment.
- The classifier receives text and two supplied names. It does not receive the family, form, gold label, a participant role or a synonym map. Work was offline on MLX. Each active learned native method receives the same 352 fit and 1,824 assessment prompts per model. Qwen used 10,624 fit and 94,896 assessment padded positions. SmolLM used 10,992 and 97,936. No gradients or text generation. CPU and one-view checks are additional lower-access controls.
- Including feature collection, kernel preparation, selection and evaluation, the shared computation plus the selected branch took about 11.2 and 14.0 seconds, with 1.8 and 0.3 seconds for setup in the original fit. Comparator-specific head fits are measured separately. Cost sharing matches the expensive inputs and native computation. Wall time varies. Independent replay and engineering checks are extra research costs.
- Paired intervals resample 30 families together across both models 10,000 times, seed 65014. Name permutations, repeated renderings and models are dependent. Intervals describe this small, designed set. The research harness locks calibration choices and fitted coefficients before test scoring. Reproduction requires identical fitted weights at replay.
- **Batch sensitivity.** The original study packed up to four comparisons together. SmolLM's opposite-role scores sometimes differed in magnitude when surrounding cases changed the padding. The library now defaults to isolating each set of four views. That reduced the largest absolute departure from sign reversal to below 1e−12 on the controlled panel. Each model lost one complete pair under isolation. Default results were **47/60 and 44/60**, balanced accuracy **73.9% and 66.1%**, and 100 and 103 correct on the PAWS subset. Use `isolated=False` for the locked packed evaluation. The mathematically required sign change cannot establish that the sign is semantically correct.

The next useful test is independent evidence of the action itself. Hold the names fixed, change only the action and verify the predicted consequence against a trusted event record. Evaluate that check before allowing an inferred match to update a stored rule.
