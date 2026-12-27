# NEXUS evidence · one SmolLM3 across six lessons

**It learned some short responses and forgot others. Explicit inheritance did not reliably help.** Keep the learned model experimental. [How the learner works](NEXUS.md) · [Reproduction](../examples/nexus/README.md).

## What actually came out of the model?

The primary forward run was chosen before scoring. We asked each checkpoint the same 192 questions with no action list, lesson identifier or examples in the prompt. Each cell counts exact first-line completions out of 32. The base also received a separate four-shot test with task-specific demonstrations. Two additional guards checked 16 copies and 16 sums. All live runs used greedy decoding, at most nine generated tokens and a stop at newline or EOS. A missing stop failed.

| State after lesson | Pickup | SST-2 | Correction | Python | MRPC | Handoff | Total | Copy + sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | 27 | 0 | 1 | 0 | 0 | 28 | 32 |
| Pickup | 16 | 27 | 8 | 6 | 0 | 0 | 57 | 32 |
| Sentiment, rejected | 16 | 27 | 8 | 6 | 0 | 0 | 57 | 32 |
| Correct a recipient | 29 | 28 | 4 | 12 | 0 | 0 | 73 | 32 |
| Python conditional | 29 | 27 | 4 | 7 | 0 | 0 | 67 | 32 |
| Duplicate question | 29 | 27 | 4 | 8 | 15 | 0 | 83 | 32 |
| Handoff | 16 | 26 | 6 | 6 | 16 | 2 | 72 | 27 |
| Projected AdamW | 16 | 26 | 9 | 11 | 20 | 0 | 82 | 32 |
| Four-shot base | 32 | 29 | 12 | 19 | 16 | 32 | 140 | 32 |

- Five lessons were accepted. The forward model gained 45 and lost one relative to the base. It ended up ahead on five of six skills. It retained 42 of 43 newly correct rows measured immediately after their own lesson. That metric misses later gains that disappeared again. Pickup fell from 29 to 16 at the final step. Python actually fell from 12 to 7 during its own lesson.
- Correct on both sides of a pair was much harder. Forward NEXUS scored **13/96**, base 11, projected AdamW 16 and four-shot 54. The final forward model got zero complete pairs on all four synthetic tasks. A valid-looking action can be a shortcut.
- Reverse order finished at 88/192 with 19 complete pairs, lost 14 of 67 newly acquired rows and kept only 10/32 copy and sum answers. Reverse projected AdamW scored 93/192 with 27 pairs and 32/32 guards. Both the order and seed changed. This stress test cannot separate their effects.
- On the additional restricted ARC-Easy, ARC-Challenge and COPA panel, forward NEXUS went from 84/96 to 82, losing four and gaining two. Five previously correct answers were lost at least once. Reverse lost nine and gained one. These are letter choices, not free generation.
- The ordinary export gate rejected the forward learner. An explicitly marked research export replayed all 192 responses and 32 auxiliary answers identically. Stock MLX-LM also matched 24 sampled answers in an independent, unbatched process.

A separate packaging test exposed an overly permissive acceptance rule. A tiny two-lesson demo gained eight answers with no gross loss but learned zero complete pairs on one lesson. The original gate allowed export. We tightened the **library** gate to require at least one added complete pair per lesson or a perfect final pair score, and to protect base answers starting on each lesson's own step. This post-study change affects future deployment checks only. The flagship was already blocked under the original rule. No training decisions or scores were changed.

## Does learning history earn its keep?

The forward winner used projected AdamW three times and zero-history ridge twice. It kept the current weights, rehearsal and policy history. No selected step needed the explicit historical displacement. The comparison below isolates that mechanism within matched candidate menus.

**Cached strict scores** require every canonical token, including the leading space and a newline. They use causal prefixes and full-vocabulary argmax. They are distinct from free generation. Forward NEXUS scored 71 here versus 72 live, base 26 versus 28. The sampled compact and full-width argmax checks agreed on 192 token positions. That spot check did not certify equivalence.

| Strategy | Forward / 192 | Reverse / 192 | Development seconds forward / reverse |
|---|---:|---:|---:|
| Integrated NEXUS | 71 | 88 | 7.7 / 10.6 |
| Adaptive, historical fits + optimizer | 82 | 90 | 5.4 / 7.4 |
| Same menu, history coefficients zero | 71 | 89 | 5.5 / 6.8 |
| Same menu, shuffled history targets | 88 | 95 | 5.7 / 7.3 |
| Omit paired fit differences | 73 | 98 | 5.5 / 7.1 |
| Fixed menu | 82 | 90 | 5.7 / 7.2 |
| Historical ridge only | 99 | 81 | 4.2 / 5.5 |
| Current ridge only | 84 | 88 | 4.4 / 5.6 |
| Sequential AdamW | 60 | 57 | 7.4 / 7.9 |
| AdamW with replay | 53 | 57 | 8.3 / 9.0 |
| Projected AdamW with repair | 82 | 90 | 9.3 / 10.4 |
| Joint ridge from base | 56 | 61 | 5.7 / 6.9 |
| Latest lesson from base | 56 | 61 | 2.7 / 2.9 |

We required a five-point advantage over both zero and shuffled history in both orders, a positive lower paired bound and no extra protective losses. Against zero, adaptive gained 5.73 and 0.52 percentage points. The two-order mean was +3.13 points, with an exploratory paired bootstrap interval of −2.08 to +10.42 and exact two-sided sign-flip p = .688. Against shuffled it lost 3.13 and 2.60 points, interval −5.47 to −0.52 and p = .125. Six task means, some related, make these intervals fragile. The orders reuse the same examples. Neither compounding nor a general advantage is established.

## What happened to the pickup skill?

After seeing the failure we inspected the difference between the `book` and `drop` logits. On each matched pair, changing the request moved the logit difference the right way in all 16 cases. The average half-distance was 3.84 logits while the median absolute midpoint was 7.0. Both prompts could land on the same side of the decision. Stage five had a 4.35 half-distance and a 2.0 median offset. These are paired readout diagnostics using known alternatives.

We froze a separate rank-one intervention on the same projection and tried six new wording families. Restore the old pair midpoint, center at zero, reverse the old shift or restore the previous full decision-axis response. Only original teaching data entered the fit. On 48 new pickup pairs, the stage-six model, history midpoint, full restoration and zero centering all got 20 pairs. Reversing the shift got 18. None solved a new handoff pair or even a single complete handoff response. Preservation of handoff was untestable on that floor. This follow-up offers no evidence to ship the correction.

## Audit scope and cost

The original SmolLM3-3B revision `a07cc9a0` used 22,544,384 editable BF16 entries in layer 35 on a 64 GB Apple Silicon Mac. Each lesson had 48 trusted teaching rows, 16 development rows and 32 evaluation rows. Four synthetic tasks held out a wording template. SST-2 and MRPC used balanced train and validation slices paired by opposite label, without claiming a causal minimal pair. The protection panel had 12 calibration and 32 test rows per dataset. Public sources had appeared in earlier research. No claim about pretraining contamination, long-form reasoning or general-purpose benchmark accuracy follows.

Two predeclared orders used seeds 73 and 42. Cached inputs were computed together before training, including future prompts. Each update could access only its current and earlier lesson rows and the calibration controls. Earlier development rows served as repair constraints. All 26 histories were locked before test scoring. Integrated NEXUS got five proposals per lesson. The other methods got three. Each had three decision points. The strongest conventional comparator got the same repair mechanism. The wall costs differ. The study took 201.4 seconds through cached evaluation with 13.03 GB peak MLX allocation, including 3,240 AdamW steps and 936 primary ridge solves. Live inference and independent audits were additional. Forward inference used 6,625 processed token positions versus 29,417 for four-shot across all 224 queries including guards and batched tails. These facts do not establish equal compute or deployment efficiency.
