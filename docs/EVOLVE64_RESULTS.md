# Evolve 6.4 · When does a change apply?

**The original study passed the diagnosis and fixed-input protection tests. It missed the superiority target.** Qwen and SmolLM each identified 36 of 36 policy revisions, including 12 wording-only revisions. A CPU-only version of the same discovery algorithm did just as well on diagnosis and answered more questions correctly. Replacing the key words with new expressions exposed a much larger limit.

## A diagnosis is different from a correct answer

| Locked primary result | Qwen2.5-0.5B | SmolLM2-360M |
| --- | ---: | ---: |
| Original policy accuracy on 768 fixed cases | 764 | 760 |
| Correct after all policy changes with the original reader alone | 476 | 476 |
| Correct with approved revisions | **678** | **674** |
| Approved actual changes | 19 / 24 | 19 / 24 |
| Wording-only revisions correctly preserved | 12 / 12 | 12 / 12 |
| Required reversals applied | 274 / 384 | 274 / 384 |
| Unnecessary reversals on unchanged cases within the two actual changes | 0 / 1,152 | 0 / 1,152 |
| Previously correct answers lost across unchanged steps | **0 / 1,844** | **0 / 1,840** |
| Of these, losses after a previous policy reversal | 0 / 256 | 0 / 254 |
| Originally correct cases ever lost where no change was required | 0 / 428 | 0 / 428 |

Correctly naming a change did not ensure correct scope. Each model recovered the exact proposed reversal set on only 17 of 24 nontrivial revisions on unseen messages. The check rejected five changes per model. Before approval Qwen proposed 300 correct reversals and 16 false ones. SmolLM proposed 317 correct and 56 false. The check removed all those false reversals and some useful ones. Applying every proposal would have given 684 and 665 correct final answers, respectively. Approval reduced damage more consistently than it increased accuracy.

## What contributed

| Method | Correct diagnoses Q / S, each of 36 | Final Q / S, each of 768 | Stable losses Q / S | Mean fit seconds per 12 streams¹ |
| --- | ---: | ---: | ---: | ---: |
| Default adaptive discovery | 36 / 36 | 678 / 674 | 0 / 0 | 28.3 |
| Same method with random review order | 31 / 30 | 683 / 664 | 0 / 10 | 28.3 |
| Shuffle neighbors at diagnosis only | 24 / 24 | 678 / 674 | 0 / 0 | 39.0 |
| Restrict to one term | 33 / 32 | 484 / 492 | 0 / 0 | 37.9 |
| Dense hidden-state ridge for changes | 35 / 35 | 476 / 465 | 0 / 15 | 41.5 |
| Joint kernel ridge for changes | 36 / 36 | 475 / 487 | 8 / 9 | 41.6 |
| Depth-two Gini tree | 36 / 36 | 672 / 684 | 8 / 4 | 38.0 |
| Lexical discovery with the same model reader | 36 / 36 | 692 / 685 | 0 / 0 | 28.3 |
| CPU text-only version of discovery and reader | 36 / 36 | 697 / 697 | 0 / 0 | 10.8 |
| No updates | — | 476 / 476 | 0 / 0 | 2.1 |

¹ Average of the two measured fitting totals. The CPU method executes on the same inputs twice and yields identical results. It is one comparator. Tree, ridge, one-term and shuffled controls share the adaptive queries. Their timing conservatively includes the entire adaptive branch as an upper bound on query selection. A single passive draw gives a limited estimate of random acquisition.

- **Diagnosis.** The discovery pool repeats the same customer message across contexts. The combined reader found the right group on all 13,824 neighbor links across both runs. Shuffling the neighbors after query selection reduced diagnosis accuracy by a third. It left the proposed changes and final answers intact. Both a rule and an exception use the same reversal operator. These labels aid inspection. They have no separate power to improve an answer when approval is the same.
- **Recovery.** Restricting hypotheses to one term removed most of the gain. A tree learned comparable changes with more interference. The tree uses the same candidate vocabulary, adaptive reviews and checks. It isolates the fitting step. The standalone CPU arm uses words and character features with the same relational search. Its performance undercuts a claim that hidden states were necessary.
- **Paired differences.** Against no update the final advantage was +26.04 percentage points, descriptive paired 95% interval [+16.67, +34.38]. Against the tree the difference was −0.26 [−5.73, +3.91]. Against the CPU implementation it was −2.73 [−6.90, +0.78]. The adaptive review order improved diagnosis over passive by 15.28 points [6.94, 25.00]. Its final answer difference was +0.33 [−1.37, +2.34].
- **Receiver quality.** With unchanged formatting, BANKING77 contributed 334 / 384 final correct answers per model and CLINC150 344 / 384 and 340 / 384. On ordinary fields the defaults reached 496 and 488 of 512. When order mattered, they reached just 182 and 186 of 256. No word-order or domain subgroup constitutes a new independent study.

## Changing the surface

| Same 768 situations, final policy | Qwen | SmolLM |
| --- | ---: | ---: |
| Original wording | 678 | 674 |
| Revised wrapper and field order | 668 | 662 |
| Move fields before the request | 657 | 628 |
| Replace field terms and rephrase relative order | 456 | 462 |
| No edits on those same replacements | 460 | 464 |

The 428 initially correct never-changing cases per model remain instructive. On unseen aliases Qwen lost 24 of them and SmolLM 31. Original-reader drift alone accounts for 20 and 29. The edits themselves introduced four and two more errors. A version pin restores the previous computation. It cannot make that computation invariant to new language.

## Computing budget

All active native paths saw identical native batches, 472 forward examples per stream, with 24 discovery and 16 qualification reviews per revision. That is 5,664 forward examples and 1,440 paired reviews per model for adaptation. Padded token positions totaled 238,328 for Qwen and 249,496 for SmolLM. Scoring another 3,072 prompts per model used 131,200 and 137,312 positions. No generation, gradient steps, extra model search or refits. The primary scorer reran the fit independently for record verification. Its replay is research overhead.

The locked cap was 30 seconds per stream per arm after model load. Timings include source fit, review callbacks with local tables, feature extraction, rejected trials and qualification. Human review time would be additional. The entire shared fit with all controls was 119.2 and 123.1 seconds, including model initialization at 2.2 and 5.4 seconds. Scoring the adaptive branch using shared views of the held-out batch cost another 11.1 and 12.6 seconds. These are matched expensive operations and a common ceiling. Standalone CPU time and elapsed time differ. Identical FLOPs across methods or hardware are not implied.

The study ran offline using MLX 0.32.5, mlx-lm 0.32.2, Transformers 5.27.1 and NumPy 2.5.5. The checkpoint revisions begin with `060db6499f32` and `f8027fd0eaee`. Model-level results are linked observations on the same streams. Earlier Evolve studies also used these corpora.
## A targeted fix for direction, tested separately

The default search ranks short terms first at the same level of stability. In six of 24 actual changes, unrelated frequent words crowded the decisive adjacent terms out of the 32 slots. The fallback fit some of the observed examples yet failed to generalize. A diagnosis can look perfect even here.

After seeing this failure, we locked a **second test** on six other intent pairs with interchangeable word order. It has 816 further fit/check messages, 96 further held-out messages, no repeated messages across studies, the same policy generator and the same corpora. This is a targeted follow-up. It does not change the primary result. Use `feature_order="mixed"` to interleave single words and adjacent pairs at the same 32-term limit. The original setting remains available as `"short"`.

| Six directional streams | Final Q / 384 | Final S / 384 | Required flips Q / S, each of 192 | Stable losses Q / S |
| --- | ---: | ---: | ---: | ---: |
| Original selector | 248 | 252 | 18 / 15 | 8 / 5 |
| Original selector on the mixed selector's exact queries | 242 | 246 | 35 / 19 | 25 / 9 |
| **Mixed selector** | **376** | **380** | **192 / 192** | **0 / 0** |
| Depth-two tree with same mixed vocabulary and queries | 368 | 380 | 184 / 192 | 0 / 0 |
| Mixed search with CPU-only reader | 374 | 374 | 192 / 192 | 0 / 0 |
| No update | 240 | 244 | 0 / 0 | 0 / 0 |

Both mixed model runs identified 18 of 18 changes and approved all 12 nontrivial ones. No losses on 940 and 952 stable correct transitions, including 160 per model following an earlier reversal. The entire difference from the original selector persisted when both saw the same query answers. Across the six streams the advantage over the original was +33.33 percentage points [30.73, 35.94]. Relative to the matched tree it was +1.04 [0.00, 3.12]. These are paired descriptive intervals on six designed units.

**The main effect is vocabulary coverage.** On the canonical inputs the mixed model runs and the CPU implementation all recovered every required reversal and avoided all false ones. Their remaining errors were exactly the original readers' errors. The CPU reader started at 374. Qwen started at 376 and SmolLM at 380. Hidden representations earned no extra credit for finding these particular changes.

Each native arm used 2,832 fit examples with 127,016 and 133,208 padded positions and 720 paired reviews. Mixed fits took 14.9 and 15.2 seconds across the six streams. Original fits took 16.9 and 17.4 seconds. The CPU-only comparator took 5.7 and 5.9 seconds. These are measured branch costs excluding model load, with shared feature costs charged in full.

The mixed arm still recovered the exact net scope on all 384 cases after moving the fields. Reader errors left it with 361 and 366 correct. On fresh aliases it fell to 241 and 229, exactly the no-update scores. **The next useful test is to pair unfamiliar expressions across a policy change, then withhold entire expression families.** Check whether a newly inferred match survives swapping the order of the participants. Preserve the old response when both interpretations remain plausible.
## What the study can establish

A support request can travel through four contexts. In this study, a **rule** reverses the answer in all four contexts for four of 16 requests. An **exception** reverses two contexts for eight requests. A **wording change** reverses none. In both change conditions, exactly 16 of the 64 answers move. Even a reviewer who counts *all* the reversals cannot use that count alone to separate rule from exception.

For any predicted reversal, take its three nearest other requests. Measure the fraction of these neighbors predicted to stay unchanged. Average over reversals. With correct group recovery and exact change sets the statistic is 0 for the broad rule and 2/3 for the exception. The application supplies neither the groups nor the relevant factors. The statistic is a property of this arrangement. A different choice of what counts as context could change the diagnosis.

### Public language, controlled policies

- Use six pairs of BANKING77 intents and six pairs of CLINC150 intents. The original messages and base labels come from the datasets. The policies, field values, arrangement changes and A/B decision task are experimental constructions. These scores are specific to that test.
- Use all six orders of wording, rule and exception once per domain. Each stream starts with 40 labeled messages. Each revision uses 16 fresh messages in four contexts for discovery and 16 further independent checks. The 1,632 distinct training and check messages exclude all 192 held-out messages. The 768 canonical cases per model are 192 messages × 4 contexts. Repeated versions and formats reuse those cases.
- Shuffle the order of six binary fields and the assignment of field names and active values across streams. Two stable factors determine the rule. A different stable factor and a varying context factor determine the exception. Four streams depend on the order of words in a field. Repeated payloads and explicit fields make group discovery easier than in unconstrained conversation. Checks deliberately include close alternatives and changed cases.
- Show the learner paired strings and a limited old/new label callback. Freeze discovery before opening independent checks. Replay every stream and compare complete review records including probe order, reviewer digest, nearest neighbors, predicted support and decisions. Use a separate standard-library recount for held-out outcomes. The in-process reviewer has the labels and the correspondence is provided. There is no autonomous source of truth.
- Primary endpoint uses the same original rendering across all versions. An old loss occurs when a previously correct answer becomes wrong on the same input across a step with unchanged truth. Also count cases ever damaged among all originally correct cases that never require a policy change. Evaluate format transfer separately so base-reader drift is visible.
- The budget and decision criteria were fixed after synthetic development. Strong success required at least 90% diagnosis accuracy, at least three percentage points over the best learned comparator for both diagnosis and final answers on **each** model, and zero unchanged losses. Abstentions count as missed diagnoses. No tuning or retries based on test scores. Equal scores are ties.
- Use 10,000 paired bootstrap resamples of the 12 streams, seed 64107. Report percentile intervals in percentage points. The two model runs stay together. Intervals describe these designed streams. They cannot establish performance on other policy families or rare exceptions. Selecting the strongest comparator after scoring adds uncertainty beyond such intervals.

## Where the guarantee ends

A regression test constructs two reviewers. One reports no change. The other reverses one previously unreviewed case. Both supply exactly the same 24 discovery answers, so an adaptive learner taking the same actions cannot distinguish them. A separate check can reveal the missed change. If it also misses, the evidence stays ambiguous. With no assumptions on the allowed changes, a zero-error certificate needs coverage of every possible exception or another source of evidence.

The search favors scopes of at least one eighth of the discovery pool. A new policy can fall outside the rule vocabulary. Even a perfectly identified policy may be vetoed if the old receiver was too weak. Do not turn off the check simply to increase the number of commits.

[Reproduction commands](../examples/boundary64/README.md) · [Read the algorithm](EVOLVE64.md) · [Regression tests](../tests/test_boundary64.py)
