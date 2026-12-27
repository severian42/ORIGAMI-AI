# Evolve 6.9 · Who computed the answer?

[Mechanism and API](EVOLVE69.md) · [Reproduction](../examples/transport69/README.md) · [6.8 baseline](EVOLVE68_RESULTS.md)

**The frozen decoder used two internally supplied symbols together. Visible tokens did at least as well.** The internal route fell short of both predeclared capability gates. This feature is useful for experiments that require controlling the location or representation of information. For known arithmetic, use a calculator.

## A falsifiable task

In 6.8, reading the sign of one learned scalar approximately matched the model's final answers. Here the same two source decisions must lead to two different answers when only the requested operation changes. One unknown request comes from each of two separately taught skills. The source reader never sees the operation. We assign the first class of each skill a cost of 1 and the other 3. This is a synthetic policy imposed on real requests. It carries no claim about the value of a particular customer or request.

| Hidden inputs | Requested sum | Requested product |
| --- | ---: | ---: |
| 1 and 1 | 2 | 1 |
| 1 and 3 | 4 | 3 |
| 3 and 1 | 4 | 3 |
| 3 and 3 | 6 | 9 |

An operation-blind readout returning the same answer cannot pass both questions on any row. A small program with access to the operation can. The prediction route sees the operator and two blank token IDs, learns translations from isolated code examples, and writes only at the two operand positions. No function computes a sum or product inside the adapter. All scores use the exact decoded first token with unrestricted vocabulary. The principal metric requires **both** answers correct.

## End-to-end results

Native MLX, Qwen2.5-0.5B and SmolLM2-360M base models. Every cell below counts complete answers out of 1,536 paired opportunities per model. Each route receives identical source predictions except the explicitly labeled alternatives. All nine decoder routes were run on the full requests, without caching the four-cell table.

| Route | Qwen | SmolLM |
| --- | ---: | ---: |
| **Two internal writes with residual correction** | **1,204 (78.4%)** | **923 (60.1%)** |
| Explicit tokens, same source decisions | 1,295 (84.3%) | 923 (60.1%) |
| Two writes, second direction fit independently, matched lengths | 1,295 | 923 |
| One write before block 2 | 88 | 923 |
| Two writes, half cap at each | 88 | 844 |
| Reversed symbols | 516 | 341 |
| Blank / shuffled coordinates / two late writes, each | 0 | 0 |
| Same source decisions plus exact arithmetic | 1,385 (90.2%) | 1,342 (87.4%) |
| Source control sign plus arithmetic | 1,390 | 1,377 |
| Direct joint ridge on the same input features plus arithmetic | 1,428 (93.0%) | 1,428 (93.0%) |
| Frozen source decisions plus arithmetic | 496 | 500 |

Qwen lost 91 pairs and gained zero against text, a difference of −5.92 percentage points (paired 95% interval −6.12 to −5.73). SmolLM's paired results were identical. The independently fitted second direction tied the visible route on the pair metric. Earlier layers mattered. Qwen depended on the larger total displacement allowance. Two half-sized writes failed just as often as one. SmolLM needed only one write on these questions. Reversing both symbols preserves some answers because the operators commute. These results do not isolate an advantage of iterative residual correction.

The gold-input criterion required at least 90% complete cells, the end-to-end criterion at least 75%, plus a gain over shuffled and late controls exceeding ten points. Qwen passed the latter two, SmolLM only the negative controls. Neither demonstrated the preset three-point advantage at no higher cost over both visible and fixed controls.

## Where it failed

We separately ran every combination of **correct** symbols. This removes classification errors from the measurement. These are tiny structural checks, with no independent sample size beyond the listed cells.

| Receiver test | Qwen internal / text | SmolLM internal / text |
| --- | ---: | ---: |
| Both operations, four unseen formats | 14 / 15 of 16 | 11 / 11 of 16 |
| Operator comes after both inputs | 4 / 4 of 4 | 4 / 4 of 4 |
| Three inputs, sums, two formats | 16 / 16 of 16 | 10 / 10 of 16 |
| First or second color, eight single questions | 2 / 2 of 8 | 2 / 1 of 8 |

The strongest control uses an identical prefix containing both slots. Only a later question about their sum or product varies. Both models got all eight individual outputs right with the internal route. This demonstrates composition with an existing operation in a tightly specified context. The operation and code mapping are developer-supplied. The model did not independently discover arithmetic. Its own low baseline on color selection limits what that control tells us about the transport.

On the primary cells the final hidden vectors from explicit and internal inputs had mean cosine similarity 0.9963 and 0.9995. The failed color task also showed high similarity. Cosine similarity alone cannot certify that the receiver will answer correctly. Every primary course answer agreed with the separate census indexed by its recovered symbols. All primary internal census decisions repeated in singleton layout. One Qwen color output changed with batching.

## Retention belongs to the source learner

The four-lesson source reader uses 6.8's joint fit and pinned old checks. No transport prompt is used to train it. It reads real BANKING77 or CLINC150 language, then the same model runs again to compose the decisions.

| Source metric | Qwen | SmolLM |
| --- | ---: | ---: |
| Held-out classifications before → after, out of 1,024 | 458 → 965 | 420 → 949 |
| Accepted lessons out of 64 | 63 | 62 |
| Previously correct checks lost upon promotion | 0 | 0 |
| Earlier held-out answers ever lost | 24/753 | 23/739 |
| Still lost at final stage | 21 | 21 |
| Improved every lesson with no old losses | 6/16 | 3/16 |

The old-loss denominator includes answers correct immediately after teaching each of the first three skills. Passing the finite guard did not prevent all forgetting. Reversible transport changed no stored source weights. This study does not establish better retention than 6.8 or broad knowledge reorganization.

## Format selection after seeing the results

We added an optional selector and replayed the four saved first-group forward checkpoints. On each it rejected the unreliable arithmetic wording, accepted the postfix wording after checking all four input pairs per operation, and declined both color prompts. With that check enabled, the two Qwen courses solved 163/192 switched pairs and SmolLM 161/192. The source decisions were identical across operators in every replay. These are repeated cases after inspection and the verifier explicitly knew the four-cell table. They demonstrate failure handling only. They do not replace the primary scores.

## Design and costs

- **Development.** Direct access to the intended inputs revealed weak behavior on Boolean and lookup prompts. Arithmetic provided a working positive control. The four development arithmetic formats were used to choose a small transport and the stronger single site. Both models got 32/32 individual arithmetic outputs internally and with text. None of the four test phrasings were used to fit the translation. The plus and multiplication operations themselves were familiar.
- **Data.** Eight groups, four per dataset, with two opposite lesson orders nested in each. Four lessons per group. Each has 12 paired teaching examples, four paired checks and eight pairs from the dataset test split. The complete data build including two development groups contains 1,920 distinct normalized questions. It excludes 6.7 and 6.8 panel texts. Class identities and domains may recur from prior studies. New combinations and phrasing are the target. These are custom tasks, not public leaderboard scores.
- **Evaluation.** Three adjacent lesson combinations per order, eight paired positions, all four assignments, two questions per assignment. Teaching precedes access to held-out questions. Repeated questions and orders are dependent. Bootstrap intervals resample four groups within each dataset, nesting both orders, 10,000 draws with seed 6907. They describe course variability conditional on the four fixed templates, not uncertainty across arbitrary language. Narrow intervals can reflect a single repeated failed format.
- **Access.** Primary and visible routes use the same trained source, same operator and same number of padded token positions. Only the internal route needs code offsets. All nine routes run one decoder pass per batch, 32 prompts per batch, rotated run order. The program controls have privileged knowledge of the arithmetic rule and skip the second model call. Direct ridge uses the same hidden features and all teaching data with no guard. It is a separate system comparison.
- **Time.** Qwen / SmolLM model loads were 1.70 / 0.34 seconds on a warm local machine. Initial checks took 0.05 / 0.05 seconds. Over 16 courses per model, source training including rejected trials took 5.18 / 5.33 seconds. Independent all-stage source audit took 2.25 / 2.31. Final source reads took 1.84 / 1.97 seconds. Two-site calibration took about 15 ms per model. For the 3,072 second-pass prompts, internal reads took 2.77 / 2.55 seconds versus 2.67 / 2.43 with explicit text. Direct ridge fitting and evaluation took 4.57 / 4.92 seconds total before arithmetic. These are local batched timings with shared computation, not identical FLOPs or deployment latency. Full locked comparison including controls and diagnostics took 83 seconds.
- **Scope.** The native model sees the role of the operation through its own prompt. It receives only two discrete input values from the trained reader. A developer can trivially implement a faster exact executor when the rule is known. For the next substantive test, use a task where the receiver has useful knowledge that the caller cannot already express as a short function.
