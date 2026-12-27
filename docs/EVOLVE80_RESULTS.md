# Evolve 8.0 · What did the extra evidence buy?

**Decision: opt-in research alpha.** Use the policy as a way to measure the value of an observation on verified failures. Keep a simple retry and a greedy policy as comparators. The experiment did not establish a universal advantage for planning ahead.

[API](EVOLVE80.md) · [Reproduction](../examples/diagnosis80/README.md) · [Earlier component attribution](EVOLVE79_RESULTS.md)

## What the experiment measures

A trusted check declares the original response correct, incorrect or unresolved. Only a confirmed failure permits diagnosis. The controller has up to two additional observation slots and one checked candidate. If the candidate fails, the caller gets a deferral and the case remains unsolved. The checker keeps the gold answer private. A check that rejects an answer already provides information. Every retry method gets that same signal.

The controller learned from historical outcomes. The decoder weights stayed frozen. The controlled study also fit small, independently checked preference skills for newly enrolled accounts. Nothing changed permanently inside either base model.

### Controlled relationships

We crossed 192 fresh prompts from 16 wording families with 32 newly enrolled fictional users. Each account has three independently addressable preferences. They can coincide by accident. To earn credit a repair must reproduce the correct relationship or pair **and** value, including the correct decision to preserve or defer where appropriate. There are 6,144 requests per run. They share prompts and accounts.

| Model and backend | Originally correct | Failures | Diagnostic repairs | Verified total | One of the allowed repairs could work |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B MLX | 3,540 | 2,604 | 1,487 | 5,027 (81.82%) | 1,754 |
| SmolLM2-360M MLX | 3,910 | 2,234 | 1,213 | 5,123 (83.38%) | 1,497 |
| Qwen PyTorch MPS | 3,610 | 2,534 | 1,238 | 4,848 (78.91%) | 1,709 |
| SmolLM PyTorch MPS | 3,879 | 2,265 | 1,160 | 5,039 (82.01%) | 1,400 |

The final column uses the answer key to select the best repair for each item. It measures headroom only. Backend repetitions share data and independently fitted assets. The MLX runs were primary.

### Attribution

Every cell below counts recovered failures. A zero-observation policy can still change the selector, use approved skills and pay for a final retry. A simple rule uses primary readings for the contrast selector and switches only weak components. A second heuristic switches the whole readout if either component is weak. The initial-only rule relaxes the optional text veto and retries the initial selector using approved primary reads.

| Method | Qwen MLX | SmolLM MLX | Qwen MPS | SmolLM MPS |
|---|---:|---:|---:|---:|
| Preserve all failures | 0 | 0 | 0 | 0 |
| Learned, no diagnostic probes | 1,433 | 1,071 | 1,222 | 1,004 |
| Initial only | **1,604** | 579 | **1,590** | 505 |
| Contrast only | 1,359 | 724 | 1,267 | 695 |
| Switch whole readout | 1,400 | 1,117 | 1,306 | 1,076 |
| Switch weak component | 1,410 | 1,164 | 1,315 | 1,128 |
| Development-selected fixed probes | 1,484 | **1,243** | 1,113 | 1,203 |
| Greedy probe selection | 1,487 | 1,213 | 1,238 | **1,241** |
| Adaptive planning | 1,487 | 1,213 | 1,238 | 1,160 |
| Adaptive with shuffled probe codes | 975 | 747 | 840 | 690 |

**What changed?** Compared with a learned no-probe retry, adaptive Qwen gained 54 fixes and lost zero previous fixes. SmolLM gained 145 and lost three. As percentage points of failed requests, the changes were +2.07 (95% interval +1.38 to +2.94) and +6.36 (+4.82 to +8.17). Only SmolLM cleared the prespecified five-point usefulness threshold on the point estimate. The best development rival on MLX was greedy. The paired differences against it were zero on both models. The simple Qwen initial-only strategy was especially strong on the new cohort. Selecting it after seeing the test would give an optimistic estimate.

**Why check the evidence?** On the same Qwen question, two accounts needed opposite choices of lesson readout. See [the example](EVOLVE80.md). A post-scoring check randomly reassigned whole action paths across confirmed failures within each initial context. It preserved the number of probes of each type and the number of each proposed repair. Across 2,000 reassignments the median recovered counts were 1,391 and 1,055 on MLX, below the correctly matched 1,487 and 1,213. This checks the value of matching evidence to the request. It cannot distinguish sophisticated planning from a good one-step rule. Some requests still had identical context and all six probe codes yet disjoint successful repairs. No deterministic choice from those codes alone can solve both.

### Actual work and preservation

| MLX arm | Qwen slots | Qwen total read pairs | SmolLM slots | SmolLM total read pairs |
|---|---:|---:|---:|---:|
| Learned, no probes | 0 | 3,238 | 0 | 2,743 |
| Fixed | 5,080 | 5,448 | 4,340 | 4,349 |
| Greedy | 1,040 | 3,406 | 1,526 | 3,549 |
| Adaptive | 1,040 | 3,406 | 1,431 | 3,549 |
| Initial only | 0 | 3,444 | 0 | 2,571 |

A diagnostic slot is an attempted inspection, including an unavailable slot. Total read pairs count distinct available paired readouts in diagnosis plus the chosen retry per failed request, with within-request reuse. The initial guarded answer and comparison selector are additional work. Adaptive used zero, one and two slots on 1,582 / 1,004 / 18 Qwen failures and 1,040 / 957 / 237 SmolLM failures. Fewer slots can leave total native reads unchanged. The matched cap does not imply equal elapsed time.

On the primary runs the checks rejected 975 Qwen and 907 SmolLM trial answers. Diagnosis made no proposal on another 142 and 114 failures. The verifier preserved every already-correct response by construction. Blindly applying the proposed changes to correct requests could have broken 32 Qwen and 372 SmolLM successes. The checker matters.

We replayed one rotating user per new prompt in a clean process on each backend, with real model calls made only along the requested path. All **768/768** calls agreed with replay on the original response, selected action, ordered probes, checks and returned answer. Old approved readers produced the same two-read records before and after on 144 Qwen and 128 SmolLM account-skill combinations per backend. Original decoder outputs on the 192 prompts also matched exactly. These are finite regression tests on a frozen model. They give no bound on untested abilities or repeated weight updates.

| Stage on the study Mac | Qwen MLX | SmolLM MLX | Qwen MPS | SmolLM MPS |
|---|---:|---:|---:|---:|
| Setup, including loading | 11.06 s | 1.66 s | 40.70 s | 5.97 s |
| New skill enrollment including retries | 4.69 s | 3.35 s | 7.94 s | 7.86 s |
| Full probe table and both selectors | 5.19 s | 5.96 s | 16.72 s | 18.09 s |
| Full acquisition including restoration, padded positions | 59,458 | 54,944 | 59,458 | 51,522 |
| History replay, development tuning and freezing | 1.27 s | 1.34 s | 1.14 s | 1.32 s |
| 192 direct requests after setup | 3.89 s | 4.93 s | 11.99 s | 14.47 s |
| Direct request tokens | 12,099 | 13,994 | 11,738 | 14,145 |

These are single runs on an M4 Max, including warm-cache variation. Historical 7.9 assets are reused. The offline lab factors repeated selectors across accounts and repeated preference reads across prompts. Replaying 6,144 combinations is cheaper than running each from scratch. The timing comparison provides no general speed guarantee.

## External stress test · BANKING77

The experiment used all 3,080 official test messages across 77 intents. Normalized training duplicates and test overlaps were removed. Stratification with seed 8001 yielded 4,972 readout-fit examples, 2,987 policy examples and 2,033 development examples. An initial ridge classifier reads native decoder features. A trusted rejection eliminates its top class. The cheapest retry is the next highest class. Four other available sources are a reframed model pass, semantic neighbors, word features and character features. Only requested scores may contribute to a repair. The policy sees a confidence bin and whether each consulted source votes for the original, runner-up or another intent.

| MLX | Qwen | SmolLM |
|---|---:|---:|
| Initial classifier correct | 2,665 | 2,652 |
| Initial failures | 415 | 428 |
| Runner-up fixes | **219** | 230 |
| Fixed schedule fixes | 204 | 233 |
| Greedy fixes | 205 | 234 |
| Best static blend selected on development | 207 | 222 |
| Adaptive fixes | 193 | **238** |
| Adaptive with shuffled observations | 196 | 225 |
| Four-source blend outside budget | 228 | 241 |
| Verified adaptive total | 2,858 (92.79%) | 2,890 (93.83%) |

The Qwen policy traded 50 runner-up fixes for 24 new fixes. SmolLM traded 13 for 21. The difference in failure recovery versus runner-up was −6.27 points (95% interval −11.02 to −1.63) and +1.87 (−0.68 to +4.59). Against the development-selected static blend the intervals were −7.35 to +0.30 and −0.42 to +7.99. There is no supported general advantage here. A post-hoc within-context path permutation recovered medians of 207 and 232. If an independent checker is unavailable these scores do not apply. This is a supervised frozen-representation retry study on a previously used dataset, not a single-pass leaderboard score.

Qwen requested 415 neighbor searches, 106 word views, 112 character views and 69 reframed passes. SmolLM requested 221 neighbor searches and 105 word views. Full offline acquisition covered all 13,072 messages so that alternatives could share the same measured results. Qwen used 230,081 tokens in 23.07 s for original views and 413,089 in 35.97 s for reframed views. SmolLM used 256,243 in 24.46 s and 439,251 in 36.66 s. Shared CPU readout fitting and scoring took 5.63 s, then selection took 0.25 and 0.24 s. The deployment counts are replay estimates.

## Study design and limits

- History used 432 earlier prompts and 48 accounts for fitting, with 144 separate prompts for development. Prior panels are retrospective. The new family panel shares its author and schema with earlier work. No evaluation answers entered the diagnostic inputs. An exact record or dataset checker simulated reliable feedback.
- Two selectors and approved skills define eight possible actions. A repair may relax an optional syntax veto, never an access check. Each component uses its primary or alternate pair. Both native readings must agree with an absolute logit gap of at least one. The initial context records arity, selector agreement and guarded response status. The six possible probe codes correspond to the two views of up to three distinct roles. The code reveals missing, insufficient or consistent evidence. The request ID and token value are excluded.
- All nonempty fixed subsets up to size two were considered. Greedy and adaptive fit on the same verified failures over support floors 1 and 5 and prices 0, 0.01 and 0.04. Development maximized verified fixes less 0.01 per slot, then preferred less work and stable grid order. The initial training and evaluation design preceded grading. Separate policies were frozen for each task, model and backend. No test-time refit occurred.
- Intervals use 10,000 paired bootstrap resamples of 16 wording families conditional on these users, or 77 intents, seed 8010. The design required a positive lower bound against the selected rival on both primary models. That criterion failed. The post-hoc path control used seed 8071. Repeated users, shared readouts and small family counts limit extrapolation.
- The highest-value follow-up is a separately checked task where the first observation identifies which second source matters and the correct action genuinely depends on both. Compare against greedy selection and trying the runner-up. Require that the extra gain covers the cost of getting independent feedback.
