# Does practice make the next skill easier?

**A useful previous adapter transferred. The teaching policy missed its target.** An earlier model can be a helpful starting point even if the learner has no idea which strategy to use next. [Reproduction commands](../examples/operations50/README.md) · [API](UNIFIED50.md).

## What was locked

Two local MLX models, Qwen2.5-0.5B (`060db649`) and SmolLM2-360M (`f8027fd0`), each with training seeds 42 and 73. M4 Max, 64 GB, MLX 0.32.5, mlx-lm 0.32.2. We piloted the first two skills on alternate prompts and increased training from 10 to 16 steps per round before scoring. The sealed runs used rank 8, depth 4, batch 8, three rounds, learning rate 0.001 and eight generation tokens. All 32 decisions were locked within their respective eight-skill run before scoring that run. A later verification pass replayed the records from the saved text using a separate implementation of dispatch effects.

1. Teach action syntax, selecting the customer and conditional booking. Freeze the best teaching rule from those development curves for each model and seed.
2. Measure later corrections, ambiguity, sequence, conditional composition and handoff. Each skill has 6 teaching, 6 practice, 4 development and 8 test **pairs**. The held-out requests use a separate set of customer letters and different wording. Development varies entities but shares training phrasing. Synthetic templates, one source, fixed skill order. A letter may recur within one split. Each of 128 final requests is repeated in four training runs.
3. Score a pair only when both requests succeed. The simulator requires the complete authorized write set, including correct customers, or the correct non-action. Two independent writes commute. We did not test order-dependent transactions or execute real tools.
4. Require history to beat reset and the frozen choice by at least five percentage points on complete pairs, point gains in both models, a positive lower paired interval across five stages and no previously correct routed losses. Charge the shared comparison. A claim of greater efficiency would additionally require matching total cost on fresh tasks.

## Primary results on the five later skills

| Method | Requests / 320 | Complete pairs / 160 | Missing stop or answer | Invalid response | Valid but wrong write |
|---|---:|---:|---:|---:|---:|
| Base, no prompt examples | 0 | 0 | 126 | 194 | 0 |
| Four examples | 190 | 62 | 0 | 68 | 18 |
| Frozen ridge receiver | 96 | 0 | 0 | 0 | 144 |
| Supervised | 155 | 45 | 3 | 104 | 4 |
| Uncertainty selection | 165 | 52 | 6 | 92 | 6 |
| Fresh recursive, reset policy | 154 | 44 | 3 | 104 | 11 |
| Contrast training | 161 | 41 | 4 | 83 | 13 |
| Same verified archive from round one | 173 | 59 | 5 | 93 | 5 |
| History-selected training | 153 | 41 | 4 | 101 | 13 |
| Choice frozen after skill three | 154 | 43 | 3 | 100 | 12 |
| Previous branch plus rehearsal | 227 | 99 | 18 | 24 | 21 |
| Selected on development, before gate | 192 | 64 | 0 | 70 | 9 |
| Approved route or original model | 122 | 58 | 56 | 137 | 4 |
| Task-specific grammar | 320 | 160 | 0 | 0 | 0 |

A missing write, a wrong non-action and other errors need not count as wrong writes. The closed-set ridge receiver cannot name unseen customers. The grammar is a hand-written engineering reference specific to this language. The base decoder had no demonstrations or API specification. Zero valid answers says little about general reasoning.

The history policy missed reset by 1.88 points (stage bootstrap interval −5.63 to 0) and the fixed rule by 1.25 (−5.63 to +1.88). Even the best single training expert chosen in hindsight, uncertainty, had 52 complete pairs. The shared slate gives history more observations than single-policy deployment. All policy scores are choices among measured branches, with no separate policy refits. The forced recursive arm also missed the supplied-label and static-archive controls.

The previous-branch arm gained 34.38 points over fresh recursive training (stage bootstrap +9.38 to +59.38). Complete pairs by skill were 32 vs 32, 16 vs 0, 0 vs 0, 30 vs 6 and 21 vs 6, each out of 32. All four runs favored transfer. Only three stages changed. An exact two-sided sign flip over the five stage differences gives 0.25. These 20,000-resample intervals are sensitivity checks on a very small, related sequence. They cannot establish population superiority. Both multi-action sequence arms failed every pair.

## What could ship in the simulator?

Only 9 of 32 candidates qualified. The full-panel result was 136/512 with base fallback versus 264/512 before the gate. The gate tests an absolute floor (75% requests, 50% pairs here) and a gain over base. A rejected winner does not get replaced with a test-selected runner-up. Explicit routing reproduced all 352 replayed outputs, including repeated checks around disabling and restoring the second approved route where available. There were only ten distinct protected copy prompts. All 40 base copy checks passed and no forced winner damaged those copy answers in 320 exposures.

**Interference was substantial.** Forcing a later approved winner onto an earlier approved skill lost 85 of 107 previously correct responses. Including rejected winners lost 328 of 370. These are repeated stress exposures. They do not measure a single global model's memory. Use the optional forced-loss ceiling for stricter deployments. This option was added after the trial.

**Format matters.** The locked API accepts `book` and `schedule` but rejects `reserve`. An exploratory one-word translation from `reserve` to `book` lifts four-shot prompting to 252/320. That exceeds the transferred branch's 227/320. This post-hoc repair is a useful product lead. It cannot change the primary scores.

## Cost

The four sequential jobs recorded 514.5 seconds, 9,024 updates, 2,108,300 fit positions and 690,198 decode positions. Peak MLX allocation was 2.02 GB, excluding other system memory. Separate restart replay took 15.1 seconds inside the replay functions. Job timing includes model setup through final checkpoint, training, probes, failed rounds, branch writes and audit. It excludes shell startup, pilot work, external record verification and follow-up runs. Position counters do not estimate all hardware instructions.

Across all eight stages the fresh recursive arm took 81.6 development seconds, made 2,304 practice-row checks including first and retry grading, admitted 350 unique within-skill rows and drew 2,176 practice pairs. It tried 552 prompted repairs. Supervised took 68.7 seconds. Static took 68.6 after its archive was acquired. The warm arm took 70.2 across the 28 stages with a parent. It requires an earlier trained candidate. Selection uses development costs for all methods. Evaluation generation across 512 outputs took 5.43 seconds for prompts and 3.00 for fresh recursive, and 2.58 for warm across 448 outputs. Batch timings exclude mounting. Equal update counts do not imply equal total compute.


## What caused the transfer?

This second study was designed **after** seeing the first runs. Treat it as exploratory. Each additional fit used the same 48 updates and the same current teaching and practice examples. The weight-only control keeps the parent's adapter but uses the current lesson's reference pair. Replay alone starts from the original model with the same earlier pair as the warm arm. That pair affects supervised rehearsal and the drift reference. Filtering and new practice data can change downstream. These are effects of switching the full inputs to the training procedure.

| Initialization and rehearsal | Correct / 320 | Complete pairs / 160 | Extra wording pairs / 40 |
|---|---:|---:|---:|
| Fresh recursive | 154 | 44 | 8 |
| Earlier pair only | 152 | 56 | 5 |
| Earlier weights only | 162 | 51 | 9 |
| Same earlier weights and pair | 227 | 99 | 16 |
| Cumulative chain starting at skill three | 132 | 36 | 8 |
| Reset to the same supervised skill-three branch each time | 144 | 48 | 8 |
| Previous skill's fresh recursive branch only | 130 | 34 | 8 |

The joint arm exceeded the sum of separate pair-count gains by 36 pairs (99 − 51 − 56 + 44). That interaction is a candidate for replication. It does not establish a general mathematical law. Replaying the two saved controls reproduced the original scores. The extra panel uses only two new letter IDs and two pairs per task, with shared templates across seeds. Warm outputs on this extra panel were measured separately from the additional fits.

The chain offered its latest qualifying development branch to the next skill. It advanced through the first three transitions in every run and a further transition in two. All three chain controls rehearse the same current-skill pair. Carrying updates beat the one-hop alternative by two pairs, lost twelve to the fixed anchor and tied both on extra wording. This is **no demonstration of compounding**. The original warm arm often starts from a separately trained supervised parent. Its advantage cannot be attributed to an ever-improving chain.

The diagnostic took 4,800 additional updates over 301.6 seconds, excluding the separate warm replay. All numbers are in-domain synthetic evidence. The largest product gaps are development prompts that predict new wording, avoiding wrong writes on live requests, reliable interference detection, and an independent developer trial. A useful next test would hold a real API fixed, use requests from a separate author and compare joint transfer against a validated command translator with the same cost ceiling.
