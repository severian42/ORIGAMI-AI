# Does a local model learn more as it goes?

**Qwen3-4B learned useful skills. Carrying learning forward preserved more of them inside the final adapter, but did not improve the main application score.** This is one checkpoint, one order and one seed. The fixed-adapter result was investigated after the original comparison. Keep the two questions separate.

## 1 · What can the application do?

A pair counts only when the model gets both requests right. For instance, a shopping assistant needs to distinguish asking what is on the list from asking to change it. The primary measure counted the six lessons after the first. A blocked skill scored zero. A separate fallback policy sent unsupported requests to the untouched model. Skill names were supplied by the application.

| Strategy | Approved skills | Later pairs, primary | All routed pairs | With frozen fallback | Individual answers with fallback |
|---|---:|---:|---:|---:|---:|
| Frozen model alone | — | 24/72 | 24/84 | 24/84 | 56/168 |
| Recursive practice and inheritance | 4/7 | 29/72 | 40/84 | **58/84** | 119/168 |
| Recursive practice, fresh weights and history | 4/7 | 29/72 | 40/84 | **58/84** | 119/168 |
| Independent supervised lessons | 5/7 | **39/72** | **51/84** | **63/84** | **130/168** |

Inheritance fixed 63 individual frozen mistakes with no loss on the four deployed routes. If three unavailable routes always abstain, 37 other answers that the base could get right go unanswered. Fallback was an evaluation policy. It never rescues an incorrect answer on an active route. The primary measure is useful for an app requiring verified behavior. Fallback is useful when the user still wants the original model.

We specified a gain of six complete later pairs over **each** control, positive gains on three later skills, no old route loss and a late advantage at least as large as the early one. Observed gains were 0 and −10, with no positive later skill difference. Descriptive 95% whole-skill bootstrap intervals were [0, 0] and [−30, 0] pairs. Only six units were resampled. The first interval says every observed paired difference was zero. It offers no precision about other tasks. **No evidence of compounding on the primary test.**

## 2 · Which skills survived?

| Task | Qualification before → after, out of 12 | Selected outcome | Frozen pairs | Routed pairs | Altered wording |
|---|---:|---|---:|---:|---:|
| Shipment JSON | 0 → 12 | Frozen-state reader | 0/12 | 11/12 | 5/6 |
| ±7 arithmetic | 0 → 11 | Blocked, one wrong assertion | 6/12 | — | — |
| Python expression | 0 → 12 | Adapter | 6/12 | 12/12 | 6/6 |
| Shopping calls | 6 → 12 | Adapter | 0/12 | 5/12 | 0/6 |
| Film review | 10 → 10 | Blocked, lost prior answers | 6/12 | — | — |
| SVG geometry | 0 → 12 | Adapter | 0/12 | 12/12 | 6/6 |
| Arithmetic in JSON | 12 → 12 | Blocked, no improvement | 6/12 | — | — |

The frozen model already solved all 12 qualification examples of the last lesson. It failed to transfer reliably to reworded prompts. The last lesson itself was taught. This is no demonstration of spontaneous composition. The shopping variant removed the list of function names and changed the examples. The second half of each task uses different content, so these are stress tests and do not isolate wording alone.

On final reload all 48 approved qualification responses were reproduced exactly. Reset also reproduced 48, supervised 60. All eight ordinary arithmetic and copying checks were correct on the frozen model. The JSON reader lost all eight when forced to handle them. None of the native candidates lost any of these eight. Repeated checks are the same examples. A named route preserves access to the original capability but says little about what a later adapter has learned.

## 3 · What if we remove switching?

After seeing that the inherited SVG adapter still solved 24/24 earlier Python and shopping qualification questions, we ran a separate stress test. We mounted the last approved native adapter once and asked all 168 outside questions without swapping skills. It received no reader, demonstrations, labels, checker feedback or additional training. This reuses the original panel. These outcomes did not change any promotion decisions.

| Final SVG adapter | Python pairs | Cart pairs | SVG pairs | Shipment JSON | All seven tasks |
|---|---:|---:|---:|---:|---:|
| Inherited | 12/12 | 5/12 | 12/12 | 0/12 | **52/84** |
| Reset | 6/12 | 0/12 | 12/12 | 0/12 | 42/84 |
| Supervised | 6/12 | 0/12 | 12/12 | 0/12 | 41/84 |

The learned sequence was Python → shopping calls → SVG. A failed film lesson did not become the next parent. JSON used a separate reader from the start. No native state inherited its parameters. The last native adapter lost all 23 correct shipment answers available through that reader. This is evidence for studying retention across compatible native skills. It is unsafe to replace the full application with this adapter based on these numbers.

### Fresh follow-up with one adapter

We froze those same adapters again. A new panel used the remaining 36 CLINC150 shopping test utterances and 108 new arithmetic, Python and SVG requests. Each task had nine familiar and nine altered pairs. No refit, per-prompt routing or test-time verification. This exploratory panel was designed after the first result. It tests fresh examples on the same models and repeats the same task families.

| Fixed receiver | Python | Cart | Arithmetic | SVG | Total pairs | Correct answers |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0 | 2 | 5 | 0 | 7/72 | 28/144 |
| Inherited | **10** | **5** | 18 | 9 | **42/72** | **105/144** |
| Reset | 0 | 3 | 18 | **18** | 39/72 | 84/144 |
| Supervised | 0 | 3 | 18 | **18** | 39/72 | 83/144 |

The inherited adapter solved 15/36 pairs on its two earlier native skills versus 3/36 for each control. It also lost nine pairs of the newest skill relative to both controls. On altered wording alone it solved 1/9 Python, 0/9 shopping, 9/9 arithmetic and 0/9 SVG pairs. Both controls solved 9/9 altered SVG pairs. This is a retention versus adaptation tradeoff. Adding more inherited weights indiscriminately would be a poor default. Validate old and new skills separately across changes of wording before consolidating.

## 4 · What it cost

| Strategy | Updates | Probe pairs admitted | Practice attempts / retries | Learning and reload | Outside check | MLX peak |
|---|---:|---:|---:|---:|---:|---:|
| Inheritance | 210 | 11 | 168 / 52 | 270.4 s | 86.4 s | 8.94 GB |
| Reset | 210 | 8 | 168 / 51 | 284.9 s | 43.4 s | 8.92 GB |
| Supervised | 210 | 0 | 0 / 0 | 191.6 s | 64.4 s | 8.92 GB |

Matched optimizer updates only. Supervised had all probe and practice labels available up front. The recursive arms spent work investigating examples. Outside scoring includes the shared frozen reference once in the inheritance row. The number of cross-skill tests depends on approvals. Times are sequential observations on an Apple M4 Max, 64 GB. MLX peak is allocated device memory, not total process or machine use. The data preparation, diagnostic pilot, new panels and packaging checks fall outside the course timers.

The course used dense Qwen3-4B (snapshot `1cfa9a7208912126459214e8b04321603b3df60c`), MLX 0.32.5, mlx-lm 0.32.2, rank 8, depth 4, ten steps per round, three rounds, batch 6, seed 811, 16 generated tokens and a single unpadded prompt per decision. Each skill had 10 teaching, two probe, four practice, four development and six qualification pairs. Each had 12 other pairs for independent scoring. The supervised control moved probe and practice into teaching and kept the same development selection, regularization and reader option. This assesses the integrated strategies. A weights-only and a history-only comparison would be needed to assign credit. No rule changed after scoring.

Two custom tasks draw 24 external requests each from CLINC150 shopping queries and SST-2 validation reviews. Five tasks are procedural. Python is checked by syntax tree, SVG by a narrow geometry parser. Neither is executed. Unknown pretraining overlap, the limited task range, and a single seed constrain any broader claim. [Plan](../examples/progressive/PLAN.md) · [Reproduce locally](../examples/progressive/README.md).

## Separate receiver test

On a previously studied small Qwen2.5 Relay checkpoint, eight lost arithmetic continuations returned when one suspected token was masked. A placebo mask rescued zero. We fit a single dense output row on separate prompts with a penalty for disturbing protected activations. The first audit blocked the change. It used complete lines for a classifier evaluated by its first token and measured no correct protected baseline.

A new audit used fresh prompts, with explicit first-token scoring for protected tasks and complete lines for arithmetic. Arithmetic rose from 0/20 to 20/20. Known actions stayed at 16/16 and deferrals at 15/16. The original outputs returned after unloading and the saved patch reproduced the 20 target outputs. This was a local exploratory regression test. The classifier's decisions are measured at one token only. The result does not count toward Qwen3-4B scores.
