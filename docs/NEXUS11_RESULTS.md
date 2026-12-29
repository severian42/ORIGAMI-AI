# Can a learner make the next lesson easier?

**Neither model met the compounding criterion.** The practical win is finding when learning looks successful but changes an answer the application depended on. We added a second test before exporting a decision receiver. It blocked both candidates.

[Use NEXUS](NEXUS11.md) · [Locked study](../examples/nexus11/PLAN.md) · [Independent export check](../examples/nexus11/QUALIFICATION.md) · [Aggregate counts](../benchmarks/nexus11.json) · [Reproduce](../examples/nexus11/README.md)

## The case that matters

A local assistant should know when a command will change a file. The first Inkling candidate passed its previous training checks. On **176 fresh decisions**, it improved from 137 to 141 correct. It learned the code, exception and preference boundaries well enough to improve each on the new inputs. But it also broke five tool decisions and two invoice decisions. The desk application depends on both.

| First scheduled path, new application panel | Inkling 2 Mini | Qwen3-4B |
|---|---:|---:|
| Frozen correct / 176 | 137 | 116 |
| Updated correct / 176 | 141 | 106 |
| Mistakes fixed | 11 | 38 |
| Old successes lost | 7 | 48 |
| Complete pairs before → after / 88 | 56 → 60 | 33 → 18 |
| Export | Blocked | Blocked |

This second check was designed after the first study, then fixed before reading the new panel. Both receivers stayed unchanged. It used eight new pairs per desk skill plus eight protected identity pairs. The new wording and values are still from the same generator. The export rule checks every tested prior success and requires pair improvement on each promoted skill. It cannot guarantee retention elsewhere.

## What the first experiment tested

One shared decision correction per model, 2,304 coefficients on Inkling or 2,560 on Qwen. The decoder stays frozen. The learner uses the representation at the last prompt token and adjusts the gap between two possible first tokens. There is no skill ID, routing or retrieval at evaluation. The recurrent passes in Inkling belong to the pretrained architecture. Recursion in Evolve comes from using the retained receiver and its errors to choose subsequent practice and updates. Each fit learns from verified labels. There is no self-generated source of truth.

We varied lesson order using all ten cyclic rotations in both directions. Each new skill had eight teaching pairs, twelve practice pairs, six development pairs, eight gate pairs and sixteen outside pairs. The ten skills cover preferences, versioned documents, tool effects, Python behavior, SQL filters, invoices, scheduling, temporary exceptions, two-step routing and dispatch. These are procedural application simulations. A separate four-contrast probe used real CLINC150 test utterances. No claim of a standard leaderboard result.

### Complete pairs immediately after learning the relevant skill

All scores count both answers correct. The same **160 distinct desk pairs** are evaluated across 20 orders. That yields 3,200 observations per policy. Orders share cases and are not independent trials.

| Training policy | Inkling / 3,200 | Qwen / 3,200 | Fit rows per model |
|---|---:|---:|---:|
| Frozen | 1,440 | 1,160 | 0 |
| Current lesson only | 1,620 | 1,160 | 28,800 |
| Reset, same reviewed pairs as adaptive | 1,553 | 1,072 | 48,240 |
| Reset just this fit on adaptive history | 1,487 | 1,100 | 48,240 |
| Fixed rehearsal, inherited weights | 1,566 | 987 | 48,240 |
| Adaptive without explicit pair differences | 1,487 | 1,031 | 32,160 |
| Adaptive with pair differences | 1,452 | 1,085 | 48,240 |
| All past examples, refit from zero | 1,584 | 1,050 | 190,800 |

**Late lessons are the decisive measurement.** On lessons 6–10 the inherited learner minus the matched reset was −4.63 percentage points on Inkling (676 vs 750 of 1,600) and +1.81 on Qwen (561 vs 532). Resampling the ten whole skills gave descriptive 95% intervals of −8.94 to −0.75 and −0.81 to +4.94 points. Qwen's effect reversed across directions. Restarting only the current fit with the same prior history tied Qwen’s late result exactly. Both adaptive learners trailed the current-only learner on late lessons. The prespecified +5 point threshold, consistency and retention conditions failed. Pair differences helped some outcomes, but the comparison also changes fit size and practice selection. No general mechanism advantage follows.

### What stayed learned

The adaptive policy admitted 34 of 200 lesson proposals on Inkling and 14 on Qwen. Old losses vetoed 130 and 160 respectively. Of the 20 sequences, Inkling promoted at least two lessons in ten, Qwen in five. Every admitted change preserved the checked earlier answers. On outside pairs, however, there were 173 and 72 correct-to-wrong transitions across later steps, including changes that might later recover. Repeated gate performance cannot substitute for transfer.

| Terminal complete pairs, frozen → adaptive | Inkling | Qwen |
|---|---:|---:|
| Desk / 3,200 | 1,440 → 1,405 | 1,160 → 1,054 |
| Untrained recombination / 480 | 480 → 436 | 40 → 125 |
| CLINC intent pairs / 1,600 | 1,240 → 1,248 | 960 → 993 |

The recombination and intent panels have 24 and 80 distinct pairs repeated across orders. Inkling's frozen recombination score was already perfect. Strict improvement on that subtest was impossible for Inkling. The other criteria failed independently. The Qwen recombination gain is real for the two-choice interface. In the unrestricted vocabulary, neither Qwen receiver put the correct answer token first on any recombination prompt. Even a first-token win would not establish free-form reasoning. More expensive full replay reached 165 Qwen recombinations, and beat adaptive on terminal Inkling desk pairs (1,595). Preserving the frozen receiver is the conservative default.

## Cost and verification

| Shared frozen measurement charged to each policy | Inkling 2 Mini MLX 8bit | Qwen3-4B dense MLX |
|---|---:|---:|
| Short prompts | 1,232 | 1,232 |
| Input tokens with framing | 68,722 | 55,193 |
| Seconds through final prompt, including initial hash | 538.3 | 111.7 |
| Peak MLX allocation in capture | 16.46 GiB | 7.57 GiB |
| Peak observed swap growth | 0 GiB | 0 GiB |
| Adaptive / matched reset solves | 600 / 600 | 600 / 600 |

Runs were sequential on a 64 GiB M4 Max. Peak allocator figures cover MLX, not the whole system. Resource guards reserved 8 GiB, capped MLX at 22 GiB and stopped on swap growth over 0.75 GiB. Early pilots and a refused load are separate from the measured runs. The initial Inkling pilot decoded incorrectly until the interleaved expert projection layout was corrected. Quantized matrix checks against dense computations, convolution checks, causal prefix tests and three factual completion checks passed before collection. The reader has not been proven equivalent to an independent end-to-end implementation.

All arms share the same label-blind frozen input bank per model. Inference costs above include the entire bank once, rather than pretending every order required another decoder run. No label-dependent features were shared. Each trained policy used 2,400 reviewed practice pairs across orders. Reset was given the adaptive review schedule as advice. Model acquisition, scoring, audits and cold replay are separate from solver time. All seven branches across 20 orders fit in about 7.3 seconds on Inkling features and 8.1 on Qwen features, including logging. Equal solve counts do not imply equal CPU time.

A separate implementation recalculated the rendered answers, all 1,400 branch decisions per model, margins, protection, arrival and loss counts. Its first parser missed a literal zero in a code question. Fixing that parser required no change to labels, weights, splits or scores. Cold processes exactly reproduced 34 sampled hidden states and scores per model. The follow-up export audit added 176 new forward passes per model. The development package now restores the private journal for diagnostics and requires separate qualification to create a serving artifact. No learned candidate is included in this release.
