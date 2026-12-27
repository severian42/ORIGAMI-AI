# Did prior experience make the next skill easier?

**No reliable compounding gain appeared.** The combined strategy solved 20 of 192 complete opposing pairs on later lessons. Weights alone solved 36. The system did acquire and preserve individual skills, but a checked skill could still fail on a new way of expressing the same request. Cross-skill transfer is opt-in in this release.

[Run Forge](../examples/forge/README.md) · [Understand the runtime](RUNTIME.md) · [Scoring code](../examples/forge/results.py)

## What counted

The application names a Git attribute and a file. A small language model must infer `set` or `unset`. For each request we also give it the opposite request, separately. Both must work for the pair to count. For example, shipping a file in a release bundle and keeping it out require opposite settings of `export-ignore`. An unavailable skill counts as unsolved. A wrong draft also counts as a separate risk.

These are human-designed English scenarios with real Git state checks in disposable repositories. A lookup over the two permitted states verifies the attribute and an untouched control file. People supplied the intended meaning. No user repository, generated shell command or autonomous tool action enters the test. The study measures a narrow decision with a known attribute. It does not measure free-form Git assistance.

## Primary result

Each row covers 24 later skill attempts across the two models and two course orders, 384 requests or 192 pairs. The first two lessons per course supply initial history. Every strategy runs recursive practice within each lesson and keeps earlier approved routes. The differences concern what the next skill inherits.

| Cross-skill inheritance | Active | Complete pairs | Correct drafts | Wrong drafts | Unanswered |
|---|---:|---:|---:|---:|---:|
| Neither | 9/24 | 30/192 | 94 | 50 | 240 |
| Weights | 8/24 | 36/192 | 92 | 36 | 256 |
| Diagnostic experience | 10/24 | 32/192 | 102 | 58 | 224 |
| Both | 9/24 | 20/192 | 86 | 58 | 240 |

| Model | Neither | Weights | Experience | Both |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 27/96 | 25/96 | 29/96 | 14/96 |
| SmolLM2-360M | 3/96 | 11/96 | 3/96 | 6/96 |

The primary comparison, both minus weights, was **−8.33 percentage points**. The paired 95% bootstrap interval was **−19.58 to +3.47**. Experience alone minus neither was +1.04 points [−0.96, +4.38]. With only eight clusters, treat these as descriptive uncertainty. This experiment cannot establish universal harm or a winning transfer rule.

We required at least a five-point primary gain, a positive lower bound, improvement from experience on each model with and without weight transfer, no additional wrong drafts, clean routed preservation and a growing advantage. Instead, the combined gap was −6 pairs over lessons 3–5 and −10 over lessons 6–8, each out of 96. Experience increased wrong drafts in both comparisons.

## Where the combined strategy struggled

These breakdowns are exploratory. The trained diagnostic policy changed the cold choice on 262 failed prompts and increased admitted diagnostic pairs from 58 to 74 in the later lessons. Both strategies that could carry weights actually used a parent on 19 of 24 attempts. More verified examples did not ensure a better next skill.

- Six later attempts qualified under both combined and weights-only strategies. Those shared routes accounted for 12 of the 16 missing pairs. The change in which routes qualified accounted for the remaining four. This decomposition describes the observed outputs. Selection itself depends on training.
- On the combined strategy's nine active later routes, the model gave the **same answer to opposite requests in 46 of 72 pairs**, including 31 of 45 involving a competing instruction. A consistent answer can conceal a lost distinction.
- On the forward Qwen run, `diff` passed all six qualification pairs and only three of eight external pairs. A checked live request withheld an incorrect draft when the attempted correction also failed. The live request used a known target and is excluded from the study.
- A supplemental run of the untouched checkpoints produced zero correct state labels per model across 128 external requests under this exact prompt and short decoder. This is evidence of a substantial output-format hurdle. It cannot distinguish learning to emit the expected labels from learning the intended relation.

## What persisted

Across all stages, 44 of 128 attempts qualified, including 43 native adapters and one frozen-state reader. There were 84 blocked attempts. Totals reflect repeated runs of eight attributes. They do not represent 44 distinct new skills.

- Every one of the 528 recorded qualification outputs matched after a cold restart, including 56 wrong answers. Reverse-order external replay was stable.
- The base answered 256 of 256 numeric copy requests correctly and identically before and after routing. Forcing every active skill on those same requests caused 16 losses in 704 exposures, all on the one narrow reader. Explicit routing is doing preservation work. This gives no guarantee about broader abilities.
- Across 512 practice rounds, development accepted 268 checkpoints. A total of 880 retry events turned a missed practice answer into a verified answer. These are repeated opportunities. They cannot count as 880 new capabilities.

## Protocol and cost

The pilot attribute `reviewed` was excluded. Development changed the number of examples, mix of direct and conflicting instructions in qualification, training duration and choice of a second receiver. We froze the training recipe, outer panel and success criteria before the 16 courses. All courses finished before the external panel opened. No further training choice used that panel. The secondary analyses above informed the conservative product default.

- The two MLX checkpoints ran sequentially on Apple Silicon. Forward order used seed 41 and reverse order used 173. Seed and order are confounded. Repeated exposures share request templates. We resampled eight attribute identities jointly across arms, models and orders, 10,000 times with seed 9011.
- Per skill we supplied 15 teaching pairs, four practice pairs, four development pairs, four diagnostic triples and six qualification pairs. We reused eight protected copy prompts. The author supplied the diagnostic same/flip pattern. Four external pairs of phrasings are arranged into eight new request templates per attribute, including a fourth phrasing pair absent from teaching. These are related tasks within one domain.
- The native candidate used rank 8 over four layers, batch 8, four rounds of 24 updates, learning rate 0.001 and a four-token answer budget. Qualification required at least 75% accuracy, 50% complete pairs, a gain, zero lost correct answers relative to the base, and at most two wrong assertions. Forced losses were measured separately. The application explicitly routes by attribute.
- All arms received the complete four-way diagnostic table and the same update budget. There were 3,072 optimizer steps per strategy, 12,288 total. Training sessions took 977.7 seconds in total, including failed candidates. External in-process audits took 60.0 seconds. Separate replay, process startup, pilots and packaging are outside those totals. No speed claim follows from these runs.

| Strategy | Fit positions | Decode positions | Training seconds |
|---|---:|---:|---:|
| Neither | 1,127,380 | 196,027 | 246.3 |
| Weights | 1,122,232 | 182,157 | 252.7 |
| Experience | 1,127,112 | 196,816 | 250.2 |
| Both | 1,126,184 | 187,951 | 228.4 |

The next useful test is whether a repair preserves the **change in answer** when the active instruction swaps places with an obsolete one. Use fresh domains, new wording families and separately crossed seeds. Freeze that test before accepting a different policy. More practice on these same questions cannot resolve the transfer claim.

## Reproduction checks

We trained with the locked learning implementation, then added stricter input checks, bundle and session safeguards, offline verification and the final command surface. The study always passes its history mode explicitly. The packaged runtime replayed all courses. A second end-to-end Qwen forward `both` run matched all eight original acquisition records, rehearsal choices, candidate outputs, adapter identifiers and promotion decisions. A separate PyTorch pilot on the excluded attribute completed 96 updates and passed 10 of 12 qualification requests. It is a compatibility check. The comparative table above covers MLX only.

The first attempt to export the aggregate report failed on a NumPy Boolean after all individual audit files had been written. We fixed serialization, added a regression test and rebuilt the report from those same files. A second count directly from the raw state strings agreed on the pair totals.
