# Compositional Relational Dynamics · measured results

**The gain was in choosing informative experiments.** After at most 20 endpoint checks, active search identified 53 of 64 randomly generated systems. Uniform random questions identified 9. With complete teaching data an independent solver using the same prior tied the receiver. The separate frozen LLM readers failed their language checks.

[What the software assumes](DYNAMICS39.md) · [Run the experiments](../examples/dynamics39/README.md)

## 1 · Discover short operations, predict long sequences

A simulator accepts three anonymous symbols. Each run starts at the origin. The learner gets one yes/no answer after the final step. It receives neither intermediate states nor the meaning of each symbol. The search family is specified in advance. There are two signed, permutable coordinates with small integer shifts and a positive-first-coordinate test. We chose two development systems that fit this family.

- **Route** starts facing north. Move forward, turn right or turn left. Is the final position east of the start?
- **Balance** swaps two accounts, credits the first or debits the second. Is the first balance positive?
- **Overwrite** sets a register, clears it or leaves it unchanged. This negative control was inconsistent with the admitted program family. ORIGAMI abstained.

Every solver received the same 364 terminal bits covering all words of lengths zero through five. The conventional learned models used 64 development pairs of length 11 for model selection. The receiver required all 192 verification answers at length 13 and all 96 protected answers at length 15 before admission. These additional labels are a real cost. The independent constraint solver chose the first fitting program with no additional labels. Both selected programs for each task remained compatible with the audit panels.

Each final pair shares counts of symbols, adjacent pairs and triples yet has opposite answers. A pair counts only when **both** answers are correct. Each column has 192 distinct pairs. No final input receives the counterfactual partner.

| Method | Route 18 | Route 36 | Balance 18 | Balance 36 |
|---|---:|---:|---:|---:|
| ORIGAMI, accepted program | 192 | 192 | 192 | 192 |
| Independent constraint search, same prior | 192 | 192 | 192 | 192 |
| Learned affine recurrence | 134 | 64 | 160 | 141 |
| Spectral finite-rank sequence model | 129 | 78 | 84 | 60 |
| GRU | 42 | 36 | 96 | 56 |
| Position and n-gram ridge | 10 | 5 | 5 | 6 |
| Symbol counts | 0 | 0 | 0 | 0 |
| Exchange the last two learned symbol identities | 0 | 0 | 119 | 137 |

The search selected reverse evaluation for the route and forward evaluation for the accounts. Each had two equivalent surviving descriptions. Restoring the original operator assignments restored all answers. Both exact solvers scored 768/768. The difference versus the strongest comparator is zero. The representation prior explains much of the difference from the learned baselines. The recovery concerns a binary operational property. The coordinates need not reflect a simulator's physical state.

**3.8 regression.** Replaying the original east questions through an explicit parser that converts the three English commands to canonical IDs solved 128/128 pairs. This revisits an old panel, uses a specialized interpreter and gives it command boundaries. No automatic text understanding is implied.

The GRU and affine models each used eight combinations of width, direction and learning rate and five checkpoints up to 300 full-batch steps, with one fixed initialization seed. The spectral model fitted all supported ranks and four regularization settings on prefix/suffix matrices. Ridge used three kernel degrees, three penalties and two feature sets. Selection favored complete development pairs then individual answers. Results are conditional on these specific grids.

## 2 · Which experiments are worth running?

A separate test gave the **same** hypothesis family and search implementation at most 20 short questions. One side sampled distinct questions uniformly. The other chose questions that split a sample of remaining programs close to evenly. Both stopped on a certificate. Each success means all survivors predict the same scalar for every length, conditional on membership in the class. It does not include the separate cost of product acceptance panels.

| Population | Active | Random | Mean checks, active / random |
|---|---:|---:|---:|
| Route, 32 sampling seeds | 30/32 | 7/32 | 18.84 / 19.78 |
| Balance, 32 sampling seeds | 32/32 | 0/32 | 18.38 / 20.00 |
| 64 fresh random programs | **53/64** | **9/64** | 18.66 / 19.84 |

The first two rows repeat the same tasks. The last row contains independently drawn programs, including the eight that remained ambiguous even with all 364 short answers. The paired advantage was 68.75 percentage points, 95% bootstrap interval [57.81, 79.69]. Accepted programs also matched their generators over all short words and 100 random longer words apiece. In a post-hoc control, replaying questions selected on a different system identified 7/64. Which reply came back mattered.

**Can the unsuccessful fits still guess well?** As a separate post-hoc check, a second matrix interpreter replayed every recorded answer and survivor count, including every rejection. We then scored guesses on 256 fresh sequences of length 18–36 per trial. A vote over every remaining program after active selection got 98.16% on the 64 random systems versus 82.59% after uniform questions. Paired gain +15.56 points [12.05, 19.23]. Selecting just the first consistent program gave 98.66% and 76.49%. These are individual guesses, including those that a verified receiver would withhold.

The original code refused to certify pools above 256 survivors. Independent replay found a false rejection with 460 equivalent programs. The corrected version uses a subset only to disprove equivalence and checks the full set before certification. We repeated the study and retained the superseded run separately. This changed the active count from 52 to 53. The technique combines conventional program synthesis, query by committee and an explicit equivalence check. No claim of a new general learning law follows.

## 3 · Can a frozen model infer what a new instruction does?

We measured local Qwen3-1.7B and SmolLM3-3B on MLX. Each phrase is a separate string. The verifier supplies only the endpoint of two diagnostic substitutions per phrase. Calibration used 42 teaching, 18 development, 30 verification and 15 protected expressions (210 endpoint checks in total per reader). No test feedback entered the fitted mapping.

The final panel contains 16 triples of unseen expressions. Eight use ordinary or implicit wording, eight reorder the same words to select or cancel a command. Each triple supplies all the vocabulary for 16 new 18-step pairs. We scored every phrase independently without assuming the three phrases form a permutation. A single interpretation error can recur throughout a route.

| Reader | Checked / 30 | Protected / 15 | New commands / 48 | Complete pairs / 256 | Use? |
|---|---:|---:|---:|---:|---|
| Qwen3 proposal | 19 | 9 | 22 | 37 | Reject |
| SmolLM3 proposal | 25 | 14 | 29 | 73 | Reject |
| Text-only n-gram control | — | — | 30 | 90 | Comparison only |

Both proposals used ordinary classifiers selected on frozen features. The alternate target encoded effects on short sequences. Its advantage over ordinary classification averaged +3.32 points [−2.54, +10.94]. The selected proposals averaged 21.48% versus 35.16% for the text control. Static embeddings got 16.41%. Reassigning the predicted action identities cyclically got 4.69%. No reliable advantage for model representations or the alternate target. Both operational language readers withheld every new expression. They retained the verified canonical interface.

**Interactive follow-up with additional information.** On the same test vocabulary we allowed an external simulator to evaluate new phrases inside short sequences. Assuming each phrase is one of the three existing operations, two checks each mapped all 48 phrases (96 replies). A stricter resolver considered 72 possible replacements, requiring agreement from two disjoint sets of contexts. It spent 640 replies and solved 256/256 pairs. Across 72 controlled replacements it admitted the three valid aliases and rejected 69 unlisted actions. Flipping each of 40 replies on valid paths separately prevented acceptance in every case. This uses an explicitly programmed simulator that knows the expressions. It cannot answer an unfamiliar phrase when no trustworthy checker exists.

## Costs and evidence boundary

Single local M4 Max run. The full-table receiver took about 0.07 s to identify and check the route and 0.05 s for balance. The independent constraint solver took 0.08 and 0.03 s. Receiver inference on 384 length-36 inputs took roughly 0.08 s per task including per-call record checks versus 0.007 s for the direct solver. The GRU grid took about 4.1 s per task. On the 64 random problems, active discovery cost 6.51 s for 1,194 questions versus 4.45 s for 1,270 random questions. **Equal question caps, higher selection cost.** The language captures read 153 phrases per model and took about 4.4 s and 4.8 s including setup. These are observations from separate stages, excluding reruns, audit and post-hoc controls. No equal wall-time or throughput advantage is claimed.

Intervals use 10,000 paired resamples of independent systems, sampling seeds conditional on a task, or entire phrase triples shared across the models. The templates are synthetic. Descriptive intervals do not cover unseen domains or new training seeds. The next demanding test would be an independently authored simulator with noisy replies and unknown operations outside the chosen grammar.
