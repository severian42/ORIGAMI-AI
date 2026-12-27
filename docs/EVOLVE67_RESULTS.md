# What survived four lessons?

[Teach your own model](EVOLVE67.md) · [Reproduce the study](../examples/memory67/README.md)

**Both models acquired skills. Both forgot answers.** One shared adapter learned new customer intents in a sequence. On executable shipping policies, Qwen learned parts of the rules and SmolLM largely failed. Keep the exact rules available for direct execution when you have them. Use the adapter and its diagnostics as an experiment in learning and retention.

### One model at a time

We trained Qwen2.5-0.5B and SmolLM2-360M with MLX. Their respective trainable parameter counts were 258,048 and 194,560. Each strategy saw the same 12 streams in two orders. A complete pair requires two correct decisions on opposed prompts. There are 1,920 pair exposures per model including both orders, with 960 distinct pairs.

- **Qwen** went from 224 complete pairs to 1,348. It met the prespecified progress criterion in 12 of 12 streams. Of 1,059 earlier answers newly corrected by their own lesson, 1,028 were still right at the end. Across *all* earlier correct answers, 92 of 2,443 failed later and 11 recovered.
- **SmolLM** went from 380 to 1,082. It met the progress criterion in 8 of 12 streams. It kept 699 of 712 newly corrected earlier answers. Across all earlier correct answers, 39 of 2,271 failed later and six recovered.
- **The external test caught damage the guard missed.** No retained update lost an old guard answer. Only 3 of 24 Qwen courses and 13 of 24 SmolLM courses had zero external losses. A course can have few losses simply because it accepts very little.

The first pair column per model fixes update work. The timed column credits completed lessons under the same time limit for each model and data source. Losses use the fixed-work run. Methods without a veto still select the best tested candidate. They can spend correct old answers to learn new ones.

| Strategy | Qwen pairs | Old losses | Timed pairs | SmolLM pairs | Old losses | Timed pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential, no replay or veto | 1,154 | 32.4% | 1,154 | 1,063 | 14.9% | 972 |
| Random replay, no veto | 1,547 | 14.4% | 1,523 | 1,136 | 8.2% | 1,068 |
| Combined, no veto | 1,499 | 10.0% | 1,445 | 1,145 | 7.4% | 1,097 |
| Random replay | 1,199 | 3.8% | 1,174 | 1,034 | 2.1% | 979 |
| Full rehearsal bank | 1,306 | 3.9% | 1,256 | 1,096 | 2.0% | 1,056 |
| Representative examples | 1,145 | 5.1% | 1,091 | 1,013 | 1.8% | 960 |
| Random + distillation | 1,290 | 2.5% | 1,274 | 1,010 | 1.5% | 972 |
| Boundary selection alone | 1,270 | 5.5% | 1,232 | 1,024 | 3.0% | 971 |
| Boundary + distillation | 1,286 | 2.8% | 1,255 | 1,057 | 1.7% | 1,033 |
| Random pairs + combined loss | 1,285 | 3.9% | 1,244 | 1,095 | 1.7% | 1,035 |
| Shuffled penalty partners | 1,387 | 2.8% | 1,351 | 1,078 | 1.7% | 1,030 |
| **Invariant memory** | 1,348 | 3.8% | 1,312 | 1,082 | 1.7% | 1,035 |

### Did the verified boundaries help?

The comparison fixed before testing was random rehearsal with logit distillation. At matched training work, invariant memory gained **3.02 percentage points** on Qwen (paired 95% interval −0.21 to +6.98) and **3.75** on SmolLM (+0.83 to +6.88). Under the time cap the differences were +1.98 (−1.77 to +6.20) and +3.28 (+0.47 to +5.83). The combined claim of better learning with equally good preservation **failed**.

On old answers correct after their own lesson under both methods, Qwen lost 86 versus 59 of 2,360 and SmolLM lost 31 versus 32 of 2,220. On final pairs, invariant memory fixed 165 versus 107 losses relative to its rival on Qwen and 122 versus 50 on SmolLM. These are paired differences on the same questions.

1. **Verified cutoffs.** The 6.6 observer found the boundary of each monotone service with a supplied direction. A privileged parser using the captured rules solved 320/320 distinct pairs. Across both orders the adapter scored 287/640 on Qwen and 1/640 on SmolLM. Only 7/32 and 0/32 rule exposures respectively answered the immediately adjacent pair correctly in all five unseen wordings. Neither adapter got all 20 pairs right for any one rule. Distillation did so on four Qwen rule exposures.
2. **What failed on SmolLM?** Of 32 rule attempts, 27 had no checkpoint with a new guard gain, three had gains blocked by damage, and two were accepted. Removing the veto reached only 10/640. Qwen accepted 22, vetoed nine for interference and saw one with no gain. A perfect captured cutoff does not imply a model can apply it in language.
3. **Natural intent subsets.** The combined method scored 1,061/1,280 on Qwen and 1,081/1,280 on SmolLM versus 1,024 and 1,009 with distillation. These are verified labels paired using frozen feature similarity. They supply no exact semantic cutoff. A simple character TF-IDF centroid classifier with access to all training texts scored 588/640 distinct natural pairs (91.9%). This separate offline reference is useful if classification alone is the goal.
4. **Which component mattered?** Holding example selection fixed and rotating only the opposite partners in the loss produced 1,387 and 1,078 pairs. Using random examples with the combined loss reached 1,285 and 1,095. Allowing ordinary replay to sample the full training bank reached 1,306 and 1,096. The data support replay and guarded selection as useful tools. They give no reliable evidence that the specific paired penalty supplied a unique advantage.

### When the course changes domains

We also tried the maximum eight lessons on one reused stream, seed 6780. The course started with four rules and moved to four intent tasks. This was an exploratory integration check. It is a useful counterexample to treating retention as success on its own.

Both models kept just the first proposal. Qwen ended with 178/320 correct individual answers versus 179 frozen. SmolLM ended with 194 versus 187. All 19 Qwen and 11 SmolLM checkpoints that improved new intent checks also broke at least one earlier check. This includes protection of correct answers from lessons whose update was rejected. Plain sequential training reached 221 and 220 but lost 70/223 and 75/197 previously correct answers at some point. The models used 82,944 and 89,472 padded training positions respectively in each strategy.

The weights-only reload reproduced every final margin on all 320 requests after removing access to the course. Rollback and rebuilding from the private history reproduced the earlier and final margins respectively. The saved adapters are diagnostic specimens. We do not recommend serving them.

**Next decision.** Track which old checks the model really masters across multiple arrangements. Test whether a rule executor for exact cutoffs plus model learning for language can admit useful updates where a single adapter stalls. Compare against a plain rule engine and text classifier. Retain independent checks for each skill and measure interference before changing the veto.

## What counts as a learned skill?

Each trial starts from the same base weights. It learns four binary skills in sequence by updating a **single** rank-eight LoRA adapter on the last two blocks. There is no routing to an older adapter, no prompt lookup and no task index at inference. Each time a lesson finishes we can compare the active weights with every retained version. One **complete pair** means answering both an A request and a B request correctly. A model that always chooses one label scores zero pairs.

- **New learning.** A fresh external answer was wrong immediately before its own lesson and right immediately after.
- **Old loss.** Among answers correct just after their own lesson, how many failed on any later version? This includes temporary regressions. The last skill has no later exposure and is excluded.
- **Final performance.** All skills on the one final adapter, including failed lessons. Old answers repaired later help this score. They still count as losses in the preceding metric.
- **Progress.** Within a four-skill stream, at least three skills have positive net individual gains versus the frozen receiver after averaging over both orders. The preset target was at least half of the 12 streams and a ten-point final pair advantage over frozen on each model.
- **Relative win.** At least a three-point gain over the selected conventional rival on each model, a positive paired lower bound, no higher old loss rate and no reversal on the time budget. Literal preservation requires zero old losses. These are study decisions, not universal thresholds.

### Workload

Four streams each for BANKING77, CLINC150 and executable shipping policies. Each has four lessons. Each lesson provides 12 verified training pairs, four separate guard pairs and 20 external audit pairs. The 32 classes per public dataset are disjoint from the intent IDs chosen for the 6.3 study. Each binary intent lesson assigns two intents to A and B. The audit uses the source test partition. These are small binary subsets, outside leaderboard settings. The generated shipping lessons vary weight limits, direction and wording under independently executable SQLite rules. Four separate streams per source, each repeated in reverse with a second sampling seed, give 1,920 pair exposures per model. Only 960 distinct held-out pairs are involved. The same test questions are evaluated repeatedly to follow learning.

An independent group zero per source selected the learning rate for each tuned method between 0.00045 and 0.0015. Highest total development pair count wins, then individual correct answers, then list order. Both models selected random rehearsal with logit distillation as their conventional rival. Both the primary and rival used 0.0015. A preliminary development pass found frequent vetoes at the late checkpoints and good results from distillation. We added earlier checkpoints to every method and distillation to the combined objective before freezing the main comparison. No final evaluation entered a checkpoint or learning-rate choice.

The post-training audit remeasures each version on the same external prompts. The audit runner precomputes frozen features to reduce the repeated measurement cost. That cache is invisible to training, the verifier and the decision rule. Paired 95% intervals resample streams 10,000 times within source, keeping both orders and all skills together. There are only four independent stream groups per source. Treat estimates and secondary comparisons as descriptive. The experiment does not measure free generation, long-term reasoning retention or general model safety.

### The gate can miss a real loss

For one generated shipping policy, the Hare desk accepts a package up to and including 9 kg. The audit asked “At Hare, can I send a package that weighs 9 kg?” The signed Qwen margin after each successive lesson was −0.32, +1.91, −0.31 and −0.31. The second lesson corrected this question. The third broke it. All previously correct guard items passed the decision check at the third lesson. This is why the external audit and the training guard serve different purposes.

### Compute accounting

The primary comparison fixes native model work per matched stream. Each lesson uses 24 AdamW updates of 16 requests, with all arms scoring the same six checkpoints and the incumbent on the growing guard set. A replay member replaces a new training position. Replay starts in lesson two. The sequential arm spends those positions on the current lesson. Each lesson includes a teacher read on all 24 teaching requests. The four-lesson trials each spend 96 steps, 1,536 training requests, 560 guard request reads, 96 teacher reads and 256 label verification calls. Each ordered trial additionally pays 16 prior service calls for boundary capture. All arms receive the same examples, including the verified probes. This isolates how they are reused. It does not isolate the value of paying to collect them in the first place.

The MLX runner checks identical padded training positions within each comparison. Width is held at the largest training width seen in the course so far. Earlier frozen prefix activations are cached. The fully retained training bank can draw from all 12 pairs per skill. The compact methods can draw from four. Both keep separate guard data, original records for replay and rollback snapshots. The budget applies to rehearsal, not total storage.

The equal-time analysis charges capture, verification, encoding, training, selection and rejected proposals. It credits the last completed stage within a common warm time limit. Partial attempts consume the remaining budget. Limits were 1.25 times the longest completed development trial per model and source rounded up to 0.1 s. This is a replay of measured timings, not an interruptible online controller. New machines and different batch packing can change results. Source preparation, model load, development and external audits are additional costs.

The main matrix ran 576 courses, 2,304 lesson attempts and 55,296 optimizer steps. Qwen and SmolLM used 956,160 and 1,031,040 padded training positions per strategy respectively. The three per-course time limits (rules, banking, CLINC) were 1.2, 1.8, 1.4 seconds on Qwen and 1.1, 1.6, 1.2 on SmolLM. Invariant memory finished all four lessons within the limit in 19/24 trials per model.

Across 24 full trials, the combined method took 32.28 s on Qwen and 28.33 s on SmolLM, versus 31.92 s and 28.11 s with distillation. The combined method's independent audits added 3.82 s and 3.06 s respectively, excluding the shared evaluator preparation. Measured setup and warmup took 2.25 s and 0.71 s. The preliminary and final development fits took 31.82 + 33.92 s and 28.32 + 29.91 s. The complete main matrix took about 13 minutes 50 seconds wall time on this host, including evaluation. These short, cached binary tasks have different costs from full-sequence language model training. Software was MLX 0.32.5, mlx-lm 0.32.2 and NumPy 2.5.5.
