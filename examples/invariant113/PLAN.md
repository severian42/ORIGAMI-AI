# Before fresh review · Evolve 11.3

## Decision

Can one frozen, single-prompt decision receiver, after eight incident reviews, solve more new incidents across two unseen phrasings while preserving old skills? Compare with the isolated 11.1 parent, the active 11.2 intervention, ordinary multi-view augmentation, alternative selectors, and the frozen and full endpoints. Direct reviews and earlier examples are always development evidence. Use the two original first-path receivers. Do not modify weights, test prompts or labels after capture begins.

## Split and evidence budget

Use the archived 11.2 results for development only. Collect 2,312 fresh prompts in hash order per model, without answers, one observation per prompt, checkpoints sequentially. Never show the selection code any evaluation input, prompt partners with opposite truth, task name, group target, or other model's results. Each policy gets the same frozen inputs. No retrieval or extra reads at test.

- 216 unnamed incidents with three alternative expressions each, 648 support reads. At most eight reviews in the main study. An independent application supplies a verified yes or no for the selected incident and must confirm each expression separately. Count each variant. Refusals cost a review. The same cost cap applies to the single-view control. Do not count three checks of the same fact as three independent items.
- 216 held rephrasings of those incidents. Report the eight reviewed cases and remaining requests separately. Exclude the entire set from generalization scores.
- 360 new decisions in 18 eligible families, asked once in a familiar form and again in two unseen forms. The two new forms change descriptions, question order and wording. Primary population is 180 opposing pairs, requiring correct responses to all four prompts of a pair. Also report correct responses, full pairs within view, individual cases right in both forms and flips of the same truth. Score all families irrespective of which received a review.
- 96 decisions in six families with no review opportunity, each presented twice. 176 independent requests from eleven earlier skills, each presented once. The archival 360 known gate and calibration answers are separate. Executable problems use deterministic calculations. CLINC150 samples use dataset intent contrasts with different question templates. These are application decisions, not a leaderboard score.
- Use one capture charged to every strategy, including the complete support bank. Match review labels and access, cap additional selection and scoring at five CPU seconds per main strategy on cached observations. Report observed timings, unavailable verdicts, checks and tuning separately. The static controls require no reviews. Include 4 and 16 review prefixes as diagnostics, never to pick the reported 8-review policy.

## Test and stopping rule

Freeze design and hyperparameters on archived observations before any fresh review. Save both fitted model families and hashes before joining fresh test labels. No tuning after opening fresh evaluation. Use paired differences over 18 entire task families, 10,000 bootstrap draws with replacement at seed 113. Count abstentions as wrong. Report the strongest measured rival, alphabetical tie order, and the parent separately. Intervals are descriptive and do not correct for the selection of the comparator, seeds or checkpoints.

Claim a transfer win only if there are at least two additional fully solved pairs, a strictly positive lower 95% bound versus both the prior and strongest matched rival, and no reduction in total correct answers in either new form. Require no old-skill losses relative to the isolated parent or frozen and full endpoints, including observed gate protection and fresh old cases. Score deployment separately under the built-in independent qualification gate. Report any growth in shortcut errors, dependence on presentation or failures to transfer. If opportunities are absent, report that limitation. Never ship research candidates.

## Attribution

Compare the protected multi-view fit with the same queries but no within-incident penalty, one-view training, shuffled nuisance relationships, and no old projection. Include strongest conventional fitted baselines, uniform random, uncertainty and variance-based acquisition. Keep the public API conservative. A passing finite fit cannot certify retention on an unseen input. Pretraining exposure is unknown.
