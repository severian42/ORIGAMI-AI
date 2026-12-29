# Evolve 10.4 study plan

Question. Can an online checkpoint selector preserve the previous receiver and acquire the reminder command more reliably than lowest loss on a frozen Qwen3-4B base with one inherited rank-eight adapter? The successful condition is improved **unaided generation** on fresh requests. No memory or routing may help. Ignore apparent gains on training scores alone.

## Locked design

The 10.3 diagnostic is development evidence only. A preflight on order 1032 may test code, chooser behavior and exact trajectory reproduction with the new development panel. It stops before any audit or outside generation. Freeze code, panels and budgets before starting the nine runs. No choosing a new method, panel or seed after scoring.

Use three new paired orders, 1041 to 1043, with a full rotation of selector order. Start every arm from the identical six-skill parent with an empty AdamW state, four adapted blocks, 0.0003 learning rate and three epochs of twelve updates. Each batch has an opposing pair for each of seven skills. Replay four archived pairs apiece for the four original skills. Use the 10.2 training set. Draw fresh CLINC150 command utterances excluding the earlier panels. Keep the first presentation familiar and use a new alternate instruction. Add disjoint Python, JSON and SVG cases. The 280 outside requests are 70 groups of four from the four command domains and three generated skills. No inference from this panel to unrelated tasks or models.

Each arm observes the same 56 development examples in 14 aligned families before training and at steps 1 to 11 of each epoch. Cost is 1,904 example reads, plus four free-generation development panels including the parent. Read the predicted logit gap for each expected token with its correct prefix, using every competitor and including the configured stop target. Keep the weakest token margin per answer and the mean example loss. Changing training batches supply training loss. The very last state of each epoch is ineligible for all methods because there is no next training batch in that epoch. Training resumes from the true endpoint.

1. Relational selection ranks by fewest lost positive old margins, greatest weakest-new-skill fraction of complete four-answer families, most complete families overall, most positive answers, then retention of margin, weakest and average family support and lowest development loss. Zero margin is a miss. No step number enters the rule.
2. The primary competitor minimizes mean per-example development cross-entropy over the same probes.
3. The second competitor minimizes mean next-batch training cross-entropy, the 10.3 interior signal. We instrument this arm identically to match access and cost. It would ordinarily need no extra probes.

One nominee per epoch faces actual generation. All rules choose among these three on the existing development rank, then use their own rule to resolve ties, then the first occurrence. Every arm gets the same one-shot 56-response audit, eight protected controls and 84 transfer requests. No audit retries. Check that every weight identifier, training trace and fixed probe agrees across arms, including token counts. Abort on mismatch or run exceeding 720 seconds. Account for other spending, including serial wall time and cold reloads. Equality is for optimization and selection inputs. Decode lengths, serialization and end-to-end time may differ.

## Decisions

Keep the approved adapter only if all internal gates pass. Otherwise use the original parent. Record all proposals. Keep outside labels away from selection and require identical cold answers after reloading every approved artifact and the parent. Only then open the outside key. No candidate may be chosen or exported on the basis of these results.

Primary score is retained complete families out of 70. Require a mean advantage of at least one family and strict wins on two of three paired orders against **each** competitor, no lost previously correct old answer on any retained order, and at least one additional complete reminder family on at least two orders. A successful individual capture must meet the last two conditions on that order with a qualified cold-reproduced adapter. Also report full response counts, gains and losses separately and the spread under resampling seven whole skills jointly across shuffles (20,000 draws, seed 104). These are repeated observations of a single panel. Protocol approval alone never establishes preservation on an outside distribution.
