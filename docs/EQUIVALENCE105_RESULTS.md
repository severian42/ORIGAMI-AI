# Can Evolve tell a harmless change from a lost skill?

**On checked requests, yes. For choosing which weights to ship, the loss controls did better here.** A receiver is the application that uses the answer. Its checker can tell a slightly different SVG rectangle encoding from a command that does the wrong thing.

[Try it](EQUIVALENCE105.md) · [Frozen plan](../examples/equivalence105/PLAN.md) · [Reproduction](../examples/equivalence105/README.md) · [Counts](../benchmarks/equivalence105.json) · [Absolute minimum check](../examples/equivalence105/MINIMUM.md)

## The clearest counterexample

On the first training order, steps 22 and 23 of the same Qwen3-4B adapter gave **identical outputs** on 56 development requests and 56 audit requests. Both got 55 and 54 right respectively. They also tied on 13 complete development families and zero estimated old losses. Step 23 had slightly better old margin reserve, 0.973 versus 0.967. Step 22 had lower validation loss, 0.01786 versus 0.01826.

The receiver rule nominated step 23. On a separate request to add an item to a shopping list, it issued `cart.show()`. The application needed `cart.update()`, which step 22 issued. This one transfer case blocked step 23. Matching observed behavior on 112 requests left the next behavior undetermined. The two checkpoints had different continuous measurements, so this is specifically a counterexample to inferring transfer from those answers alone.

## Measurement and selection are different tests

Each of 24 distinct nominated adapters had 48 earlier-skill requests on development. The 1,152 decisions reuse the same requests. The full greedy answers were available for comparison only after nomination. We count any success on the parent that becomes a failure, even if another answer improves.

| Alarm on an old request | Actual losses caught | Missed | False alarms |
| --- | ---: | ---: | ---: |
| Text changed after parent success | 11 | 0 | 41 |
| Positive canonical margin became nonpositive | 11 | 0 | 48 |
| Actual parent success and nonpositive new margin | 11 | 0 | 48 |
| Targeted receiver checks plus remaining margin estimates | 11 | 0 | 0 |

All 41 valid changed strings were SVG outputs. The 48 margin errors included 43 SVG, four JSON and one to-do request. The 11 losses came from **two different requests**, one JSON example ten times and one to-do example once. Both margin baselines detected all 11 on this panel. The improvement was fewer false alarms.

The selector asked six extra questions per eligible state. Among full nominees, 130 of 144 queries covered earlier skills. These directly checked all 11 losses and all 48 mistaken alerts. The other 1,022 old observations contained no actual losses. This cannot establish sensitivity to losses on unqueried cases. Uniformly sampling six actual old successes per nominee would correct 6.26 mistaken alerts in expectation, calculated from 46 protected successes per nominee. This is a coverage comparison, not a separately trained random selector.

Using the actual parent alone changed zero of nine nominations here. Adding the checks changed seven. Replaying the same policy on earlier 10.4 nominees also resolved a tied parent case, but that evidence informed the design. See the [prior failure](TRACKING104_RESULTS.md). Removing a query changes which weights are nominated. We have no outside score for untested alternatives.

## Which capabilities survived?

One inherited rank-eight adapter, four adapted blocks, frozen Qwen3-4B on MLX. Six earlier skills covered shopping lists, calendars, to-do lists, parcel JSON, Python expressions and SVG. The new skill distinguished reminder lookups from edits. The outside panel combined fresh CLINC150 utterances with constructed cases. Each of 70 families required both opposing requests in both wordings. The parent got 217 of 240 earlier requests and zero of 40 reminders right. A capture required a qualified, cold-reloaded adapter with more complete reminder families and **no previously correct old response lost**.

| Nomination rule | Captures | Retained correct / 280 | Complete / 70 | Reminder families / 10 | Mean seconds |
| --- | ---: | --- | --- | --- | ---: |
| Keep parent | — | 217 | 42 | 0 | — |
| Receiver | 0/3 | 217, 217, 217 | 42, 42, 42 | 0, 0, 0 | 334 |
| Lowest development loss per epoch | 1/3 | 256, 217, 217 | 50, 42, 42 | 6, 0, 0 | 354 |
| Lowest training loss per epoch | 2/3 | 257, 217, 260 | 51, 42, 56 | 6, 0, 8 | 351 |

All retained versions preserved the 217 earlier successes outside. The receiver did so by reverting **every** proposal. The strongest qualified update came from training-loss nomination, order 1053, step 9. It gained 43 answers including 37 reminders without losing a previous success. This is a best observed run, not a preselected deployment recommendation.

| Receiver proposal | Step | Before rollback / 280 | Complete / 70 | Old losses outside | Reason blocked on transfer |
| --- | ---: | ---: | ---: | ---: | --- |
| 1051 | 23 | 254 | 48 | 0 | Shopping edit became lookup |
| 1052 | 19 | 263 | 57 | 2 | Same shopping edit became lookup |
| 1053 | 17 | 257 | 52 | 2 | Calendar edit became reminder edit |

The 263-answer proposal gained 48 and lost two. Orders 1052 and 1053 lost the same two calendar edits to read-only lookups. All nine selected candidates showed zero losses on old development requests. Five still lost old answers outside. This is why the diagnostic should accompany independent transfer testing.

## How fair was the comparison?

Three paired shuffles, seeds 1051–1053, rotated arm order, one preflight to check the first 12 weight states. Each fit used 36 updates, one opposing pair per skill per update, learning rate 0.0003, four replay pairs for each of four archived skills. We checked that all weight identities, updates, fixed readings, extra queries and their outputs matched within each order. Each selector saw 33 eligible interior states, 1,904 fixed development reads including the parent, 198 additional generations and three full nominee panels. Each inherited the same final review, audit, protected controls, transfer gate and fallback. Outside labels stayed separate until choices and replays were fixed. No Engram or skill routing at inference.

- Each candidate run had a 900-second ceiling, 88,088–88,116 fit positions and 19,108 vocabulary rows. Extra queries used 7,073–7,231 decode positions, identical within each order. Decode work through the initial decision differed by at most 12 positions within an order. Total decode positions ranged from 42,614 to 47,336, including outside predictions and extra checks for passing adapters. These are equal training and monitoring budgets with measured differences in total work and wall time. Ordinary loss-only training can skip monitoring entirely.
- The nine runs took 3,117 seconds, plus 220 seconds for decision checks and 1,120 cold responses from the parent and three approved exports. Peak MLX allocation was approximately 9.38 GB. The supplemental check took another 348 seconds. The development preflight took 52 seconds inside fitting. Times exclude manual engineering and test suites.
- Each primary selector nominated once per epoch, then the full development review chose among three nominees. We also tested the **absolute validation minimum** across all 33 eligible states. Steps 22, 22 and 17 qualified only on order 1051. Orders 1051 and 1053 reused the exact decisions. Order 1052 needed an additional matched fit and failed JSON transfer. The absolute minimum retained the same scores as the development-loss control. We added this sensitivity check after seeing the first order's internal decisions and before opening the outside key.
- Receiver minus development loss in complete retained families was −8, 0, 0. Against training loss it was −9, 0, −14. The prespecified one-family mean improvement, two strict wins, preservation and new-skill requirements were unmet. Resampling seven whole skills jointly across orders gave descriptive 95% sensitivity ranges of [−6.67, 0] and [−17, 0]. Three shuffles of one panel do not establish population-level superiority.

**Product decision.** Keep the receiver selector opt-in. Use its checks to identify real changes and preserve vetoes. The next useful test is a new, sealed set of user intents that challenge the read/edit boundary across tools. Compare a loss-based nomination with and without independently chosen boundary checks under the same review allowance. Reusing the two exposed calendar cases would turn them into development examples.
