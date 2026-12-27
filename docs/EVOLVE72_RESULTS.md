# Evolve 7.2 · Can we repair a decision and keep old skills?

**Scoped yes on Qwen with extra evidence. No general single-input result.** On a separately reserved set of topics, the stricter controller corrected 230 Qwen decisions out of 768 on MLX, losing zero previously correct answers. On SmolLM the controller declined to activate. The best matched simple method was two answers behind on Qwen and ahead on one retention test. We found a useful decision procedure, with no clear accuracy advantage unique to the inverse solve.

[API and method](EVOLVE72.md) · [Reproduction](../examples/grounding72/README.md) · [Earlier operator](EVOLVE71.md)

## What the models actually did

Frozen Qwen2.5-0.5B and SmolLM2-360M supplied internal features. Fitted skill maps and an external operator predicted the result of two descriptions jointly. Each route placed a query and four outcome keys in calibrated attention layers. The vocabulary winner was decoded on the real model. Ties and invalid names counted as misses. We used two alias layouts per question. Accuracy counts individual readings, including both layouts. The names are arbitrary handles.

Real utterances come from BANKING77 and CLINC150. **The cross-domain policies are synthetic.** Two independent rules use the same texts while changing the correct answer. Within each 4 × 4 grid every row and column contains every outcome once. A single input cannot solve that balanced grid. Performance here is neither a public leaderboard score nor evidence of improved open conversation. Capabilities reside in a scoped external receiver. The base weights never change.

## 1 · Locked single-description study

Reuse the 7.1 operators and provide the new methods with the same additional grouping of interchangeable teaching texts. Each of four books has 384 observed cells out of 576. The new task tests absent cells using 416 reserved descriptions, 319 from official test inputs and the rest unused train texts. Two language panels, two books per panel, 384 questions per book, two label assignments give 3,072 readings per model. Earlier topic combinations have been studied, so this measures wording transfer on a familiar structure.

The original development comparison led to the mixed weights in the guide. Before opening new scores we locked a strict cutoff, verification on different texts, gain of at least five percentage points and zero regressions on fresh, practiced and replay cases. A wrong change includes wrong-to-wrong. Any wrong change blocks confirmation. Only the fourth book passed the hybrid single-view gate on either model.

| Model · backend | Original correct | Always repair | Fixed / lost if always | Gated correct | Gated fixes / losses | Conventional gated |
|---|---:|---:|---:|---:|---:|---:|
| Qwen · MLX | 1,866 | 2,764 | 1,017 / 119 | 1,985 | 121 / 2 | 2,064 |
| Qwen · PyTorch | 1,855 | 2,767 | 1,030 / 118 | 1,972 | 119 / 2 | 2,054 |
| SmolLM · MLX | 1,722 | 2,801 | 1,144 / 65 | 1,841 | 119 / 0 | 2,049 |
| SmolLM · PyTorch | 1,718 | 2,800 | 1,147 / 65 | 1,839 | 121 / 0 | 2,047 |

The gated gains on MLX were 3.87 points for each model. Descriptive 95% paired bootstrap intervals were 1.63–6.15 and 1.56–6.22. The conventional gate broke two and six fresh answers. The hybrid broke zero on 1,536 new readings of taught combinations. On 6,144 older readings it broke zero on Qwen and three on SmolLM on each backend. Both models failed the locked test.

We compared each method with the contemporaneous baseline. Original answers also changed between the archived 7.1 run and the current re-encoding in 19 Qwen and 20 SmolLM readings on MLX and 3 and 2 on PyTorch. Against the literal historical MLX decisions the single-input gate lost 2 and 7, respectively. Small numerical or batching differences can matter. Do not infer bitwise reproducibility from aggregate agreement.

### How much came from relational reconstruction?

All following scores are direct rankings before native attention, out of 1,536 MLX questions. Every new method gets the same teaching partition. The conventional method classifies utterances and fills missing cells from neighbors sharing verified response patterns. It uses no inverse update.

| Direct method | Qwen | SmolLM |
|---|---:|---:|
| 7.1 original | 933 | 857 |
| Grounded prototypes without conditional correction | 1,349 | 1,311 |
| Same prototypes with inverse correction | 1,383 | 1,399 |
| Neighborhood completion using projected features | 1,421 | 1,295 |
| Neighborhood completion using ridge | 1,380 | 1,393 |
| Neighborhood completion using mixed views | 1,382 | 1,403 |

The inverse update helps the **same** prototype operator. It does not beat every simpler alternative. The native always-repair route beat native ridge completion by 11 of 3,072 on each model. Intervals on those differences include zero. A separate recognition test with no synthetic policies used 755 unused banking texts and 768 intent texts. The mixed classifier got 695 and 755 on Qwen, 692 and 751 on SmolLM. Pure ridge got 683 and 755, 686 and 751. These are 24-way subsets of each corpus.

### Does finding a repair identify the mistake?

In direct probes we deliberately corrupted one stage after independent measurements. Count only cases correct before and wrong after. Exact means one sufficient singleton path naming the injected stage and a correct proposed answer. Recovered allows several plausible explanations.

| Injected error | Qwen exact / recovered / induced | SmolLM exact / recovered / induced |
|---|---:|---:|
| First input | 399 / 741 / 785 | 177 / 667 / 687 |
| Second input | 600 / 740 / 780 | 530 / 678 / 695 |
| Outcome keys | 755 / 876 / 933 | 706 / 823 / 857 |
| Switched operator with a trusted restoration available | 484 / 592 / 619 | 421 / 529 / 541 |
| Entire first observation replaced, including all its evidence | 0 / 24 / 785 | 0 / 13 / 687 |

The last line is an information limit. A coherent different input can look like an ordinary request. There is no reliable way to infer the intended original from that input alone. Switching only the response profile made the inverse prediction follow the other book on 1,002 and 1,023 of 1,120 questions where the policies differ. On natural errors in the controlled grid, 849 of 1,017 correct Qwen proposals and 988 of 1,144 SmolLM proposals had multiple minimal explanatory paths. The 16 probes identify possible repairs. A unique internal cause remains unproved.

## 2 · Exploratory corroboration

After opening the first results, we provided two additional aligned descriptions for each input and candidate. These are externally matched utterances of the same intent. They supply useful information. The first corroboration rule required agreement on the proposed answer. The same reference restatements recurred across splits in this phase. Treat it as a diagnostic.

- On the original fresh panel, the answer-agreement rule corrected 712 Qwen and 792 SmolLM readings without a regression on MLX. On PyTorch it corrected 719 and 794 without a regression.
- On 736 readings with additional new input wording, MLX corrected 169 and 148 with zero losses. Two groups lacked sufficient texts. Replacing the witnesses with an alternate relationship on the original fresh set yielded only 8 and 13 fixes while breaking 36 and 16.
- Older MLX readings still lost 2 and 3. All five shared one ambiguous transaction description. On Qwen the leading left concept varied across descriptions, with a primary weight near 0.395. On SmolLM one interpretation led on two descriptions but another led on the third. An identical answer had concealed conflicting concepts.

## 3 · Prospective test on separate topics

Before scoring a third panel we fixed a more specific check. Require that both input concepts and **all four outcome concepts** have the same unique winners across three descriptions, in addition to answer agreement. Both the hybrid and the conventional comparison have access to the same evidence. The same rule applies on both models.

The new panel excludes all 52 + 52 topic slots of the first two panels and excludes prior normalized study texts. We fit new maps on 928 utterances and two new operators with 1,536 verified triples each from 832 distinct descriptions. The split combines unused source texts and does not follow the official leaderboard partition. Development, confirmation and protection each use 156 different descriptions. Final new and practiced panels each use a separate 312. Each final panel includes six balanced topic groups × two wordings × 16 cells × two policy books × two label layouts. Restatements do not cross splits. Evidence is still shared within blocks.

| Model · backend | Original new | Authorized new | Fixes / losses | Matched conventional new | Original practiced → authorized | Practiced losses |
|---|---:|---:|---:|---:|---:|---:|
| Qwen · MLX | 346 | **576** | 230 / 0 | 574 | 369 → 589 | 0 |
| Qwen · PyTorch | 340 | **572** | 232 / 0 | 570 | 366 → 586 | 0 |
| SmolLM · MLX | 370 | 370 | 0 / 0 | 370 | 349 → 349 | 0 |
| SmolLM · PyTorch | 372 | 372 | 0 / 0 | 372 | 346 → 346 | 0 |

All denominators are 768. MLX Qwen improved by 29.95 percentage points with a descriptive interval of 22.53–39.58. The 2-answer difference over conventional has an interval of 0–0.78 points. Conventional got 599 on practiced Qwen MLX cases, 10 more than the hybrid. The answer-only gate failed Qwen confirmation. In SmolLM development, one common outcome description was assigned to a different concept in one view. That vetoed all 96 development questions in each book. SmolLM's unapproved stable proposals would have scored 605 on MLX with zero losses. They count as rejected. The more permissive answer-only gate passed SmolLM calibration and lost two correct new answers. **No policy passed across both models.**

The protected set checks newly phrased cases of taught pairings. It does not cover general skills like code generation. The operational next question is how to obtain genuinely independent evidence about a contested outcome description. A useful test would reserve multiple new candidate rosters and charge each clarification against an explicit review budget.

## Cost and uncertainty

The primary sweep on an Apple Silicon laptop used 32-example maximum native batches. Cached feature extraction for all original panels took about 8 seconds per model on MLX and 15–16 on PyTorch excluding model load. On 3,072 fresh readings, each route took 4.3–4.5 seconds on MLX and 7.2–7.5 on PyTorch after feature extraction. An active guard spends two receiver calls, an original-only decision one. A corroborated four-key request also reads 18 descriptions in place of six. These are measured batched research costs. Single-request latency is higher. The transfer sweep including fresh fits and all three native routes took 24.8 and 23.6 seconds on MLX, 49.4 and 43.8 on PyTorch. Earlier 7.1 fitting, dataset preparation, human labeling, acquiring restatements, packaging and the independent API checks are outside those times. No end-to-end equal-compute or speed claim.

Intervals use 10,000 paired group resamples, nesting both policies, aliases and wording variations. There are only twelve original or six new left-topic blocks, with shared candidates and context topics. These summaries are conditional on the chosen tasks. Backends are technical replications on identical material. Both snapshots are small base models. Results cannot establish general autonomous reasoning repair, a new law of learning or permanent weight improvements.
