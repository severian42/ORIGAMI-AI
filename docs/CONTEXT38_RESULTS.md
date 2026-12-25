# Contextual Relational Synthesis · two frozen models

**A reader can recover the latest update from one prompt. Four related prompts reveal other distinctions. We found no advantage over a matched ordinary probe.** On these templates a small text-only system could also recover all three language relationships. The longer navigation task remains open.

[API and math](CONTEXT38.md) · [Reproduction commands](../examples/context38/README.md)

## What changes the answer?

| Task | Change between two stories | Question held fixed |
|---|---|---|
| Records | Change which status comes last for each person | Is Frank's case open? |
| Roles | Swap who warned whom | Was Eric warned? |
| Keys | Switch which key opens each door | Can Sue open the east entrance? |
| Turns | Rearrange a route with identical counts of commands, adjacent pairs and triples | Does the route end east of its start? |

Each order pair contains exactly the same words, punctuation and token multisets on **both** tokenizers. There is one positive and one negative answer. Answering from counts alone forces identical decisions, so a deterministic binary reader gets 50% of individual prompts and **zero** complete pairs. Independent fair guesses would average 25% complete pairs. A second question asks about the opposite subject or direction. All four prompts form one statistical unit, called a world.

We used local Qwen3-1.7B (Q) and SmolLM3-3B (S) on MLX. The synthetic data uses 64 teaching, 32 development, 96 verification, 32 protection and 128 final worlds per task. Teaching and development use two phrasings. Verification and final use separate withheld presentations. New names or routes appear at evaluation. These are related templates, with no evidence yet for unrestricted documents or generated answers.

The unit for resampling was the entire world shared by both models, stratified by task. We used 10,000 paired bootstrap draws with equal weight by task and model. Descriptive 95% intervals condition on these fits. Task recovery required at least 60% with lower bound above 50% across the models. Extra value over ordinary ridge required at least two points with a positive lower bound. The gate separately selected whether to use a proposal before scoring the final panel. Ties count as failures. No test-set threshold fitting.

## 1 · Can the reader answer one prompt on its own?

Counts below are **complete order pairs out of 256** for each model and task. Both answers must be correct. The proposal sees each prompt separately, even when multiple prompts share a batch. The incumbent uses the better development choice of raw or calibrated label scores. The last column counts individual correct answers lost by the returned policy out of the incumbent's previous hits.

| Model · task | Incumbent | Proposal | Ordinary | Static | Text | Gate | Returned | Lost |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Q · keys | 31 | 145 | 180 | 120 | 0 | verification, protection | 31 | 0/287 |
| Q · records | 0 | 256 | 256 | 256 | 256 | **use** | 256 | 0/256 |
| Q · roles | 43 | 39 | 39 | 0 | 0 | protection | 43 | 0/298 |
| Q · turns | 0 | 0 | 0 | 85 | 0 | verification, protection | 0 | 0/256 |
| S · keys | 0 | 2 | 2 | 128 | 0 | verification, protection | 0 | 0/256 |
| S · records | 65 | 229 | 229 | 256 | 256 | **use** | 229 | 14/303 |
| S · roles | 2 | 2 | 1 | 0 | 0 | verification | 2 | 0/257 |
| S · turns | 0 | 0 | 0 | 75 | 0 | verification, protection | 0 | 0/256 |

- Only records cleared the recovery and retention tests on both models. Q got 512/512 individual answers and 128/128 full worlds. S got 485/512 and 107/128. Across models, 485/512 pairs were correct (94.73%, 95% interval 92.38–96.88%). **S broke 14 previously correct final answers** despite losing none on protection.
- Both selected a linear ridge reader on the last matching clause. Replacing its addressed state with the other question's state reduced complete records pairs to zero. Restoring the channel restored predictions. This intervention diagnoses the separate reader. It does not show that the original generator used that state. Both static embeddings and text alone got every records pair right.
- The proposals averaged 28.71% on keys, 8.01% on roles and 0% on routes. Route item accuracy was 50%. The role question format change defeated several readers that looked strong during selection.
- Across tasks, proposal 32.86% versus matched ridge 34.52%, difference −1.66 points [−2.44, −0.93]. Both gated policies returned 27.39%, up from 6.88% for the incumbent. Static features reached 44.92% before gating, including some success on routes. Shuffled supervision gave 4.15%. The paired loss versus the same recipe with ordinary loss differed by +0.24 points [−0.49, +0.98]. There is no demonstrated benefit from that loss.

## 2 · What if two questions distinguish two possible assignments?

The four-prompt follow-up reused the initial teaching and development data. Verification, protection and final worlds were generated afresh after examining study 1. The follow-up is exploratory. Each method now receives the same four prompts and the one-to-one matching constraint. A raw score interaction is the incumbent. Read every number below as **assignments out of 128**, with one independent binary decision per world. Chance is 64. Do not compare these percentages directly with complete-pair rates above.

| Model · task | Incumbent | Proposal | Ordinary | Static | Text | Gate | Returned | Lost |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Q · keys | 70 | 126 | 126 | 0 | 0 | verification | 70 | 0/70 |
| Q · records | 71 | 99 | 107 | 0 | 0 | verification | 71 | 0/71 |
| Q · roles | 47 | 114 | 116 | 0 | 128 | **use** | 114 | 3/47 |
| Q · turns | 52 | 65 | 65 | 0 | 0 | verification, protection | 52 | 0/52 |
| S · keys | 98 | 120 | 97 | 0 | 0 | sufficient, verification | 98 | 0/98 |
| S · records | 107 | 103 | 95 | 0 | 0 | **use** | 103 | 19/107 |
| S · roles | 123 | 68 | 76 | 0 | 128 | verification | 123 | 0/123 |
| S · turns | 62 | 70 | 68 | 0 | 0 | verification, protection | 62 | 0/62 |

- Proposal accuracy reached 96.09% on keys [93.36, 98.44], 78.91% on records and 71.09% on roles. Routes scored 52.73% [46.09, 58.98]. The key proposals were **both rejected**. Q improved from 62 to 68 of 96 on verification, below the evidence threshold. S already passed the sufficiency threshold on development and improved from 95 to 96 on verification.
- Q roles improved from 47 to 114. S records fell from 107 to 103, fixing 15 and losing 19. The latter is a concrete preservation failure on a different format. A successful check on familiar examples cannot certify all future inputs.
- Proposal 74.71% versus matched ridge 73.24%, difference +1.46 points [−0.49, +3.52]. The gated policy scored 67.68% versus raw 61.52% (+6.15 points [4.49, 7.81]) and ordinary gated 70.61% (−2.93 points [−4.59, −1.17]). All four retained proposals across both studies used the ordinary linear branch. The direct interaction branch by itself scored 72.46% versus 74.51% for the shared ordinary settings.

## Could simple text operations explain this?

The original text features included word order, position and overlap. In the follow-up the selected text reader solved roles and tied elsewhere. Static interactions tied throughout. **After seeing these results**, we built a stronger text-only reader that compares the questions to find their distinguishing terms. It selects position, last mention or a shared-term join by development performance. A small ridge classifier uses the resulting contrast. It got 128/128 each on roles, records and keys and tied on all 128 routes. This retrospective check identifies a shortcut and needs a fresh evaluation for an unbiased accuracy estimate. The three language tasks cannot establish that a neural representation was necessary.

## Audit and cost

- The main and ordinary searches each received 84 settings on the same seven representation choices and two kernel types. Ordinary got extra regularization values in place of the second objective. Feature capture was shared. This matches model exposure and trial count, without assuming equal wall time. Each study processed 7,168 prompts per model including fitting and verification.
- On one M4 Max, the initial capture took Q 72.3 s and S 141.3 s (270,288 padded positions each). The follow-up took 73.3 s and 146.1 s (277,584 each). MLX peak allocations across captures were about 4.02 and 6.68 GB. Additional measured fitting and selection across the four tasks including controls took about 3.7 s per model initially and 1.8 s in the follow-up. These observations exclude audit, replay and development runs. They are not end-to-end latency benchmarks. Each retained linear proposal stored 32,768 numeric bytes, excluding model and reporting overhead.
- We caught false differences from cancellation during development before opening outcomes. The corrected comparison treats margins within 1e−8 of zero as ties. We refit the full comparison. The scripts record predictions before gates and gates before final scores. A separate scalar recount checks world labels and decisions. The audit shares input files and is not external replication.
- Use the simplest validated reader for structured records. For broader claims, first test a fresh family where last mention, word position and shared-term joins all predict the wrong answer on balanced controls.
