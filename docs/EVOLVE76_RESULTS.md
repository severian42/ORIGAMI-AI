# Evolve 7.6 · What should still be true on the next order?

**Both local models learned a useful distinction between temporary and lasting requests. Neither was safe to trust with unattended writes.** A shared preference update changed answers on unseen questions about other accounts. A follow-up with separate numeric versions preserved those answers and retained most of the improvement.

[Mechanism and integration contract](EVOLVE76.md) · [Reproduction scripts](../examples/temporal76/README.md)

## 1 · Read the message without a verifier

The temporal readout receives text and an exchange vocabulary. It predicts responses assuming either initial preference at three times. Full credit requires all six responses including destination, start and expiry. The application provides the space of possible time courses and an order counter. The model learns which path to take. These are supervised binary decisions on fictional shipping requests. The models do not generate the labels, dates or truth.

We used frozen base Qwen2.5-0.5B and SmolLM2-360M, Apple MLX primary and PyTorch on the same machine as a technical check. The lesson contained 148 authored messages. Another 42 selected features, ridge strength and abstention settings. Development scores of 41 and 40 are selection results. Challenge messages and their keys were separated, with settings frozen before scoring. One team authored all the wording.

| Receiver | All six right /120 | Matched /64 | Once and permanent both right /16 | All four right /16 | Harder wording /20 |
|---|---:|---:|---:|---:|---:|
| Qwen MLX | 93 | 50 | 10 | 7 | 11 |
| SmolLM MLX | 96 | 52 | 11 | 10 | 13 |
| Qwen PyTorch | 94 | 50 | 10 | 7 | 12 |
| SmolLM PyTorch | 97 | 52 | 11 | 10 | 14 |

The matched panel holds the destination and request stem fixed within each of 16 families, and changes the lifetime four ways. The other 56 include 12 regular, 12 uncertain, 12 unrelated and 20 harder contrast cases. A simpler descriptive count ignores direction and exact timing. Qwen classified **54/64** as temporary versus lasting correctly, SmolLM **56/64**. Deferrals count as misses. Among the 32 temporary cases that was 26 and 28 correct. Both identified 28 of 32 lasting cases. The stricter matched results above passed the preselected 75% bar and the requirement to solve both sides in at least half the families.

**Costly mistakes remain.** On MLX, Qwen proposed a lasting change on 6 of 39 temporary requests and SmolLM on 4. Counting every wrong durable proposal, including a wrong destination or start time, gives 9 and 6 respectively. Exact durable hits were 28/41 and 31/41. Both misread “Change my destination to the store today, leaving my profile alone.” Zero false writes was required for unattended admission. Both failed.

## 2 · How much needed the relational readout?

| Method on MLX | Qwen exact /120 | SmolLM exact /120 | Qwen matched /64 | SmolLM matched /64 |
|---|---:|---:|---:|---:|
| 7.6 | 93 | 96 | 50 | 52 |
| Flat augmented ridge with the same measurements | 92 | 93 | 46 | 50 |
| Word and neighborhood features alone | 79 | 79 | 45 | 45 |
| 7.5 with every override expiring after one | 49 | 50 | 13 | 15 |
| 7.5 with every override permanent | 47 | 47 | 11 | 13 |
| Exactly right today, assume one-off | 61 | 61 | 16 | 16 |
| Shuffled supervision | 14 | 17 | 3 | 5 |

The flat alternative has native state measurements, swap augmentation and signed neighborhoods. It learns an 11-class joint decision. The temporal variant separates the invariant scope from the signed endpoint. Both select on the same development score, penalizing wrong durable proposals four times and wrong short overrides once. Qwen selected the native scope features alone with no auxiliary path score. SmolLM selected extra lexical features and a replacement-pattern score. Both use signed lexical context for the choice. The flat comparator shares ORIGAMI measurements, so the small gap isolates only the additional readout structure. The 7.5 comparison gives the older controller no new supervision.

On matched families the paired advantage over flat was +6.25 percentage points for Qwen and +3.13 for SmolLM. Descriptive 95% family bootstrap intervals were [0, 12.5] and [−6.25, 10.94] points with 10,000 draws and seed 7601. **No clear unique advantage over that classifier.** The lexical baseline uses substantially less compute. The scores support teaching temporal outcomes over blindly repeating today's choice. No claim of a new general temporal reasoning algorithm follows.

## 3 · What the preference weights actually learned

We loaded the first two common approved 7.4 skills per model, each holding 16 fictional accounts. The third cohort had no accepted SmolLM skill. This is conditional on successful earlier training. In each cohort four accounts switched permanently, four received exceptions and eight were untouched. These are sequential reuses of matched wordings with the requested choice set opposite the old one. They are not a second independent language benchmark.

Predictions were recorded before the simulated authority was opened. The checker tested scope, account, event, target and effective time and could only veto. It could not repair a wrong prediction or supply a missing one. Six of eight true changes reached training per model. On MLX the checker blocked three wrong Qwen proposals and two wrong SmolLM proposals in the 16-event sequence. No wrong change was accepted. A real application must supply its own trustworthy verifier.

For each qualifying revision, fit a delta to ten renderings, check one different rendering, protect 15 other accounts and eight general prompts, and supply 150 other-account training renderings as anchors. A plain solve and a projected solve measured the same rows under the same acceptance policy. Plain ridge changed protected outputs on all six attempts per model and retained nothing. Projected ridge admitted six Qwen changes and five SmolLM changes. This comparison concerns this specific solver and gate. An authenticated key-value table would be the simpler exact reference for a known structured preference.

In a fresh process with no evidence, event history, answer table or retained cache, six unfamiliar phrasings per account tested the resulting shared skill. Changes are scored over **all** eight target accounts including missed or refused updates. The other 24 supply 144 retention questions. The last column compares unrestricted top tokens with the prior skill active for 128 previously used unrelated messages in each of two contexts.

| Shared skill | Changed /48 | Unchanged correct /144 | Old correct lost | Old wrong fixed | Unrelated top tokens changed /256 |
|---|---:|---:|---:|---:|---:|
| Qwen MLX | 7 → 32 | 123 → 114 | 14 | 5 | 58 |
| SmolLM MLX | 3 → 28 | 128 → 127 | 9 | 8 | 34 |
| Qwen PyTorch | 8 → 32 | 128 → 118 | 12 | 2 | 71 |
| SmolLM PyTorch | 7 → 27 | 125 → 131 | 4 | 10 | 31 |

Even a net improvement can hide losses. All required training checks passed on retained edits, yet **the shared update failed the no-forgetting criterion**. Unrelated drift measures changed outputs, not necessarily incorrect ones. Ordinary routing that bypassed the adapter had zero drift.

## 4 · Engineering follow-up after seeing those losses

We then repeated the episodes with a fresh branch per accepted account. The application routes by authorized identity and version. It stores no destination in the branch selector. Each branch holds one trained rank-one input vector, about 19.7 kB for Qwen and 10.5 kB for SmolLM. The parent is pinned. Only the targeted account can select the branch. This is an exploratory fix, with unchanged forecasting and verification settings and four extra phrasings authored after the first study.

| Isolated reader | Same six forms /48 | Extra four forms /32 | Previously correct retained across ten forms | All unchanged-account readouts identical |
|---|---:|---:|---:|---:|
| Qwen MLX | 7 → 31 | 5 → 21 | 204/204 | 240/240 |
| SmolLM MLX | 3 → 27 | 2 → 17 | 209/209 | 240/240 |
| Qwen PyTorch | 8 → 32 | 5 → 21 | 210/210 | 240/240 |
| SmolLM PyTorch | 7 → 30 | 2 → 16 | 203/203 | 240/240 |

Each entry compares equal per-subject prompt batches. Reload and rollback restored the full prior readouts on every tested account. Isolation preserves old mistakes too. The numerical result concerns **routing to unchanged parameters**, not a shared model that has learned never to forget. The test did not cover other capabilities within the edited account or multiple overlapping edits for one user.

## Cost and decision

On MLX the fitted temporal artifact was about 585 kB for Qwen and 614 kB for SmolLM. Teaching and selecting consumed 5,070 / 5,844 non-padding tokens and 0.90 / 0.67 seconds after 10.51 / 1.49 seconds of model setup. Reading the 120 messages in two views took 3,670 / 4,186 tokens and about 0.43 seconds each after load. Matched classifier controls replayed the shared features, with separate fitting times. Isolated training trials including startup, vetoes and verification took 4.72 / 3.14 seconds and 10,548 / 11,102 tokens. Cold branch checks took 3.82 / 3.42 seconds and 15,772 / 16,166 tokens. These are local single-run timings with cache effects, not speed comparisons. They exclude the existing 7.4 and 7.5 training and human preparation of the verifier.

Use this for **review and controlled versioning**. If a trusted database already contains the final answer, query it directly. The next useful test is a sequence of changes for the same person, including overlaps, expiry and ambiguous timing, with separately authored messages and independently recorded outcomes. Test other tasks within that person's branch before expanding its scope.
