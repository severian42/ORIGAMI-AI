# Evolve 7.7 · Can the same person change their mind twice?

**Partly.** Qwen and SmolLM learned to interpret many updates and withdrawals. The event engine restored the intended earlier versions when it received the right events. Both language readouts still withdrew the wrong instruction in some cases. A correct rollback can also bring back a model that was wrong to begin with.

[Run the study](../examples/lifecycle77/README.md) · [Read the policy](EVOLVE77.md)

## What was measured

The local study used Qwen2.5-0.5B and SmolLM2-360M base. MLX was primary. PyTorch on the same machine checked implementation transfer. The two backends are technical replications. All records were fictional.

The readout learned from 210 requests. Another 63 selected settings and gated admission. Then a separate process classified 168 held messages without the answer key. The grader reused those predictions in 12 wording families, each with nine scripts and two endpoint orientations. That gives 216 histories and 1,104 checkpoints per receiver. **The 12 families are the comparison units.** Repeated instructions are not independent examples. One team authored the language, scripts and grading criteria.

Each decision used only the current message and prior history. The model predicted the operation and any explicit choice. The application supplied relative authority, time, identity and a hand-written policy. The history engine determined what was active. An exact checkpoint requires the right operation and, where applicable, the correct destination. A perfect history requires every checkpoint. Whether a native decoder can answer a question about a stored preference was measured separately.

## 1 · Read and manage a sequence

| Receiver | Correct intent /168 | Correct withdrawal /36 | Correct checkpoints /1,104 | Perfect histories /216 | Asked on conflict /96 |
|---|---:|---:|---:|---:|---:|
| Qwen MLX | 151 | 33 | 978 | 150 | 78 |
| SmolLM MLX | 148 | 32 | 970 | 142 | 78 |
| Qwen PyTorch | 151 | 33 | 978 | 150 | 78 |
| SmolLM PyTorch | 150 | 32 | 958 | 146 | 74 |

The policy reproduced all **216/216** reference traces when supplied with exact structured events. A perfect policy score on hand-written scripts says nothing about understanding a new message. Even correct abstentions can have the wrong explanation. On MLX only 72 Qwen and 56 SmolLM conflict checkpoints had an entirely correct instruction prefix as well as a request to investigate.

For example, both readouts mistook “Keep the newer one-off, discard the older one” for a request to withdraw the newer exception. The contrast between *keep* and *discard* mattered more than the age words.

### Perfect histories by comparison method

| Method | Qwen MLX | SmolLM MLX |
|---|---:|---:|
| 7.7 learned readout and history | 150 | 142 |
| Same model measurements, augmented flat ridge and history | 128 | **146** |
| Same readout with consequence term disabled | 148 | 142 |
| Lexical ridge and history | 96 | 96 |
| 7.6 readout with 7.7 history | 42 | 46 |
| Same 7.7 intents, keep only newest instruction | 16 | 22 |
| Shuffled fit labels | 0 | 0 |

Both passed our review-mode criteria of 75% correct checkpoints, half of histories fully correct and a ten-point advantage over newest-only history. The latter is a deliberately weak memory baseline. The 7.6 readout lacks withdrawal supervision. The strong flat alternative shares the same model measurements, endpoint augmentation and policy. Its settings were selected on development data with the same loss. The lexical comparison uses fewer resources.

Against flat, the complete-history difference was +10.2 percentage points for Qwen and −1.9 for SmolLM. Approximate paired 95% family bootstrap intervals were [−0.9, 23.2] and [−8.3, 2.8] points, respectively, with 10,000 resamples and seed 7701. Qwen selected the consequence term and gained two perfect histories over disabling it. SmolLM selected zero weight. The study supports keeping a structured history. It does not establish superiority of the additional learned geometry.

## 2 · What a verifier prevents

| MLX policy | Qwen wrong commitments | SmolLM wrong commitments | Qwen perfect | SmolLM perfect |
|---|---:|---:|---:|---:|
| Unchecked replay | 110 | 106 | 150 | 142 |
| Veto wrong mutations, continue | 54 | 70 | 154 | 140 |
| Check all non-ambiguous inputs, hold on uncertainty | 0 | 0 | 114 | 96 |

All rows use the same 1,104 checkpoints. A wrong commitment is an incorrect concrete override, standing decision or return to the stored default. The first row includes 76 and 72 wrong proposed mutations in the two models. In the second row the simulated checker vetoed 86 and 94 attempts. These counts differ because the evolving histories differ. A veto prevents an incorrect update but can leave an obsolete rule active.

The last row is an engineering follow-up after seeing those failures. A perfect simulated checker evaluated 598 Qwen and 580 SmolLM proposals. A rejected or uncertain message suspended subsequent answers without supplying a correction. Qwen made 640 concrete commitments and scored 784 total checkpoints correctly. SmolLM committed 600 times and got 744 checkpoints right. The zero-error result depends on that external checker and reduced coverage. The models did not attain the unattended-use criterion.

## 3 · Does the actual numeric skill come back?

We reused two separately approved 16-person courses from 7.4 and 7.6. The third original SmolLM course had failed approval. For the first four people in each cohort we changed the standing destination, scheduled a second change back, withdrew the second, then withdrew the first. The remaining 24 people supplied retention probes.

Every qualifying change attempted one projected rank-one update. A failed language check or training veto stopped that person's sequence. The verifier could refuse an event. It never replaced a wrong prediction. Each prefix was saved, reloaded in a new process, then queried with six new phrasings. A version ID selected numeric weights. The constrained answer came from the decoder's logits. There was no fallback to the stored destination.

| Mode | Completed first / second / first restored / parent restored, out of 8 | Correct answers at those four stages | Every answer right across all four stages |
|---|---|---|---:|
| Qwen MLX, verified structured | 8 / 8 / 8 / 8 | 35/48 · 37/48 · 35/48 · 37/48 | 0/8 |
| SmolLM MLX, verified structured | 6 / 6 / 6 / 6 | 32/36 · 29/36 · 32/36 · 31/36 | 1/8 |
| Qwen MLX, learned and checked | 7 / 7 / 6 / 6 | 34/42 · 31/42 · 29/36 · 27/36 | 0/8 |
| SmolLM MLX, learned and checked | 6 / 4 / 3 / 3 | 32/36 · 22/24 · 15/18 · 17/18 | 1/8 |
| Qwen PyTorch, learned and checked | 7 / 7 / 6 / 6 | 34/42 · 28/42 · 29/36 · 27/36 | 0/8 |
| SmolLM PyTorch, learned and checked | 6 / 5 / 4 / 4 | 32/36 · 26/30 · 20/24 · 21/24 | 1/8 |

The middle column is conditional on reaching the stage. The outer counts include every attempted person. On the first approved language-driven edit the parent had 11/42 and 5/36 correct on the same Qwen and SmolLM MLX cases. A second learned edit targeting the original destination did not necessarily recover the original computation. In contrast, **every completed withdrawal restored the saved version's entire measured response**, including score gaps and unrestricted first tokens. The unchanged accounts retained all 144 outputs per model, including 119 and 125 previously correct answers on MLX.

## 4 · Other skills belonging to the same person

The first structured change altered 16/48 unrelated unrestricted top tokens on Qwen MLX and 0/36 on SmolLM MLX. That difference alone does not measure correctness. A follow-up tested a different relationship for the same people with the same two choices. Examples supplied an explicit location for keys, a meeting, a receipt or equipment. Each of eight phrasings had a mirrored answer. We included every admitted first structured change, eight Qwen and six SmolLM accounts.

| MLX | Frozen | Prior shipping skill forced on | Revised shipping skill forced on | Lost / fixed relative to prior | Scoped bypass |
|---|---:|---:|---:|---:|---:|
| Qwen | 95/128 | 70/128 | 76/128 | 26 / 32 | 95/128 |
| SmolLM | 61/96 | 54/96 | 54/96 | 24 / 24 | 61/96 |

SmolLM's aggregate accuracy stayed fixed while 48 answers flipped correctness. Both models had substantial interference when an unrelated task used the shipping branch. Bypass restored every original measured response. Application-supplied task routing provided this protection. Autonomous discovery of that scope remains unproven.

## Resource record and interpretation

MLX Qwen and SmolLM readout files were 3.72 and 3.90 MB. Model setup took 10.40 and 1.48 seconds. Fitting and selection took 1.14 and 0.95 seconds, consuming 7,078 and 8,270 non-padding tokens. The 168 requests took 4,890 and 5,598 tokens in two views, 0.58 and 0.56 seconds after load. The matched controls shared a separate measurement replay. The two weight-study arms including vetoes took 50,286 and 45,672 tokens and 11.62 and 9.38 seconds. Fresh reads took 14,984 and 12,414 tokens and 4.59 and 3.65 seconds. The extra interference probes used 9,152 and 6,880 tokens. These local single runs are sensitive to caching. They exclude prior parent training, human authoring and the cost of a real external verifier. No equal-wall-time speed claim is supported.

Use the library for reviewed changes, task-specific numeric versions and verifiable rollback. If structured records already give the required answer, the event policy alone is simpler and exact on these scripts. The highest-value next test is **recognizing which relationship is being requested for the same person**, before activating any learned branch. Include conflicting domains that share the same answer vocabulary and new authors.
