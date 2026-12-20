# Receiver Predictive Control

Use this experimental mode to test whether a particular question needs an intervention. It handles two parallel observations with exchanged, single-token values in two clauses. It never updates the checkpoint or conversation and has no access to reference answers. Keep ordinary chat for open questions.

~~~python
import origami

with origami.autonomous("smollm2") as bot:
    bot.remember("The Cedar store employs Paul. The Birch store employs Rita.")
    bot.remember("Paul wears red indoors and blue outside.")
    bot.remember("Rita wears blue indoors and red outside.")
    result = bot.predict("What color does the Cedar store employee wear outside?",
                         policy="economy")
    print(result.text, result.action, result.control, result.work)
~~~

Use a separate runtime per conversation. Check the action before displaying the answer. Abstention returns empty text. A detected conflict requests clarification. Use trusted input. Profile traces can contain private observed words.

## What is predicted

The two allowed answers are obtained by aligning changed words in the factual and substituted terminal sentences. The named intermediate stays fixed in the substitution. The controller compares the first factual read with four-view mean contrast using the model's output scores. On supported examples both calculations see the same two extracted words and spelling variants. It predicts whether switching the answer would help, hurt or leave it unchanged. It does not know if either word is a correct answer. In particular it cannot infer that a question is unanswerable.

For each of the four views the controller observes selected word positions at one quarter, one half and three quarters of the decoder. It removes names, exchanged values, shared background words and some trailing alternatives. The last subtoken represents each retained word. For each depth it measures the difference between the strongest question-word match in each clause. A second estimate projects out within-word variation under assignment and order changes before comparing directions. The hybrid rule uses a stem overlap difference when nonzero and the average of both continuous estimates otherwise. Ties favor mean contrast. The signal is a preference, not a calibrated probability.

The main choice uses the greedy score of each word's best complete token spelling. For factual states A, B and substituted states C, D we add the clipped mean contrast (A − C + B − D)/2 to A in score space, taking the clip factor from the native final states. A linear decoder commutes with this combination in exact arithmetic. Native floating-point and quantized readouts may choose differently near ties. The older native baseline is rerun in the benchmark. No earlier hidden state or cache is changed by the binary decision. The edit count includes a change of selected answer. A ranked token does not increment the generated continuation count.

| Policy | Work on supported questions | Purpose |
|---|---|---|
| hybrid | Four prefills | Predict and select between preservation and contrast |
| economy | One or four prefills | Stop if the first answer agrees with a nonzero lexical preference. Forecast is unprobed on that branch |
| contrast, preserve | Four prefills | Matched controls using the identical profile |
| simple, cosine, first_view | Four prefills | Score without the nuisance projection, with or without lexical preference |
| lexical, confidence, order | Four prefills | Use stems, score gaps, or reversed order |
| align, align_four | One or four prefills | Select a changed word directly by native question-to-clause token cosine similarity |
| reconstruct | Four prefills and up to one extra head evaluation | Experimental bounded readout even if the first two decisions agree |

Use `bot.predict(question, policy="align")` for a direct read-only classifier. This bypasses the two-action choice. It can choose either observed word regardless of the original answer. A tie uses the first factual margin. The four-view version averages signed similarities before deciding, breaking ties with mean contrast. These modes return the action select and make no write. They require aligned records even when using only one model read.

The other named policies are research ablations. Do not deploy the intentionally reversed swapped control. The harness charges observation ingestion separately. Most ablations could run more cheaply in isolation. The economy path preserves the hybrid decision because both possible counterfactual outcomes would lead to the first answer whenever its early test passes. Hardware nondeterminism can affect close decisions.

## Bounded reconstruction

For a proposed word, find the smallest Euclidean change in the span of the three measured final-state differences from A. One spelling must exceed every rival spelling by at least 0.25 logit units. In a truncated orthonormal basis of dimension at most three, enumerate candidate active constraints and take the shortest feasible solution over spellings. Reject changes above the relative norm limit (default 0.22). Confirm that the actual native output head still prefers the intended word after rounding. If the check fails, preserve the original. This operation applies only to a restricted choice in the final readout. An independent classifier can select the same word without any intervention. The optimization estimates reachability and cost, not semantic truth.

## Boundaries and reproduction

Requires the default two-record selector and at most 64 active records. A unique named anchor, a single bridge, parallel syntax, and two coordinated clauses are required. Pronouns, multiple peers, unmatched token boundaries, longer answers or missing support can trigger abstention. Heuristic matches can be wrong. A word outside the pair cannot be produced. No general conversation, retrieval or long-horizon safety claims follow from these checks.

Run from the checkout with the installed wheel, local checkpoints and an empty output directory.

~~~sh
mkdir predictive-runs
for model in smollm2 qwen2.5 qwen3 smol lfm
do
  python examples/portable/predictive_checks.py "$model" > "predictive-runs/$model.jsonl"
done
python examples/portable/predictive_score.py predictive-runs/*.jsonl
~~~

The fixture uses 24 synthetic scenarios with two assignments and two questions each. It shares one employment construction across settings. The scorer resamples whole scenarios across all five models. It compares independently executed hybrid, native contrast and reconstruction runs plus decisions replayed from the same measured profile. Classifier-only references can output either role directly. Comparisons on this released fixture are development checks.
