# Open-vocabulary relational readout

Ask about a supplied English passage. A frozen language model drafts an answer and a lightweight reader ranks spans of the original text. It can preserve a quote, extract a different phrase or abstain. No application-provided names, answer list or peer records are required.

~~~python
import origami

with origami.autonomous("smollm2") as bot:
    passage = "The ferry left Pine Bay on Thursday. It arrived at Stone Harbor."
    answer = bot.read(passage, "Where did the ferry arrive?", policy="protect")
    if answer.action == "abstain":
        print("Insufficient support")
    else:
        assert passage[answer.start:answer.end] == answer.text
        print(answer.text, answer.start, answer.end)
    print(answer.draft, answer.control, answer.work)
~~~

Offsets are Python character indices with an exclusive end. They certify where the phrase came from. They cannot establish that it answers the question. The control dictionary includes suggested offsets even on abstention. Score margins are uncalibrated. In protected mode the diagnostic top span can differ from the preserved draft. Use the returned start and end for citations. Only set allow_abstain=False when an independent source guarantees that an answer is present.

## Right quote, wrong subject?

The experimental **bound** policy checks the subject and role together. It uses one frozen model generation and keeps the original draft available. No new fitting or activation edit is involved.

~~~python
import origami

records = (
    "Ash build tools: runner@1.8. Ash runtime tools: runner@2.1.\n"
    "Birch build tools: runner@3.0. Birch runtime tools: runner@3.2."
)
with origami.autonomous("qwen3") as bot:
    r = bot.read(records, "Which runner does Birch use at runtime?", policy="bound")
    print(r.draft, r.text, r.control["reason"])
    if r.start is not None:
        assert records[r.start:r.end] == r.text
    if r.control["proposed_unit"]:
        print(records[slice(*r.control["proposed_unit"])])
~~~

Here the requested row identifies **runner@3.2**. Swap the runtime values and the answer follows the record. Conflicting copies of the same field cause abstention. Use this for repeated, explicitly labeled records in an English passage. When you already have a structured database, look up the key directly.

- **Fields** recognizes one leading subject identifier, repeated labels followed by a colon or a repeated statement ending in a number. It can resolve numeric values, a named family of versioned identifiers and short text fields. The match uses words and delimiters. Missing keys, unresolved lists and conflicting values in a recognized layout can produce abstention. Keep abstention enabled.
- **Prose** gets a diagnostic. ORIGAMI measures how question tokens align with each clause at three model depths, combines those contrasts with word overlap, and solves a regularized least squares problem for the joint response. It also scores the same signals directly. A proposed unit can disagree with the quote. The returned answer still comes from **protect**. Check **reason**, **proposed_unit**, **direct_unit** when present, and **quote_in_unit**. None is a truth certificate.
- **Limits** include 2–64 units, simple punctuation splitting, no coreference or semantic negation handling, and partial support for identifiers. A mixed or unrecognized layout can take the prose path. Outside scope the policy falls back to protect. Applications requiring a unique field should accept only **unique_field** and verify the source. Use returned offsets for the answer, never the proposed evidence offsets.

In paired local checks, explicit field matching fixed mistakes on rendered inventory records. Automatically replacing quotes from the highest-ranked sentence lost accuracy on competing prose. That rewrite stays disabled. This mode is available through the Python reader. The four-way workbench comparison is unchanged.

## Compare the workbench readers

~~~python
with origami.autonomous("smollm2") as bot:
    results = bot.compare_readers(passage, "Where did the ferry arrive?")
    print("Original draft", results["protect"].draft)
    for name, result in results.items():
        print(name, result.action, result.text, result.start, result.end)
~~~

One instrumented generation supplies protect, relational, cosine and pointer. Every result carries the same model work. Count it once. Comparing policies costs extra local scoring. Use **read** for a single policy. The comparison always permits abstention. The draft and selected text can disagree, including after the draft explicitly declined to answer.

## Limits

One supplied passage, at most 1,024 passage tokens, 128 question tokens and the session context ceiling including a short demonstration prompt and a 12-token greedy budget. A newline after content or EOS can stop decoding early. Supports Hugging Face fast tokenizers with consistent offsets and the local SmolLM3 and LFM3 MLX tokenizers. Use plain text with lexical content. The reader does not guard against prompt injection. No cross-passage retrieval, KV reuse, parameter updates or persistent writes occur in the read call. Drafts and traces can contain sensitive data.

Candidates contain one to 16 consecutive word units up to 32 model tokens. The boundary rule handles selected currency symbols, apostrophes and hyphens. Long, discontinuous, mathematical and punctuation-heavy answers may be missed. The protected mode can also preserve a contiguous draft quote outside the candidate list. Comparison uses normalized words. The output is always an exact substring or empty. This alpha has no general reliability guarantee for unsupported or unanswerable questions.

## What the measurements do

For every passage token and generated step the reader observes the state immediately before prediction at three decoder depths. The question words are separately compared to states after reading source tokens. The model also supplies scores for the source tokens at each generated step. These scores describe alternatives under the original greedy prefix. They do not measure complete alternative continuations under teacher forcing.

One instrumented generation provides all measurements. No extra generation, backpropagation or modification of internal activations occurs. A small shared supervised linear profile is fitted separately on public training questions. It supplies the same coefficients across the five checkpoints. Inference requires NumPy and the model backend. The complete system has seen calibration examples.

| Policy | Measurements or rule |
|---|---|
| lexical | Boundaries, position, capitalization, type, and local query overlap |
| pointer | Lexical features plus draft overlap and conditional token scores |
| cosine | Pointer plus ordinary alignment between source, question and decoder states |
| static | Cosine plus passage-centered similarities |
| relational | Default experimental reader. Adds movement between consecutive states, cross-layer dispersion and competition across source positions |
| protect | Preserve a verbatim draft, otherwise require source support. Overriding an empty draft also requires agreement with cosine and a runner margin of at least one |
| protect_cosine | Same preservation rule using cosine checked against pointer |

The calibrated policies deliberately acquire the same measurements to support matched ablations. Lexical scoring could avoid model inference entirely in a standalone implementation. A native-only deployment can avoid instrumentation. The relational policy subtracts the passage mean at each measured depth and standardizes alignment across source positions to reduce shared responses. Removing or misaligning that information tests different hypotheses. A component can influence the result even if simpler features predict equally well.

## Reproduction

Use an empty private directory with train-v2.0.json and dev-v2.0.json from the [Stanford Question Answering Dataset](https://rajpurkar.github.io/SQuAD-explorer/). No benchmark text, model files or private activations are bundled. The supplied coefficients were fitted on a 64-question training sample. The held comparison is a subsample of public development data and is not an official test score.

~~~sh
d=/path/to/private-directory
ex=examples/portable
python "$ex/document_sample.py" "$d/train-v2.0.json" fit "$d"
python "$ex/document_sample.py" "$d/dev-v2.0.json" held "$d"
for split in fit held
do
  for model in smollm2 qwen2.5 qwen3 smol lfm
  do
    python "$ex/document_checks.py" collect "$d" "$split" "$model"
  done
done
python "$ex/document_checks.py" predict "$d"
python "$ex/document_score.py" "$d"
~~~

The optional fit subcommand in document_checks.py requires SciPy. It writes profile.json for inspection. Prediction uses the bundled coefficients. The harness saves sensitive text and reduced model measurements locally. Multiple annotations share mass in a regularized conditional softmax over spans. Unsupported boundaries use the closest overlap for fitting only. The abstention threshold for each policy matches the pooled training-null fraction. Evaluation uses unchanged reference strings and resamples whole articles with all model outputs together. Later policies evaluated on these same public fixtures count as development evidence.

Dataset and benchmark credit goes to Pranav Rajpurkar, Robin Jia, Percy Liang and the SQuAD contributors. See [Know What You Don’t Know](https://aclanthology.org/P18-2124/). Source questions and articles retain their respective licenses.
