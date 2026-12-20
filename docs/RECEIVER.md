# Autonomous receiver control

For short questions involving a named intermediate entity, compare how the model responds to the same facts, a parallel set of facts and two presentation orders. This opt-in experiment leaves ordinary chat unchanged.

~~~python
import origami

with origami.autonomous("smollm2") as bot:
    bot.remember("The Amber kiosk employs Alice. The Pearl kiosk employs Hugo.")
    bot.remember("Alice works in Paris. Hugo works in London.")
    question = "Where does the employee of the Amber kiosk work?"
    cheap = bot.answer(question, policy="short", extract=True)
    trial = bot.answer(question, policy="adaptive", extract=True)
    print(cheap.text, trial.text)
    print(trial.action, trial.evidence, trial.control, trial.work)
~~~

Use one conversation per runtime. Pass observations and questions as ordinary strings. No calibration data, expected answer or choices are inputs. Keep the evidence visible to the user. An intervention can damage a correct answer.

## Scope and decisions

The existing two-record graph selector uses lexical overlap. This path ignores the chat reranking, steering and prefix cache options. For an English what, where, which, when or in-which question, the frame builder looks for a unique capitalized bridge, one named anchor mentioned in the question, and another pair with matching anchor syntax and a shared first predicate word. Here the bridge is Alice. The controller substitutes the peer's terminal fact to construct a hypothetical fact about Alice working in London. It never adds that sentence to memory.

This heuristic can choose the wrong relation, particularly with pronouns, mixed predicates, ambiguous names or updates outside the revision parser. Use trusted observations. Some negations and uncertain statements block a match. Detectable conflicting slots trigger clarification. Missing peers, unsupported queries and most other situations use ordinary direct generation. The fallback still respects the output cap and can be incomplete. Check the action and reason. No follow-up, weight update or automatic retry occurs.

## How the change works

For a supported frame, let a and b be the two factual orderings, c and d the corresponding substitutions. Measure the normalized hidden state immediately before the output projection at the last prompt token. Let

~~~text
s = ((a - c) + (b - d)) / 2
P = projection perpendicular to span(a - b, c - d)
p = P s
delta = gain * (s dot s) * p / (p dot p)
~~~

Before clipping, this is the minimum-length vector satisfying both zero inner products with the order directions and the prescribed dot product with s. Any feasible vector has the same component along p. Other orthogonal components increase its norm. This protects only the two measured directions. It gives no guarantee about the answer or unrelated knowledge.

Support is squared residual length divided by squared signal length. Below 0.05, or for negligible signal, skip the inverse write. Adaptive also requires cosine agreement of at least 0.25 between the two factual changes. Gain defaults to 1 and the norm cap to 22% of the factual state. Diagnostics describe the intended change before backend rounding. The first token sees the change and later tokens see its prefix. No previous layer or KV state is rewritten. With a linear head the perturbation is algebraically equivalent to a data-dependent combination of output scores up to precision effects.

| Policy | Supported frame | Prompt evaluations |
|---|---|---:|
| direct | Ordinary chat formatting with selected facts | 1 |
| short | Brief prompt alone | 1 |
| preserve | Same brief prompt with a zero write | 4 |
| pool | Move halfway toward reversed order, subject to cap | 4 |
| contrast | Add mean factual contrast, subject to cap | 4 |
| inverse | Project away order directions | 4 |
| reverse | Negate the inverse control | 4 |
| adaptive | Inverse with agreement gate | 4 |

The four-read controls intentionally use the same measurements for attribution. A production order average could use two. Work counts are per request. Each stored observation also has acquisition cost. Use bot.work to include acquisition. Times depend on model and hardware.

Default generation uses up to eight greedy tokens. The extract option caps output at one token and selects the highest-scoring complete word token from the factual terminal sentence, allowing common case and space variants. It includes distractors and function words, with no access to the expected answer. Only use it when a one-token extractive response is appropriate. The original spelling is returned. Multi-token answers may be impossible. Inspect first_piece to see the unrestricted choice. Missing frames use direct generation and a missing complete token leaves the raw choice intact. The direct policy does not accept extraction.

## Reproduce locally

Run from the repository root with the installed package and existing checkpoints. All inputs are artificial. Each file holds unscored predictions. Use an empty output directory.

~~~sh
mkdir receiver-runs
for model in smollm2 qwen2.5 qwen3 smol lfm
do
  python examples/portable/receiver_checks.py "$model" > "receiver-runs/$model.jsonl"
done
python examples/portable/receiver_score.py receiver-runs/*.jsonl
~~~

The paired examples deliberately isolate the receiver by using known recoverable chains. They test neither arbitrary language nor retrieval coverage. Each pair swaps the first link with the same question and same terminal sentences. The last six templates contain both possible answers in each terminal. Score extraction exactly ignoring case. The unrestricted first token is taken from the same execution. The separate five-token generation metric counts a target mention without its rival. It can count a fragment or a negation. Do not add these executions together as independent trials.

## Aligned substitutions

Use `bot.answer(question, policy="short", extract="changes")` when the task specifically asks for a value that varies between parallel records. This compares aligned words in the factual and hypothetical terminal sentences. Only changed values can be returned. With one changed word the restriction can supply the entire answer on its own. With two swapped values the model must still decide which relationship matters. Test the one-read version first. Substitute `policy="adaptive"` to apply the projected change.

This mode abstains with empty text on missing frames, unequal word counts, no changes or incomplete single-token coverage. Conflicting fields trigger clarification. Always inspect the action. Matching word counts do not guarantee semantic alignment. Do not use this option for paraphrases, unanswerable questions or open-ended conversations.

The second fixture puts two values in both sentences, swaps the anchor and asks about each role. Run the same loop using receiver_roles.py, a separate output directory and receiver_roles_score.py. The lexical comparison splits on and/but, then counts query overlap per clause with ties going to the first. The complete profile requires all four answers. The templates, prompts and question order are public, so future changes evaluated here should be treated as development results.
