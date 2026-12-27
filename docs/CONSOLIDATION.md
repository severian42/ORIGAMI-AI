# NEXUS 1.2 · Relational invariant consolidation

A request says “Previous rider A. Current rider B. Reserve the pickup.” The model needs to book B. Change “current” to “previous” and “previous” to “current”, and the model should book A. Add “Dispatcher C” and the answer should stay the same.

Give Evolve a set of related prompts and trusted answers. It will look for the variation your model handles least reliably, give it extra practice and try to retain a change only when independent development prompts support it. A local research preview for dense BF16 SmolLM3 and Qwen3 with tied full attention on Apple MLX. Models, prompts and checkpoints stay local.

[Small demo and reproduction](../examples/consolidation/README.md) · [Previous Homeostasis experiment](HOMEOSTASIS.md) · [Signatures](SYMBOLS.md#invariantlearner-methods)

## Define what must survive

Each family has a unique key and seven named views. Each view has **two** rows with distinct correct outputs. These are ordinary completions. The engine never inserts a list of alternatives during generation. The fixed names describe the test contract. You supply the actual meaning of the transformations.

| View | Constraint | Example task |
|---|---|---|
| `anchor` | Establish both outcomes | Exchange the names in an order |
| `wording` | Keep both anchor outputs in order | Rewrite the request |
| `roles` | Reverse the anchor outputs | Exchange former and current |
| `irrelevant` | Keep both anchor outputs | Mention an unrelated clerk |
| `composition` | Verify a multi-step action | Cancel the former booking and reserve the new one |
| `competing` | Use the query to distinguish two readings | Ask for the former or the current customer in an identical record |
| `uncertain` | Change the answer when decisive evidence arrives | Ask for clarification until a name is confirmed |

### Try the scorer without a model

~~~python
from origami import score_families

def pair(q1, a1, q2, a2):
    return [{"prompt": q1, "answer": a1}, {"prompt": q2, "answer": a2}]

g = {"key": "ticket-17", "views": {
    "anchor": pair("Former A, current B. Assign.", "B",
                   "Former B, current A. Assign.", "A"),
    "wording": pair("B took over from A. Owner?", "B",
                    "A took over from B. Owner?", "A"),
    "roles": pair("Current A, former B. Assign.", "A",
                  "Current B, former A. Assign.", "B"),
    "irrelevant": pair("CC K. Former A, current B. Assign.", "B",
                       "CC K. Former B, current A. Assign.", "A"),
    "composition": pair("Former A, current B. List handoff.", "A to B",
                        "Former B, current A. List handoff.", "B to A"),
    "competing": pair("Former A, current B. Who left?", "A",
                      "Former A, current B. Who stayed?", "B"),
    "uncertain": pair("A or B. Owner unknown. Assign.", "clarify",
                      "A or B. B confirmed. Assign.", "B"),
}}
answers = ["B", "A", "B", "A", "A", "B", "B", "A",
           "A to B", "B to A", "A", "B", "clarify", "B"]
answers[4] = "B"  # Simulate missing one role change.
score = score_families([g], answers)
assert (score["exact"], score["pairs"], score["complete"]) == (13, 6, 0)
~~~

The scorer needs only the base installation. Supply responses in the table's order, two per view, then repeat for each family. A missing stop is represented by `None`. A full score requires every answer correct, including the request for clarification. A pair can be correct even when another view of the same case fails. The library verifies the label mappings, counts and normalized prompt separation. Only a domain verifier can tell whether your labels and transformations make sense.

## Train, inspect and return to an earlier round

From a checkout, run `python -m pip install '.[apple]'`. The following assumes your data are in the format above. The [runnable example](../examples/consolidation/demo.py) supplies all seven views.

~~~python
from origami import InvariantLearner, ConsolidationConfig, verify_consolidation

settings = ConsolidationConfig(steps=64, rounds=4)
with InvariantLearner(model_path, config=settings) as learner:
    record = learner.fit(
        teach, dev, confirm,
        rehearsal=rehearsal, guards=guards, folder="private-run"
    )
    print(record["history"])
    audit = learner.audit(unseen_families, guards=unseen_controls)
    print(audit["report"])
    learner.load("private-run", round_number=0)
    starting = learner.audit(unseen_families, guards=unseen_controls)

print(verify_consolidation("private-run"))
with InvariantLearner.open_run(model_path, "private-run") as learner:
    print(learner.generate(["Former A, current B. Assign."]))
~~~

- `teach` supplies the only new relationships used in gradients. `rehearsal` contains labelled practice for earlier skills.
- `dev` supplies the weakest transformation and helps choose the halfway or final update. `confirm` tests the proposed change with fresh live generations. Both sets influence selection and must remain separate from the final audit.
- `guards` are protected live prompts. A previously correct guard turning wrong vetoes the proposal, even if another guard improves. Supply rehearsal and guard rows as flat lists of adjacent distinct-answer pairs. Keep their prompts separate.
- Use 2–128 families in each development or training split, 1–128 in the audit, and 1–128 pairs per guard or rehearsal list. Prompts plus canonical answers must fit 256 tokens for cached training and development. Give the model a suitable completion prefix. Training prepends a space to a label and appends newline. Limit answers to 12 tokens including the stop. Live output is greedy, first line, stripped and case sensitive, with a 12-token budget and newline or EOS stop.
- Split by underlying case, source and template. A family key or normalized prompt reused across stages is rejected. New keys alone do not prevent leakage between paraphrases.
- Use a new private folder per experiment. Resume with the original inputs and configuration. A `STOP` file in the run folder requests a pause. The one-hour default timeout, free-space and active-memory checks are periodic. A crash between commits can leave an uncommitted partial round, archived on resume. Test a small example first.

## Why decisions differ

For a pair, let a and b be correct-token logit margins against the other response at their first differing token. The paired signal is (a + b)/2. The absolute shared preference is |a − b|/2. The weaker margin is their difference, exactly min(a,b). This is a useful receiver check even when a different token wins the full vocabulary. Both intended first tokens, the rest of the answer, and the stop must all work to solve a pair.

1. Rank the seven transformations on development families by pairs solved, weaker side, count correct and finally mean clipped margin floor. Ties follow table order. No development row or answer enters the optimizer.
2. Practice two complete families, two extra pairs from the lowest-ranked transformation and two rehearsal pairs per update. The same adapter acts on every prompt. Each round restarts AdamW from the last retained weights with a decaying learning rate.
3. Use token cross entropy plus a smooth maximum over each family's 14 first-divergence penalties, `softplus(2 − margin)`. Temperature 3, default weight 0.12. This focuses gradient on difficult distinctions. It does not directly optimize exact text or guarantee invariance.
4. Check canonical full-vocabulary predictions at half and full training steps. Discard changes beyond the configured norm limit. The invariant gate scores gains in exact rows plus twice the pair gain, four times the full-family gain and twice the change in the weakest view's solved pairs. Veto lower aggregate accuracy, a lower minimum pair count, any broken complete family or loss of a protected answer. A tie retains the incumbent. Equal positive candidate scores favor the earlier candidate.
5. Try the best qualifying proposal on live confirmation prompts and guards under the same rule. A veto keeps the old state. Future practice follows the weakest development view of that retained state. It can revisit a persistent weakness. It cannot guarantee progress.

`objective="ce"` removes the family loss. `objective="shuffled"` exchanges alternating views across two training families inside the loss only. `focus="uniform"` randomizes the two extra views. `gate="accuracy"` uses positive exact-answer gain and the same live guard veto. These controls isolate different effects. The adaptive system and baselines can choose different checkpoints. Equal optimizer attempts need not take equal wall time.

## Evidence boundary

Every working checkpoint is experimental. The gate can lose answers inside partially solved families, and the identity of the weakest view can change. A protected skill can still fail on unseen inputs. Recheck actual generation on fresh examples and old tasks. Verification replays recorded decisions and checks checkpoint integrity. It cannot authenticate the author, validate a label, reproduce training from first principles or authorize deployment. Logs contain private outputs and confirmation targets. Keep them local.


## What happened on the two local models?

**The measurement and rollback workflow worked. The tested training strategies failed the complete-family criterion.** Treat the adaptive objective as experimental.

| Starting model | Rule | Answers / 1,120 | Correct pairs / 560 | Complete families / 80 |
|---|---|---:|---:|---:|
| SmolLM3 NEXUS 1.1 | Before training | 309 | 63 | 0 |
| SmolLM3 NEXUS 1.1 | Adaptive, two-seed mean | 452 | 88.5 | 0 |
| SmolLM3 NEXUS 1.1 | Conventional, two-seed mean | 562 | 138 | 0 |
| Qwen3-1.7B | Before training | 0 | 0 | 0 |
| Qwen3-1.7B | Adaptive, one seed | 589 | 152 | 0 |
| Qwen3-1.7B | Conventional, one seed | 550 | 129 | 0 |

The 80 families are 40 synthetic scenarios tested with two different sets of names. Scores use greedy first-line generation. Qwen initially often produced prose or missed the stop. Its improvement includes learning the expected output format. The shuffled Qwen control reached 583 answers, so the adaptive result gives little evidence for the specific grouping. Every trained path lost some correct answers on the earlier 384-question panel. The initial NEXUS model got 243 right there, compared with 232 and 228 for the adaptive continuations.

One approval decision shows why measuring transformations matters. On the second SmolLM3 run a candidate improved from 71 to 72 correct confirmation answers, yet its fully correct rewording pairs fell from one to zero. The invariant gate kept the previous state. We did not evaluate that rejected proposal on the final test.

All comparisons used 256 attempted optimizer steps per path, equal batch sizes and common half/full checkpoint opportunities. The number of retained steps, prompt lengths and live confirmation calls differed. These are local experiments on controlled short tasks. They do not establish a speed advantage or reliable transfer across models. The [study scripts](../examples/consolidation/README.md) include the complete controls.
