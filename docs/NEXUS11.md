# NEXUS • Generalized Bounded RSI

**11.1 follow-up** · When one shared update helps some questions and hurts others, [measure its switching thresholds](ISOLATION111.md) before qualification.

Give a local model a question your application can grade. Teach it what changes the answer. Then see if it learned enough to handle new cases and whether the last change broke a previous skill.

**11.0** · [Study results](NEXUS11_RESULTS.md) · [Run the experiment](../examples/nexus11/README.md) · [Method signatures](SYMBOLS.md#nexus-methods)

## Five minutes with the code

From the checkout use Python 3.12 in a new virtual environment.

~~~bash
python -m pip install origami-local==11.4.1
python examples/nexus11/demo.py
~~~

This first example uses an intentionally transparent two-dimensional sensor with a faulty decision rule. The script prints the mistake, the gate, the corrected answer from a fresh reload, and the original mistake after rollback. No checkpoint or downloads at runtime.

For real weights choose the extra that matches your platform. Point MODEL at a supported local safetensors directory. The command creates a new private folder. SQLite owns the inventory records, answers each question and checks four new pairs after training.

~~~bash
python -m pip install 'origami-local[apple]==11.4.1'
python examples/nexus11/local.py "$MODEL" my-local-run --backend mlx
~~~

Use `.[hf]` and `--backend hf` for a supported dense Transformers model. Set the two explicit token strings on `Nexus.local` if the default space-prefixed no and yes merge with the prompt or split into multiple tokens. The first token means no. The second means yes.

## How the three pieces work together

| Piece | What the developer supplies | What runs |
|---|---|---|
| Compiler | An iterable of named, disjoint scenario groups, or an adapter for raw events | Groups opposite cases, assigns missing splits deterministically, checks duplicates, calls the application for truth |
| Inference | A local MLX or Hugging Face model, or a reader that returns a representation, two token scores and the best other score | Reads one question with no task ID, applies the shared correction if approved, can defer on a small margin |
| Train | A versioned yes/no verifier, review and work limits, cases worth protecting | Rehearses weak examples, fits the shared receiver, tests one nominee and keeps or reverses the update. Accepted evidence can also enter the separate generative Evolve trainer |

For an inventory example build one question just below the restocking level and one exactly at the level. A model that always says yes gets one correct answer and **zero** complete pairs. A useful skill has to change its answer at the right boundary.

~~~python
from origami.api import Nexus
from origami.nexus import Budget, Limits

# verify(prompt, answer) returns a Python bool from an independent application.
# make_pair(event) returns the two questions. Each event has skill and group.
with Nexus.local(model_path, verify=verify, version="stock-v1",
                 budget=Budget(rounds=3, reviews=4, rehearsal=12),
                 limits=Limits(max_reads=300, seconds=900)) as n:
    n.learn(protected_pairs)
    receipt = n.investigate(events, contrast=make_pair)
    print(receipt["decision"], receipt["reason"])
    print(n.decide(new_prompt, min_margin=0.25))
    print(n.read.stats())
    pin = n.save("private-session.json")
~~~

Use a separate application account or isolated immutable data for verification. The checker must admit exactly one answer. Ambiguity defers the investigation. Contradictory supplied corrections raise an error before any model read. The library cannot establish that a checker is independent, reliable or complete.

### Already have corrections?

Use `Nexus.compile(rows, adapt=...)` with a list, generator or Hugging Face Dataset. Each mapped row supplies skill, group, an optional role and either two cases or one case to combine with a second record. A case is a prompt or request with a correction, outcome or answer. Outcomes can be booleans. A document can accompany the prompt. A conversation can supply one user turn and an explicit correction. Multi-turn history and raw files need a mapping to a self-contained question. Keep private context out of public artifacts.

Choose roles deliberately. Teaching and practice are authorized training data. Development selects a candidate. Check admits or blocks it. Register protect groups separately first. Leave test data outside. With no roles supply at least four groups per skill. The compiler assigns whole groups across teach, practice, dev and check. Keep variants of the same underlying incident together and split upstream by customer, document, time or source when necessary. Exact normalization cannot detect paraphrases or similar documents.

1. Call `n.plan(rows)` for upper bounds on the work of one labeled lesson. Keep the compiled list if your input is a one-shot iterator.
2. Call `n.learn(rows)` once per skill. An affordable verified pair without validation evidence can enter exact memory. It has no effect on normal answers. Request it with `memory=True`. Incomplete gate evidence or insufficient reads can cause abstention. The default run never consults exact memory.
3. Inspect `n.history` to see attempted scales, examples, selected rounds, fixes and losses. Call `n.undo()` to revert the last event, including its practice and gate. Its groups and prompts remain ineligible for reuse.
4. Use `n.save(path)` for a private journal. Keep its returned SHA-256 digest in a separate trusted location. Use a new session with the same verifier, version, budget and model, then `n.restore(path, sha256=pin)`. This replays every event and can cost as many reads as the original. A changed check or numerical drift can block replay.
5. Call `n.qualify(test_groups)` once on a new panel. Supply at least four complete groups marked test for every skill, including a distinct protected skill. Each promoted skill must improve complete pairs over the frozen receiver and no correct response may be lost anywhere. Keep the results separate. A fresh journal replay requires fresh qualification. The library cannot prevent reuse from a separate process or earlier snapshot. After a pass, `n.save(path, serving=True)` exports only an approved decision vector and metadata. Load it the same way. It cannot resume learning. Exact recall and prompts stay out of it. Files are write-once. Pins guard against accidental changes given a trusted digest. They provide no proof of who wrote a file.

### Rollback and independent evidence

A rollback changes the receiver. It cannot make a test independent again. A private journal keeps a separate history of normalized prompt and group identifiers. Each exposure records the operation, parent revision and a transaction digest. A failed verification, interrupted read, declined review or rejected lesson still spends the submitted evidence once checking starts. Case and whitespace variations are matched using Unicode normalization, case folding and collapsed spaces. Keep every wording of an incident under one stable group ID. Supply a disjoint panel even if the weights returned to an earlier state.

- Save a **new** private checkpoint after each attempted operation, including failures and undo. Use one worker and keep the latest digest independently. A journal can retain exposure even after every model event has been undone. Raw active examples and hashed identifiers are sensitive. Keep journals private.
- This covers lessons, constructed contrasts, repair, discovery pools, format pilots, qualification and text course handoffs in the current session and its saved descendants. Planning and ordinary prediction calls are outside this log. Track manual previews, external experiments, earlier snapshots, parallel branches, restarts before saving and paraphrases with different IDs separately. For shared workflows, keep an independent registry and reserve evaluations before distributing them.
- Journals made before exposure tracking can replay for inspection, but cannot prove independence for a new qualification or text course. Re-saving does not restore missing history. For new certification, recover the original provenance outside the journal, rebuild from verified training records and use a genuinely new panel. Existing serving files remain loadable. Their pins cannot certify historical split independence.
- A passing qualification proves the configured checks on that sample. Specify absolute usefulness, required task coverage, critical losses and deferral costs for the application separately. Run `python -m pytest -q tests/test_nexus_exposure.py` from the source tree with the installed package to exercise rollback and the positive controls.

## Hand off to generative training

Open a supported text model with `text = Nexus.text(other_model, directory="text-run", backend="mlx")`. Use `course = n.course(text, test=fresh_test_groups, rounds=2)`. Call `text.inspect(course)` and then `text.evolve(course)` under your own resource limits. Release the first model before opening the next training job. Include explicit protection and enough data to satisfy [the text course contract](UNIFIED.md). Supply new groups marked test for each accepted skill. Earlier check groups, blocked lessons and recall-only records stay out of training. The evidence is reusable. Text adapters require their own verification and deployment decision. Inkling supports the frozen decision path only.

## What actually changes

For a final hidden state normalized to unit length x and token scores n and y, let b = y − n. Learn a single vector w with one number per hidden coordinate. The corrected gap is b + x·w. The corresponding two token adjustments are −x·w/2 and +x·w/2. This is a rank-one correction on the two decision scores. No next-token decoder blocks or embeddings change. The model need not see a skill ID, examples or another prompt when deciding. A lower score than some other token still allows a constrained answer. Check `beats_other_tokens` before making any claim about unrestricted first tokens.

In each fit, stack the normalized states and add their within-pair differences. The target residual for each side is ±4 minus its base gap. Apply the same subtraction to the targets for difference rows. For design A, target t and inherited anchor u, solve

~~~text
w = u + Aᵀ (A Aᵀ + 0.02 I)⁻¹ (t − A u)
~~~

The implementation uses a linear solve and caps the resulting norm at 60. Each round revisits pairs with low minimum signed margins. The current best fit influences which practice and replay groups enter the next fit. Development ranks proposals at three strengths. One candidate reaches the gate. It must improve complete pairs, avoid net new accuracy loss and keep every old gate or protected success. This check says nothing about unseen losses. Repeat independent tests before deployment.

## Operating limits

- The experimental Inkling reader supports the checked 24-layer mixed Mini layout, short unpadded text, three core passes and no vision, generation cache, MTP or model weight training. Other backends use the existing supported dense decoders. Use a dedicated model process. MLX allocator limits are process-wide.
- One read uses up to 256 tokens including formatting. Each lesson defaults to 256 reads, three rounds, four additional practice pairs per round and up to 12 old pairs per fit. Limits cover model calls separately from CPU work and journal replay. Incoming labels and both verdicts are verified before training. The practice budget controls which cases enter the solve.
- Observe live resource pressure. Limits provide early refusals and periodic checks, never a guarantee against OS termination. Preserve other workloads. Reopen with the last trusted journal after interruptions.
- A verifier supplies the meaning of an answer. Hidden features alone cannot create ground truth. Label leakage, repeated templates and changing verifier behavior can all invalidate a result.

### Check the answer format before paying for a text adapter

The text trainer grades generated strings. A model asked to produce `yes` can write an explanation, return `Yes.` or miss the stop token. Try a few fixed formats on separate pilot pairs before choosing the text course. Set `generate` to your frozen model's single-prompt completion function with the exact decoding and stopping rules you will use later. The pilot is an application contract check. It does not grade the learned skill.

~~~python
formats = {
    "raw": lambda p: p,
    "cue": lambda p: p + "\nAnswer:",
    "example": lambda p: (
        "Question: Is snow cold?\nAnswer: yes\n"
        "Question: Are fish trees?\nAnswer: no\n"
        "Question: " + p + "\nAnswer:"
    ),
}
report = n.check_format(pilot_groups, formats=formats,
                        generate=generate, min_pairs=4)
if report["selected"] is not None:
    course = n.course(text, test=fresh_test_groups,
                      render=formats[report["selected"]])
~~~

Use the same pair schema with role `pilot`. Supply distinct scenario IDs, at most 64 pairs, up to eight pure renderers and enough reads for every variant. Ties prefer the earlier format after complete pairs and total correct responses. The pilot reserves its prompts and groups in this session. Renderers must not use labels. The text course applies the chosen renderer to every split and passes the original prompt to your checker. Include the formatting and pilot cost in comparisons. Repeat the same rendering at inference.

In a separate Qwen3-4B integration check, six unseen identity pairs produced zero complete pairs for the two shorter forms and six for the example form. With that format, the frozen model and the trained native adapter each scored 23 of 24 on a fresh preference panel. Training received no credit for an ability the base already demonstrated.
