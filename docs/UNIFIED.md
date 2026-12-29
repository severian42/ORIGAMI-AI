# One local model, several verifiable skills

**10.5** · [Check risky changes with real generations](EQUIVALENCE105.md) during inherited consolidation. Compare candidate and parent answers under your task contract. Keep the independent transfer check separate.

**10.4** · [Track the same old and new requests through training](TRACKING104.md). Compare a preserved answer with its own earlier response and test whether both directions of a new skill survive rewording.

**New in 10.3** · If the model learns a skill and loses it before the end of the epoch, [nominate an earlier checkpoint](WINDOWS103.md). Try it on a verified shared adapter after completing the course below.

To add the next skill to an approved shared adapter, [test fast memory and weight changes separately](HOMEOSTASIS102.md). The controller can preserve the parent, offer a memory or qualify a successor.

For a single adapter that answers across skills, see [Adaptive consolidation](ADAPTIVE_CONSOLIDATION.md). This optional follow-up leaves the approved course intact.

A warehouse assistant learns to read shipment status. Yesterday it copied item numbers correctly. If today's JSON reader grabs every question, even an item number can turn into a valid JSON object with the wrong meaning. ORIGAMI measures both sides of the change. You choose which requests can use each approved skill.

## Start here

Use Python 3.12 in a new virtual environment. From a local checkout run `python -m pip install '.[apple]'` on Apple Silicon or `python -m pip install '.[hf]'` for PyTorch and Transformers. For a published build replace `.` with `origami-local` and pin the matching release. Run `origami runtime doctor --backend mlx` or `--backend hf`. Set `MODEL` to a supported local decoder directory containing the tokenizer and safetensors. Keep the run directory private and separate from the checkpoint. No model download happens here.

```python
import os
from origami.api import Model

model = Model.load(os.environ["MODEL"], directory="origami-run",
                   backend=os.environ.get("BACKEND", "auto"))
course, panel = model.workshop(weight_gb=10)
print(model.inspect(course)["required_updates"])
run = model.evolve(course)
print(run.report()["readiness"])
print(run.verify(replay=True))
run.workbench.write("learning.html")
if run.report()["readiness"]["ready"]:
    digest = run.save_verified("print-skills")
    print(digest)
```

The installed workshop teaches two decisions from signed print tickets. Use fresh output paths for reports and exports. The weight cap is a file size limit. Training, activations and caches require additional RAM. Choose an explicit backend if both are available. This example may block either lesson. Read the reasons and check each target and protected task in the HTML file. Compare against the frozen model and a small incumbent on the separate panel with `run.evaluate(panel)`. Keep application evaluation out of training and selection. The library enforces exact disjointness in these checks. You must separate related scenarios, documents and near duplicates.

## Workflow entry points

| Import from origami.api | Job |
|---|---|
| Nexus | [Learn a verified binary decision](NEXUS11.md) and check a shared receiver for losses on new inputs |
| Model | Bind a local checkpoint, inspect a course, learn, measure, diagnose and serve |
| Evolve | Control individual rounds and adapters in the existing low-level trainer |
| Geometry | Compare measured states and reconstruct a label from teaching pairs |
| Verify | Supply a trusted check or compare paired artifacts |
| Memory | Maintain local document evidence or inspect revisions with Memory.skills(model) |
| Workbench | Review a run through run.workbench.write or open the separate interactive CLI with origami ui |

The root imports and the original `Model.from_pretrained` MLX inference interface remain available. `Model.load` creates a lazy learning session. It does not start training or alter the checkpoint. Use [the signature index](SYMBOLS.md) for exact parameters. Most integrations need only Model and Verify.

## Teach your own skill

Supply an iterable of scenario groups. A complete executable course with no data downloads follows. This small example illustrates the contract. It cannot establish a general ability to follow instructions.

```python
import os
from origami.api import Model, Verify

model = Model.load(os.environ["MODEL"], directory="parcel-run")
model.protect(copy=[
    {"prompt": f"Copy: 7 => 7\nCopy: {n} =>", "answer": str(n)}
    for n in (31, 42, 53, 64)
])
def parcel(i, role):
    return dict(skill="sent", group=f"parcel-{i}", role=role, cases=[
        dict(prompt=f"Return yes or no. Was parcel {i} sent? Status {status}.\nAnswer:",
             answer=answer)
        for status, answer in [("dispatched", "yes"), ("returned", "no")]
    ])

roles = ["teach"]*8 + ["probe"]*2 + ["practice"]*4 + ["dev"]*4 + ["test"]*6
course = model.course([parcel(i, role) for i, role in enumerate(roles)],
                      verifier=Verify("exact"), rounds=3,
                      settings=dict(steps=10, review_budget=2, weight_gb=10,
                                    max_updates=30, seconds=1800, max_lost=0))
print(model.inspect(course))
run = model.evolve(course, strategy="auto")
print(run.report()["lessons"][-1]["reasons"])
```

A teaching pair flips a decision. The model attempts practice examples, checks attempts against independent truth and can rehearse accepted corrections. Probes measure what a retry or a different reader can fix, within the review budget. Development selects between a native adapter and a small reader on frozen states. That reader can return only labels present in teaching. Qualification uses withheld examples. The current learner expects short answers and explicit skill names. It cannot invent a reliable source of truth or decide the real-world intent of every request.

- `strategy="auto"` uses a fresh starting point for each skill and selects the receiver on development examples. `"weights"`, `"experience"` and `"both"` opt into cross-lesson inheritance. Experience here means verified diagnostic history. A blocked candidate never becomes a weight parent. [Mastery](MASTERY91.md) adds stricter checks on transformations.
- `max_lost=0` keeps previously correct qualification answers. `max_harm=0` also rejects wrong assertions for ordinary lessons. An abstention still counts against accuracy. Protected prompts normally use the frozen route. By default forced interference is reported. Set `max_forced_loss=0` when an accidentally activated adapter must also pass these prompts. Inspect denominators. A task with zero correct baseline answers offers no retention evidence.
- For custom truth, pass `Verify("exact", check=my_checker, version="order-v1")`. The callback receives the prompt and answer and must return a literal bool. Supply actual correct targets for teaching. Update the version when the checker changes. A callback is your trusted application code. Never execute generated text. Each group must have a stable split and the source of authority must be independent of the model.
- Pass `pause_after=1` for a staged course. Resume with the same course, directory and settings. After completion `model.open_run(course)` checks the decisions without training. A verified audit can include blocked lessons. Only approved revisions may be served.

## Ship the behavior you tested

```python
# Continue the parcel example after qualification.
if run.report()["readiness"]["ready"]:
    digest = run.save_verified("parcel-skills")
    with model.open_verified("parcel-skills", sha256=digest, required=["sent"]) as ask:
        result = ask("sent", ["Return yes or no. Was parcel 89 sent? Status dispatched.\nAnswer:"])
    with model.serve() as ask:
        original = ask(None, ["Copy: 7 => 7\nCopy: 85 =>"])
        print(result, original)
```

Serving bundles accept only the listed skill names. For an explicit frozen bypass, use the local session with `model.serve()` and `ask(None, prompts)`. Save the digest outside the bundle. Exports include approved artifacts and receiver metadata. The caller supplies a compatible base. All required skills must pass live replay. Partial export requires a deliberate `required=["sent"]` list and every required dependency. For ongoing local use, read `model.memory.active`, inspect `model.memory.history("sent")`, then disable or restore a specific approved revision. Never use untrusted local ledgers. Checksums identify content and do not establish authorship. Keep any action authorization outside the model. See [runtime semantics](RUNTIME.md) for locks, budgets and verification.

## Inspect and repair a receiver

```python
g = model.measure(["Return 1 if on. State on.", "Return 1 if on. State off.",
                   "Enabled? yes", "Enabled? no"])
print(g.states.shape, g.agreement())
q = model.measure(["Is the switch on? no"])
print(g.reconstruct(["1", "0", "1", "0"], q))
```

Each vector is the last prompt position before the last decoder block. Adjacent differences are second minus first. Agreement is cosine to the mean of the other differences. Zero contrasts return None. A ridge reader predicts from normalized differences and the teaching midpoint. It needs a matched checkpoint, revision and dimension. This measures linear usability of these states. Causality requires a separate intervention. For a trained adapter pass the same approved native `skill=` to both calls.

For an actual regression measure the old and new model on the same labeled prompts. Compare selectively masking one suspected token to an unrelated placebo token. The two masks are diagnostic only. Supply a separate fitting panel and two more disjoint panels for one final check.

```python
report = model.diagnose(reference=previous_checkpoint, tasks={"sum": regression},
                        token=" K", placebo=" Z", tokens=6)
print(report.summary())
candidate = model.repair(report, reduce_on=affected_prompts, preserve_on=protected_prompts)
audit = candidate.verify(target={"sum": new_sums}, protected={"routing": old_routes})
if audit["passed"]:
    digest = candidate.save_verified("intent.repair.json")
    with model.open_repair("intent.repair.json", sha256=digest) as answer:
        print(answer(new_prompt))
```

Here the four named diagnosis and verification lists contain prompt/answer dictionaries. Fitting takes two lists of strings. Choose distinct single-token interventions appropriate to the checkpoint. Fitting requires at least one previously correct answer rescued specifically by the suspected token mask. The experimental edit uses final normalized activations and weighted ridge regression to reduce one logit while penalizing movement on protected contexts. It temporarily changes one dense output row. A tied embedding also changes that token on input. It never writes base weights. Verification requires a gain on every target task, at least one old success per protected task, zero lost correct answers and exact restoration of original outputs after unloading. Other prompts can still regress. Use new evidence for any follow-up.

For non-text generators `Verify.artifacts(rows, check=...)` uses the same paired gain and retention counts. Each row holds id, role (target or protected), skill, expected, before and after. The application supplies a deterministic checker of expected and actual artifacts. This measures outcomes and does not train a diffusion model. [See the SVG experiment and reproduction steps](../examples/progressive/README.md).

When a protected capability is explicitly a one-token classifier, declare its name in `candidate.verify(..., token_tasks=["routing"])`. Include the token's exact leading space in the expected label. Serve that capability with `answer(prompt, readout="token")`. Arithmetic and other free-form targets always require completed lines. A first-token hit says nothing about the text that would have followed.
