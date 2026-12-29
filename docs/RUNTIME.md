# Evolve 9 · Bounded RSI for local models

**ORIGAMI 10** · [One local workflow](UNIFIED.md) · [Qwen3-4B results](PROGRESSIVE.md) · [Reproduce the course](../examples/progressive/README.md)

[**10.0.0 application walkthrough**](READINESS.md) · Installed workshop, all runtime settings, gate counts, required skills, external scoring, transfer and single-request replay. Existing 9.1.0 records can be verified and served. Start new training in a fresh directory.

[Evolve 9.1](MASTERY91.md) adds optional whole-family tests to the same runtime. Existing courses keep their original rules.

[Installation](../README.md#pick-your-starting-point) · [Forge walkthrough](../examples/forge/README.md) · [Results](RUNTIME_RESULTS.md) · [Signatures](SYMBOLS.md)

**Where the recursion happens.** A model answers a practice question. If it struggles, a retry can receive a worked example. Evolve checks the answer, trains on verified pairs without the hint, then tests the candidate. A retained adapter changes what the model can do in the next round. A rejected update rolls back. That is bounded recursive self-improvement (Bounded RSI).

**Where you stay in control.** You supply the target decision, checker and examples of old behavior. Set `rounds`, `steps` and `max_updates` for training, `review_budget` for diagnostic groups and `max_lost` for previously correct answers on qualification. Set `max_forced_loss` separately to limit harm when a skill is used outside its scope. Keep a fresh external assessment outside the course.

**Start with one decision the model gets wrong.** Collect related requests where one detail changes the correct decision, and requests where a wording change should leave it alone. Define a way to grade the answer and a small set of old skills you can check again. Decide in advance what counts as unacceptable harm.

## Run a complete course

Install `origami-local[hf]==11.4.1` or `origami-local[apple]==11.4.1`. Set `MODEL` to a local checkpoint directory. Use a private working directory outside the repository. This command group uses built-in verifiers. The original `origami learn FILE --out DIR` compiler remains available.

```bash
origami runtime init course.json
origami runtime inspect course.json --model "$MODEL"
origami runtime train course.json --model "$MODEL" --run ./learning --pause-after 1
origami runtime train course.json --model "$MODEL" --run ./learning
origami runtime status --run ./learning
origami runtime verify course.json --run ./learning
origami runtime recheck course.json --model "$MODEL" --run ./learning
origami runtime dashboard --run ./learning --out ./review.html
```

`init` creates a small, editable pickup task. `inspect` opens the checkpoint and checks layout, lengths and budget. `train` commits one skill at a time and can return exit code 2 when no active skills exist, including on an intentional pause. Check the JSON and the decision reasons. A zero exit status alone never certifies a specific skill. Repeating a finished course returns its report. Resume uses the original course, model, backend, history, settings and verifier versions.

**One real outcome.** In a local SmolLM2-360M test, the starter course finished but failed the development threshold. The dashboard showed `development floor`. The offline check reproduced the decision, and `recheck` returned `{"replayed": {}}` because no skill was active. Treat a verified rejection as a reason to inspect your examples. For a complete application try [Forge](../examples/forge/README.md).

**Read three different results.** The development score chooses which candidate advances. The qualification score decides whether that candidate is retained. An external panel, outside the course, estimates how well the resulting application works. Changing thresholds after looking at qualification or external answers requires a new panel.

## Bring application data

`compile_course` takes an iterable of plain dictionaries. A Hugging Face Dataset works if each row already follows this contract. Group at the source incident or underlying scenario level before splitting. IDs and normalized prompt checks catch direct reuse. They cannot detect every paraphrase. The first occurrence of a skill determines its order.

| Role | Contents | Purpose |
|---|---|---|
| `protected` | Two baseline cases, `skill=None` | Measure old behavior with the base and with a forced skill |
| `teach` | Pairs with distinct answers | Teach an initial decision and fit hidden-state differences |
| `probe` | 2–16 related cases, optional positive integer `cost` | First case is the anchor. Other cases preserve or change its target |
| `practice` | Unseen pairs with a trusted check | Generate and retry mistakes. Verified opposing pairs can enter rehearsal |
| `dev` | Separate pairs | Select a checkpoint and compare adapter with receiver |
| `test` | Unseen qualification pairs | Admit or reject a single frozen candidate |

This small example exercises the schema. Use many independent groups for a decision that matters.

```python
from origami import compile_course

def scenarios():
    roles = ["protected", "teach", "teach", "practice", "dev", "test", "probe"]
    for i, role in enumerate(roles):
        cases = [
            {"prompt": f"Case {i}, classify {word}. Color:", "answer": word}
            for word in ("blue", "red")
        ]
        if role == "probe":
            cases.insert(1, {"prompt": "Also classify blue. Color:", "answer": "blue"})
        yield dict(skill=None if role == "protected" else "color", role=role,
                   group=f"incident-{i}", cases=cases)

course = compile_course(scenarios(), kinds={"color": "exact"})
```

For a real application pass `verifiers={"color": check}` and `verifier_versions={"color": "checker-v1"}`. A trusted, deterministic `check(prompt, answer)` must return a Python bool. Pin the implementation separately. Callback names or versions cannot prove independence. Use `EvolveJob.continual` for explicit flat probe rows, including known invariants. Use Python for callback-backed courses. The CLI cannot recreate arbitrary application code.

```python
import os
from origami import EvolveJob, LearningRuntime

course = EvolveJob.from_json("course.json")
runtime = LearningRuntime(os.environ["MODEL"], directory="learning")
report = runtime.learn(course, progress=print)
print(runtime.verify(course))
if "dispatch" in report["active"]:
    with runtime.serve() as ask:
        print(ask("dispatch", ["Parcel Z. Reserve its pickup.\nAction:"]))
```

## What changes inside the model?

| Operation | Actual mechanism |
|---|---|
| Measure | Read normalized features from the frozen decoder for paired prompts. Keep the response to each individual intervention |
| Diagnose | Evaluate the unassisted draft, a demonstration prefix, a geometry reader and a reader with demonstrations. Record which combinations fixed a verified failure |
| Reconstruct | Fit a regularized map from differences in hidden states to differences in one-hot target labels. Center scores at the training mean |
| Learn | Append only the selected, fully verified probe pairs. For practice, independently check generated completions and retries. Limit each batch to at most half rehearsal rows |
| Select | Compare the best development LoRA checkpoint with the synthesized reader. Use eligibility first and prefer the native adapter on ties |
| Retain | Require a qualification gain over the base and any active incumbent, enforce complete-pair and regression limits, check dependencies, reload the artifact and compare its predictions |
| Reuse | Serve an explicitly named revision, restore an older one, or bypass all skills. Use retained weights or failure profiles on the next lesson according to `history` |

For the reader, let D contain the first feature vector minus the second in each pair. Let Y contain the analogous one-hot differences. With λ = 0.1 times the mean diagonal of DDᵀ (floored before scaling), solve W = Dᵀ(DDᵀ + λI)⁻¹Y. Predict by maximizing (x − mean(x))W + mean(y). The receiver can emit only teaching labels. A native LoRA can generate text. Neither rewrites the base files.

For a binary diagnostic group, the author supplies which cases agree and which reverse. The compiler derives this structure from reference answers. A signed average of margins projects onto those two possible assignments. **This is supervision.** Ordinary single-request inference does not get a group or its answers. Diagnostic readers use up to 64 teaching rows. The deployable reader uses up to 256 rows including verified additions.

## Manage the next lesson

Choose `history` when creating a new directory. Each mode retains active routes and runs within-lesson recursive practice. The setting controls only transfer into the next lesson.

| Setting | LoRA starting point | Repair choice |
|---|---|---|
| `reset` (default) | Fresh | Geometry |
| `weights` | Latest approved active native adapter if available | Geometry |
| `experience` | Fresh | Diagnosis from earlier outcomes |
| `both` | Latest approved active native adapter if available | Diagnosis from earlier outcomes |

The policy uses up to 4,096 verified failures from the last 16 attempts, including failed qualifications. It can request strength or agreement and choose one repair or abstain. Cold start uses geometry. Training measures the full intervention table for each group that fits the review budget, in supplied order. That budget limits groups by cost. It does not count model calls. The online review path only acquires authorized observations on demand.

For a subsequent course, keep the same binding and protected panel. Supply new disjoint groups, including new qualification cases. To revise a skill, reuse its name with the new course. Disable dependent routes before replacing their parent. Resume an interrupted course before appending another. There is a limit of 256 attempts per directory. Back up the entire private directory, including rejected records.

## Check a draft, retire a revision, export

`serve()` is a single-writer context. `ask(None, prompts)` selects the frozen base. Unknown or inactive skills raise an error. Do not share the yielded callable between threads or retain it after leaving the context. Close it before making changes.

```python
def checked_request(runtime, course, name, prompt, authorize, check):
    result = runtime.review(course, name, prompt, authorize=authorize, verify=check)
    if result["answer"] is None:
        return {"status": "needs review"}
    return {"status": result["action"], "draft": result["answer"]}

def export_current(runtime, model, name, prompts, destination):
    digest = runtime.export(destination)
    with runtime.open_bundle(model, destination, sha256=digest) as ask:
        drafts = ask(name, prompts)
    return digest, drafts
```

`authorize(stage, name)` must allow each requested operation explicitly and should be idempotent. `check(prompt, answer)` returns True for a known success, False for a known failure and None for uncertainty. A confirmed failure or absent draft can lead to one checked retry. Unknown verdicts withhold output. A positive check never executes an action. This path is read-only.

```bash
origami runtime disable --run ./learning --skill dispatch
origami runtime enable --run ./learning --skill dispatch --revision "$APPROVED_REVISION"
origami runtime export --run ./learning --out ./serving
```

Use a revision from `status`. Keep the export SHA-256 in a separate trusted location. The serving bundle contains active artifacts, settings and binding identifiers. It excludes lesson records and the checkpoint. Weights and answer labels can themselves reveal information. Treat them as private.

## Limits and recovery

- Keep the run directory owner-controlled. Hashes detect changes relative to trusted records. They do not authenticate an attacker-controlled directory. Never execute model output.
- `verify` checks recorded choices, scores, selected examples, batch limits and qualification against the specified course. It trusts saved model responses and observation signals. It does not refit, recover lost files or prove historical timings. `recheck(course)` separately reopens the checkpoint and compares active qualification outputs exactly. The returned map skips blocked, disabled and superseded revisions. An empty map means no predictions were tested.
- Enforce `max_forced_loss=0` if accidental use on unrelated inputs is unacceptable. By default forced losses are recorded, and preservation relies on explicit routing. Measure real routing errors before deployment.
- Budgets are checked between operations. Timeouts cannot interrupt an in-flight backend call. Resume is at lesson boundaries. Charge interrupted work separately.
- A blocked skill can be a useful diagnosis. Review wrong pairs, label quality and preservation first. Collect new scenarios and freeze a new audit before revising the lesson.
