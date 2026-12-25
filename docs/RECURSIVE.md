# Can a model get better at learning its next skill?

**Evolve 3.0 · Experimental Python and CLI workflows**
You have several related tasks with trustworthy answer keys. You can afford six questions per task. Should your local model ask about examples it finds confusing, examples that distinguish competing rules, or some combination? Does an answer deserve more rehearsal? Evolve can use earlier tasks to learn a recipe for the next one.

[Run the example](#run-the-transfer-study) · [Read the measured results](RECURSIVE_RESULTS.md) · [See the implementation](../src/origami/evolve/recursive.py)

## Three loops, three different kinds of state

```mermaid
flowchart TD
    A[Earlier skills] --> B[Compare three training strategies]
    B --> C[Score retained progress on validation]
    C --> D[Update strategy weights]
    D -->|next earlier skill| B
    D -->|freeze recipe| E[Fresh base model and unseen task]
    E --> F[Score competing explanations]
    F --> G[Choose the next question]
    G --> H{Trusted answer?}
    H -->|defer| M
    H -->|confirmed| I[Update possible rules and rehearse correction]
    I --> J{Validation gain and protection?}
    J -->|pass| K[Keep candidate]
    J -->|fail| L[Restore prior branch]
    K --> M{Budget left?}
    L --> M
    M -->|yes| F
    M -->|no| N[Independent final audit]
    N --> O[Export or use the original model]
```

Every review attempt consumes budget, including a deferral. A round with no more questions continues only within its fixed training limit.

| Loop | What changes | What survives |
| --- | --- | --- |
| Skill | A candidate LoRA update trained on teaching pairs and confirmed practice, with old skills rehearsed | The best eligible branch within this run. A deployable adapter requires a separate held-out audit. |
| Inquiry | The model scores both sides of each remaining practice pair. A confirmed answer eliminates inconsistent hypotheses and the next question is rescored. | A smaller set of possible rules and a record of which tests mattered, within this task. |
| Learning procedure | On earlier tasks, compare acquisition, paired loss weight and rehearsal. Favor recipes that learn complete pairs sooner under the same gates. | A small JSON recipe and audit fingerprints. A fresh skill starts with the original model. No previous adapter is mounted. |

The outer loop can move the training controls listed here. **You own the objective, alternative rules, correct answers, protected skills, data splits and acceptance thresholds.** This is bounded meta-learning. A model cannot change its grader, generate executable code for the optimizer, or approve its own deployment. Use standard [Evolve](RSI.md) for one task or free-form generation.

## Try inquiry without training

Here's a real ambiguity. Two plausible ignore rules both hide the unwanted build file. What extra test would tell them apart?

~~~python
from origami.evolve import GitVerifier

tests = {"Ignore builds": {"build/item": True, "README.md": False}}
with GitVerifier(tests) as git:
    question = git.suggest_probe("Ignore builds", ["build/", "/build/"])
    print(question)  # src/build/item
~~~

The checker generates candidate paths by changing depth, file type and suffix. Git measures the behavior of each rule in a temporary repository. Only rules that pass the existing examples can vote. Duplicate behavior counts once. Each candidate costs a verifier call. At most 256 new paths are tried. `None` means no separating question was found in that neighborhood. A person or trusted specification must decide whether nested builds should disappear. The method never edits your original tests.

For another domain, supply unlabelled cases and candidate rules. Each entry says what one hypothesis predicts for a possible decision. The second orientation of a paired task reverses the choice.

~~~python
from origami import ProbeSpace

space = ProbeSpace({
    "both-late": [True, True],
    "only-current-late": [False, True],
    "only-previous-late": [True, False],
})
session = space.experiment()
print(session.values())             # value of each possible check
print(session.ask())                # only-current-late
session.observe("only-current-late", True)  # independently verified
print(session.remaining)            # 1
~~~

You can supply `costs=` and `importance=` as dictionaries for all IDs. The first is the cost of **asking** a question. The second is the relative cost of getting that **decision** wrong. A cheap measurement can be valuable because it resolves a different, important decision. In training, the budget counts pairs. Costs influence ranking and do not enforce a spending limit in dollars or seconds.

### How a question earns its place

Let H be the remaining equally weighted candidate rules, and P the normalized decision weights. The lowest attainable average decision error under this prior is

`R(H) = Σ_j P(j) min(#yes_j, #no_j) / |H|`.

For each possible question q, compute `R(H) − Σ_y Pr(y|q) R(H after q=y)`. The stand-alone chooser maximizes this reduction per unit cost. Empty branches contribute zero. This is an exact one-step calculation for the supplied finite, noiseless model. It estimates the value of resolving a decision under a prior. It cannot guarantee that gradient descent will learn the relationship.

Training combines twice this reduction, expected disagreement between model and surviving rules, A/B uncertainty, inconsistent or malformed model answers, and distance to previously reviewed profiles (up to complementary coding). It divides the weighted score by cost. The model supplies the two probabilities and stopped answers once per remaining pair per round. Within a round, confirmed answers update the hypothesis set immediately. Only after promotion can the next round use the updated model. The inquiry uses keyed answers or a supplied reviewer and verifies both orientations. It does not run generative search in parallel. If all hypotheses fail, the remaining count is zero. The risk and decision-value terms fall to zero. Student signals and profile diversity can still guide review.

## Teach the learning procedure

From a source checkout, install `python -m pip install '.[apple]'` on Apple Silicon or `python -m pip install '.[evolve]'` for PyTorch. Use a supported local text checkpoint. The [example tasks](../examples/recursive/skills.py) exercise SmolLM2-360M. For this snippet, start Python inside `examples/recursive` after installing the package.

~~~python
import os
from origami import RecursiveLearner
from skills import make, DEVELOP, TRANSFER

model = os.environ["MODEL"]
sources = [make(spec) for spec in DEVELOP]
learner = RecursiveLearner.fit(model, sources, out="recipes", budget=2)
print(learner.verify_sources("recipes"))
print(learner.strategy, learner.strongest_fixed)

# A different process can use the recipe with a fresh copy of the base.
learner = RecursiveLearner.load("recipes/recipe.json")
new_task, space = make(TRANSFER[0])
result = learner.run(model, new_task, space, out="new-skill")
print(result["status"], result["reasons"])
print(new_task.verify_run("new-skill"))
~~~

Use new, private output directories. `run` saves private per-question records by default. Pass `records=False` in Python to omit them and forgo a prediction recount. A blocked run must fall back to the original. For serving use [load_verified](RSI.md) on an accepted skill. A learned recipe is a proposal for how to train. It carries no release authorization.

### Bring your own tasks

1. Prepare 2–32 separate, labelled [RSI tasks](RSI.md) with matching fixed settings, disjoint target prompts, complete validation pairs, and complementary single-token A/B practice. Use a shared protected panel where appropriate. Selective routing and scaffolds are unsupported for inquiry.
2. For each task, supply a table mapping every practice pair ID to its possible first answers, `true` for A, `false` for B. Use 1–512 pairs and 1–128 candidate rules. Keep column meanings consistent within each task. Do not construct hypotheses from hidden answers. `ProbeSpace.from_rules(cases, rules)` accepts trusted local functions.
3. Hold out entire tasks before fitting. Include a new task with the same type of questions and a different decision rule. The library checks normalized target prompt overlap, fixed lesson settings and model fingerprint. You must check semantic duplicates, shared entities, rule leakage, verifier quality and evaluation independence.
4. Validate the resulting strategy against `control="fixed"`, `"initial"`, `"uncertainty"` and `"frozen"` on fresh tasks. The last control disables the adapter for practice decoding and scores only. Never feed transfer results back into the same comparison.

An example probe file for three named practice pairs is shown below. Real IDs must match your task.

~~~json
{"profiles":{"job1":[true,true],"job2":[false,true],"job3":[true,false]}}
~~~

~~~sh
origami rsi learn --model "$MODEL" --out recipes \
  --source old1.json probes1.json --source old2.json probes2.json
origami rsi verify-sources recipes
origami rsi transfer recipes new.json new-probes.json --model "$MODEL" --out adapted
origami rsi verify new.json adapted
~~~

Or run a single default inquiry with `origami rsi run task.json --mode inquiry --probes probes.json --model "$MODEL" --out single --records`. Transfer verifies the source receipts first and writes private predictions. A blocked transfer exits 2.

### What exactly is learned?

Each source costs **four fresh training runs**. Three fixed strategies use uncertainty alone, relational questions with a stronger paired loss, or a blend with adaptive rehearsal. A fourth trains the previous mixture prospectively. Only the three fixed trials update the mixture. Per trial, average over rounds the retained validation score of 75% complete-pair fraction and 25% individual accuracy. A rejected update keeps its predecessor's score. Let each expert's cumulative score be S. Assign weights proportional to `exp(4 S)`, average acquisition weights and paired loss coefficients, and choose adaptive rehearsal if its mass exceeds half. Ties in the fixed comparison take the earliest expert. This is a bounded exponential-weights heuristic for a nonlinear training process. The mixture itself can perform worse than any expert.

Source runs validate task structure and fingerprint the full lesson but never decode or score the source test set. They stop before export. Their decisions bind the prior recipe, trial results, model and settings. `verify_sources` recomputes the update evidence from local validation counters. It does not rerun the model. Digests detect accidental edits and cannot authenticate a rewritten history. Treat hashes of private prompts as sensitive.

## Run the transfer study

~~~sh
python examples/recursive/study.py "$MODEL" runs/three-loops --backend mlx
python examples/recursive/recount.py runs/three-loops
~~~

This is a 100-run study. Use the short Python example for a first look. The recount needs only the base package and source checkout. It checks the archived model identity, decisions, strategy settings, reviewed paths, probe values, per-question receipts and paired comparison. All results are local. [Read the protocol, limitations and results](RECURSIVE_RESULTS.md).
