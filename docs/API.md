# ORIGAMI Python API

[Conditional transformation policy](RELATIONAL_POLICY.md) · `origami.evolve` exposes `response_codes`, `mapped_signals`, `PolicyDecision` and `RelationalPolicy`. Fit the two instruction axes from verified consequences and run a bounded NumPy or MLX write.

[RelationalTransform](RELATIONAL_TRANSFORM.md) · Experimental activation adapter. Use `origami.evolve.RelationalTransform.fit` with verified binary outcomes and protected states. Inspect `scores`, then use `apply` or `apply_mlx` at a calibrated dose.

[Lesson discovery](LESSON_DISCOVERY.md) · Import `LessonDecision`, `discover_lesson` and `select_lessons` from `origami.evolve` to obtain independently confirmed practice labels and rank paired lessons.

[Verified outcomes](VERIFIED_OUTCOMES.md) · `origami.evolve` exposes `find_witness`, `consequence_loss` and `consequence_profile` for bounded experiments, training and held-out verification.

[Contrast diagnostics](CONTRAST.md) · Use `origami.evolve.harness_scores.strategy_shift` for aligned bare and guided logits. Use `origami.evolve.contrast_profile` for paired decisions and the optional `contrast_loss` and `contrast_anchor` in an MLX or PyTorch training loop.

[Strategy discovery](HARNESS.md) · Experimental in 11.6. `Evolve.harness(scope=..., budget=..., rounds=...)` creates a bounded strategy session. Use `discover`, `lessons`, `save` and `audit`. Reopen with `origami.evolve.harness.Harness.load`.

[TaskSession](TASKS.md) · New in 11.4. `Evolve.task(path, scope=...)` opens a private journal. `task.generator` adapts a loaded HF or MLX model. `task.run` scores bounded slices using `target` or `verify`. `task.solve` investigates one decision or composes active records. Recheck the exact expected set with `task.replay(check, required=...)`. Each input callback receives its own deep copy since 11.4.1. Version 11.5.0 also snapshots returned predictions and observations. See [input isolation](TASKS.md#input-isolation) for data requirements. Only active practice answers can become `task.training_rows`. [Executable examples](../examples/verified_tasks.py).

**[TaskSession in 11.5](TASKS.md#blind-predictions-and-candidate-coverage)** · `task.propose(rows, generate=..., **options)` freezes an audit batch without references. `task.grade(batch, targets, subgroups=None, verify=None, decode=None)` checks a complete private export against its journal and returns per-case and group metrics, without recording lessons. Both `propose` and `run` accept `expand` as a list, tuple or callback to check additional candidates before reading evidence. Use [task.ranked](TASKS.md#count-one-model-response-with-several-choices) for a single generation with several choices. Declare physical model calls and extra host lookups on each `Draft`. The [parcel walkthrough](../examples/blind_tasks.py) runs offline.

[Coding Engineer](CODING_ENGINEER.md) · Use `Evolve.engineer` to reuse verified programs and distinguishing tests, check new combinations, replay earlier skills and evaluate whether consolidation pays.

[Investigator](INVESTIGATOR.md) · Compare exact response profiles and hand checked contrasts to Evolve. Import from `origami`, `origami.api` or `origami.evolve`.

**11.3** · [Transformation-Invariant Active Learning](INVARIANT113.md). Call `Nexus.discover_views(groups, review=callback, limit=8)` after isolation. The callback receives a tuple of two to four equivalent prompts. Return yes, no or None. Qualify with disjoint opposing cases containing `views` and `answer`. Inspect `across_views` for losses, opposite actions and unreachable pairs.

**11.2** · [Active Interference Discovery](ACTIVE112.md). After successful isolation, call `Nexus.discover(pool, review=callback, limit=8)` with fresh strings. Set `Budget(discovery_reviews=8)`. Inspect `Nexus.explain(prompt)["review_range"]` on the private candidate. Use a separate qualification set before export.

**11.1** · [Predictive Interference Isolation](ISOLATION111.md). After learning, call `Nexus.isolate(evidence)` on explicit repair pairs. Inspect `Nexus.explain(prompt)`, then qualify on disjoint tests. Each call to explain or decide makes one read. An isolated candidate must preserve correct answers from both endpoints.

**11.0** · Import `Nexus` from `origami.api` and `Budget`, `Limits` from `origami.nexus`. [NEXUS contract](NEXUS11.md) · [Method signatures](SYMBOLS.md#nexus-methods). Use `plan`, `learn` or `investigate`, then `decide`. Call `qualify` on independent data before `save(..., serving=True)`. Private journals contain evidence.

**10.5** · [Receiver checks](EQUIVALENCE105.md) in `origami.unified` include `receiver_change(target, before, after, checker)`, `receiver_family(targets, before, after, checker)` and `windows=ReceiverVerification(selector="receiver", checks_per_step=6, max_generations=256, max_examples=4096)`. `SharedResult.equivalence_history()` returns counts for directly queried rows and an empty list if unavailable. `capability_history()` also includes estimates. Inspect both before interpreting a loss.

**10.4** · [Relational Capability Tracking](TRACKING104.md) · Pass `windows=CapabilityTracking(selector="relational", max_examples=4096)` from `origami.unified` to inherited consolidation. `SharedResult.capability_history()` shows per-step development measurements. `capability_work()` separates their cost. Both methods return empty or zero summaries for untracked runs.

**10.3** · [Adaptive Consolidation Windows](WINDOWS103.md) · Import `ConsolidationWindows(mode="adaptive", history=3)` from `origami.unified`. Pass `windows=` to `Run.consolidate` or `Run.homeostasis` with a verified parent and an independent transfer panel. The default `None` keeps epoch-end behavior. Select `"adaptive"`, `"loss"` or `"epoch"`. Inspect `SharedResult.selected_step` and `window_history()`. A checkpoint is exportable only if `result.passed` is true. Empty training returns no selected step.

**Included from 10.2** · [Relational Homeostasis](HOMEOSTASIS102.md) adds `Run.remember`, `Run.homeostasis`, `origami.unified.Homeostasis`, `SharedResult.action`, `SharedResult.memory_passed`, `SharedResult.save_engram` and `LocalModel.open_engram`. Adapter and memory approvals are independent. A memory artifact contains private training text.

**Included from 10.1** · [Adaptive consolidation](ADAPTIVE_CONSOLIDATION.md) adds `Run.consolidate`, `SharedResult.write_report`, `SharedResult.save_verified` and `LocalModel.open_shared`. The [decision replay](../src/origami/unified/qualification.py) checks private reports offline.

**ORIGAMI 10** · [One local workflow](UNIFIED.md) · [Qwen3-4B results](PROGRESSIVE.md) · [Reproduce the course](../examples/progressive/README.md)

[**Application checks**](READINESS.md) · `LearningRuntime.readiness`, `report(required=...)`, `paired_results`, `audit_serving`, `compare_foundation` and `evaluate_panel`. Use `required=` in `serve`, `export` and `open_bundle` to enforce a full route list.

**Bounded RSI** · For multiple skills, use `LearningRuntime` and `compile_course`. For one verified lesson, use [`RSI`](RSI.md) or control training directly with [`Evolve`](EVOLVE.md). These Python names and the `origami runtime`, `origami rsi` and `origami evolve` commands stay the same.

[**Evolve 9.1 · Relational Mastery Verification**](MASTERY91.md) · `RelationalMasteryGate.family` builds paired trials. `LearningRuntime(..., mastery=RelationalMasteryGate())` checks whole families and replays earlier routes. `LearningOutcome.measure` and `verify_compounding` compare matched courses on independent requests.

[**Evolve 9 · LearningRuntime and compile_course**](RUNTIME.md) · Compile a paired course, inspect it, learn across skills and review an answer. Restore, export or reopen a checked revision. [Forge example](../examples/forge/README.md).

<details>
<summary>Earlier Evolve and NEXUS releases by capability</summary>

**[Evolve 8.0 · Autonomous Learning Diagnosis](EVOLVE80.md)** · Fit `DiagnosisPolicy` on verified failure profiles. Call `repair` for one authorized trial or inspect a `Diagnosis` in shadow mode. Application-owned verification, bounded cost and frozen pretrained weights. [Controlled and external tests](EVOLVE80_RESULTS.md) support conditional evidence selection on specific tasks. Greedy or fixed alternatives remain competitive. No change to default deployment.

**[Evolve 7.9 · Relational Credit Assignment](EVOLVE79.md)** · `repair_credit` identifies minimal sufficient changes in a complete measured response profile. `RepairCredit` reports necessity, ambiguity and harmful reversals. `CreditPolicy` predicts a mask, checks a holdout and supports at most one verifier-gated retry. [Evaluation](EVOLVE79_RESULTS.md). Experimental. Service isolation, independent truth and deployment decisions remain external.

**[Evolve 7.8 · Autonomous Relational Scope Discovery](EVOLVE78.md)** · Use `scope_worlds` and `discover_scope` to identify a response's dependencies. Train and reload a `ScopeRouter`, inspect a `ScopeDecision` and ask a `ScopeBank` to check access and read at most two numeric skills or pinned histories. [Local study and limits](EVOLVE78_RESULTS.md). Experimental, read-only and supervised. Application controls identity, scope permissions and confirmation.

**[Evolve 7.7 · Relational Memory Lifecycle](EVOLVE77.md)** · Learn instruction and withdrawal intent with `LifecycleReceiver`, preview overlapping changes with `MemoryLifecycle`, suspend unverified work with `LifecycleReview` and restore individual weight versions with `LifecycleSkills`. Explicit authority, independent checks and task routing required. [What survived](EVOLVE77_RESULTS.md).

**[Evolve 7.6 · Temporal Relational Intelligence](EVOLVE76.md)** · Teach `TemporalReceiver` to infer one-order, two-order, lasting and delayed changes. Inspect a `TemporalProposal` and admit verified changes on `TemporalBranches`. [Cold restart, interference and isolation](EVOLVE76_RESULTS.md). Experimental review mode on dense MLX and PyTorch decoders.

**[Evolve 7.5 · Relational Applicability Learning](EVOLVE75.md)** · Train `ApplicabilityRouter` on two verified outcomes per message. Measure its proposed action, route through a 7.4 preference skill when needed, or ask one bounded `InquiryRequest`. Works with dense MLX and PyTorch receivers. Experimental review mode. [Transfer, errors and correction round](EVOLVE75_RESULTS.md).

**[Evolve 7.4 · Autonomous Evidence Discovery and Internalization](EVOLVE74.md)** · Connect local snapshots with `EvidenceSource`, investigate a binary question with `EvidenceInquiry`, then teach and reload an `EvidenceSkill`. The external checker controls admission. An explicit operation and scope check controls recall. [Cold restart and interference results](EVOLVE74_RESULTS.md). Experimental, unsafe as a general chat override.

**[Evolve 7.3 · Autonomous Concept Resolution](EVOLVE73.md)** · Use `ConceptResolver` with an independently verified operator and reference groups. Diagnose a case, prioritize a batch, ask a budgeted `ResolutionProbe` and validate proposed changes. Experimental [cost and transfer results](EVOLVE73_RESULTS.md).

**[Evolve 7.2 · Relational Concept Grounding](EVOLVE72.md)** · `ConceptGrounder` evaluates a frozen operator against verified concept groups. Use `inspect` for diagnosis. Independent confirmation and a protection check are required before `decide` can edit an answer. Experimental on [two model families](EVOLVE72_RESULTS.md).

**[Evolve 7.1 · Learned Relational Operators](EVOLVE71.md)** · Bind `RelationalOperator` to an open `LatentComposer` with fitted input, context and outcome maps. Call `fit` on verified triples and `predict` to synthesize the outcome before supplying the roster. Use `match` directly or `compose` after calibration. [Tested on both MLX and PyTorch](EVOLVE71_RESULTS.md). Opt-in research use.

**[Evolve 7.0 · Latent Skill Composition](EVOLVE70.md)** · Fit `LatentComposer` on verified text pairs per field. Use `match` for direct cosine ranking or `calibrate` and `compose` for a two-field intervention inside a local decoder. [Measured on Qwen and SmolLM](EVOLVE70_RESULTS.md). The output of the internal route must be a single token. The task structure is supplied by the caller. Research preview.

**[Evolve 6.9 · Relational Transport](EVOLVE69.md)** · Attach `RelationalTransport` to an open `InvariantConsolidator`. Fit a two-code interface, check all operand combinations, select a template and read one native token. [Tested on two models](EVOLVE69_RESULTS.md). Open vocabulary, bounded internal writes and explicit controls. Research use only.

**[Evolve 6.8 · Relational Invariant Consolidation](EVOLVE68.md)** · `InvariantConsolidator` fits a bounded residual intervention before the final transformer block on up to eight verified binary lessons. Use `teach`, `predict`, `audit`, `rollback`, `save_receiver` and `load_receiver`. Earlier checks influence later fits. Fresh evaluation is necessary. [Measured scope](EVOLVE68_RESULTS.md).

**[Evolve 6.7 · Relational Invariant Memory](EVOLVE67.md)** · Python training preview. `InvariantMemory` carries one rank-eight adapter through up to eight verified binary lessons. `boundary_pair` renders a prior cutoff as opposing requests. Native MLX and PyTorch support audit, replay, rollback and standalone research checkpoints. [Retention and limitations](EVOLVE67_RESULTS.md).

**[Evolve 6.6 · Relational Consequence Verification](EVOLVE66.md)** · Local Python preview. Use `Consequence` and `ConsequenceVerifier` to preview a test, verify a difference or construct ordered integer probes. MLX and PyTorch. A trusted observer must confirm a counterexample. Unresolved cases never certify equivalence. [Measured capability and limits](EVOLVE66_RESULTS.md).

**[Evolve 6.5 · Semantic Relational Equivalence](EVOLVE65.md)** · Local Python preview. `RelationCase` and `SemanticEquivalence` compare two named participants in short statements. Requires labeled teaching and calibration. The separate `align_values` operation assumes an existing two-value correspondence. [Measured results and failure cases](EVOLVE65_RESULTS.md).

**[Evolve 6.4 · Relational Boundary Discovery](EVOLVE64.md)** · Python preview. Fit a two-label frozen receiver, review paired cases under old and new policies and inspect a proposed rule, exception or wording change. Use `BoundaryDiscovery.update`, `explain`, `predict` and `rollback`. Requires independent outcomes and checks. [Measured scope, transfer and retention](EVOLVE64_RESULTS.md).

**[Evolve 6.3 · Adaptive Relational Consolidation](EVOLVE63.md)** · Python preview. `origami.AdaptiveConsolidation` fits Dynamic Engram and LoRA, checks their reliability and evaluates whether an update should apply to a request. Supports native MLX and PyTorch. Two labels, up to eight lessons and a separate independent checker. [Evaluation](EVOLVE63_RESULTS.md).

**[Evolve 6.2 · Dynamic Relational Engram](EVOLVE62.md)** · Python preview for two-token decisions. Open `origami.DynamicEngram` on a local decoder, check contrasts with `teach` or `correct`, inspect `predict(..., trace=True)` and replay or roll back the private history. The optional `inherit` method checks selected relationships under a new rule. [Measured acquisition, forgetting and cost](EVOLVE62_RESULTS.md).

**[Evolve 6.1 · Predictive Learning Inheritance](EVOLVE61.md)** · Opt into `settings={"inheritance": "predictive", "mode": "adaptive", "rounds": 4, "steps": 10}` with `EvolveJob.continual`. Include review scenarios or add `"review_budget": 0`. After training, `job.status(out)["choices"]` shows what was inherited, how the trials scored and which candidate won. [Matched comparison](EVOLVE61_RESULTS.md).

**[Evolve 6 · Continual jobs](EVOLVE60.md)** · Local alpha. Start with `origami job init lesson.json --continual` or `EvolveJob.continual`. Try scenario review, private adapter inheritance and per-request validation. [Measurements and limits](EVOLVE60_RESULTS.md).

**[NEXUS 1.7 · Learn which evidence to trust](ADAPTIVE17.md)** · Fit an inspection policy for a frozen model. Compare ten readings of a two-record decision, check a new question and audit exactly which answers a proposed change would repair or damage. Experimental MLX support for SmolLM3-3B and Qwen3-1.7B. Automatic edits are off by default.

**[NEXUS 1.6 · Check a valid answer](VERIFICATION16.md)** · A model returned one of the allowed letters. Did it pick the right person? Inspect the evidence under relabeling, reordering and question removal. Optionally try a bounded internal correction. Experimental MLX verifier for two records.

**[NEXUS 1.5 · One-prompt correction](CORRECTION.md)** · Can a model identify the writer regardless of line order and still tell you who is listed first? Calibrate a small controller on labeled cases, then measure which answers an internal edit fixes or breaks. Experimental MLX alpha.

**[NEXUS 1.4 · Relational disentanglement](DISENTANGLEMENT.md)** · If you reverse two lines, who wrote the draft should stay the same. Who appears first should change. Teach both behaviors and measure when a local model confuses them. Experimental Apple MLX workflow.

**[NEXUS 1.3 · Intrinsic relational binding](BINDING.md)** · When two people trade roles, does the answer follow? Train a reversible adapter, inspect the interaction inside the model and check what happens when you reverse it. Local MLX research preview.

**[NEXUS 1.2 · Relational invariant consolidation](CONSOLIDATION.md)** · Can a model keep the right answer when the wording changes and reverse it when the roles change? Use `InvariantLearner` to practice weak transformations and reject damaging updates. Score your own responses with `score_families` on CPU. Local research alpha.

**[NEXUS 1.1 · Relational Homeostasis](HOMEOSTASIS.md)** · Use `HomeostaticLearner` to try shared multi-layer updates on SmolLM3 and Qwen3. Reopen previous visits, verify the decision ledger and test for lost answers before considering deployment. Research only.

**[NEXUS · local alpha](NEXUS.md)** · Use `origami.ContinualLearner` with dense BF16 SmolLM3-3B and MLX for experiments on one shared native matrix. A verified export requires retention on fresh live completions. [Results and limitations](NEXUS_RESULTS.md).

**[Unified Evolve jobs · 5.0](UNIFIED50.md)** · Start with `origami.EvolveJob` or `origami job init lesson.json`. Import paired records, try frozen fixes and verified practice, resume skills and audit once. Use `job.export` and `EvolveJob.open_bundle` for explicit serving. [Transfer and interference](UNIFIED50_RESULTS.md).

[Map a dataset](UNIFIED50.md#try-your-own-data-without-a-model) · [Pick another workflow](../README.md#pick-your-starting-point) · [Job signatures](SYMBOLS.md#evolvejob-methods) · [Instructions for coding agents](../llms.txt)

**[Autonomous Observation Discovery · 4.1](OBSERVATION41.md)** · `origami.evolve.discover_observations` learns a finite program from simultaneous binary sensors. `ObservationModel.diagnose` selects experiments from an unknown, repeatable start. `audit` tests alternate paths against a trusted task. [Scope, costs and controls](OBSERVATION41_RESULTS.md).

**[Experimental system identification · 4.0](IDENTIFICATION40.md)** · `origami.evolve.identify_system` fits and checks an executable predictor for a resettable scalar interface. `SystemModel.operations()` exposes transitions, `predict()` can abstain and `ground()` tests new commands with paid observations. NumPy only. [Evidence and limitations](IDENTIFICATION40_RESULTS.md).

**[Compositional Relational Dynamics · 3.9](DYNAMICS39.md)** · `origami.evolve.discover_dynamics` identifies a small reversible program from binary outcomes. `resolve_commands` pays for new probe answers. `Evolve.bind_dynamics` learns phrase mappings with frozen MLX or PyTorch features. Always handle `answer=None`. [Measured scope](DYNAMICS39_RESULTS.md).

**[Contextual Relational Synthesis · 3.8](CONTEXT38.md)** · `Evolve.contextual_receiver` answers one binary question from a single prompt. `Evolve.crossed_receiver` requires a known exclusive assignment and four prompts per decision. Check `reader.accepted` and `reader.explain()` for fallback. Frozen model, opt-in, session-only. [Evidence and failure cases](CONTEXT38_RESULTS.md).

**[Receiver Synthesis · 3.7](SYNTHESIS37.md)** · `Evolve.synthesize_receiver` compares frozen readouts of paired questions. `selective=True` enables a per-example fallback. Supply disjoint teaching, selection, verification and protected data. Check `receiver.accepted` before attributing predictions to a new readout. No export. [Measured limits](SYNTHESIS37_RESULTS.md).

**[Adaptive Receiver Engineering · 3.6](RECEIVER36.md)** · `Evolve.engineer_receiver` compares the original behavior, changing the readout and training a reversible classifier. `ReceiverTrial.predict` tests new pairs within the same session. `ReceiverPolicy` also accepts your own scores. [Measured limits](RECEIVER36_RESULTS.md). Opt-in with no automatic promotion.

**[Adaptive Learning Strategy Discovery · 3.5](DISCOVERY.md)** · Use `Evolve.discover` for an experimental, reversible paired classification study on PyTorch or MLX. `StrategyDiscovery.run` accepts custom lazy training streams. Review [evidence and costs](DISCOVERY_RESULTS.md) before spending a training budget. This API cannot export or serve an adapter.

**[Receiver-Guided Relational Mastery · 3.4](MASTERY.md)** · `RSI.mastery` trains both directions of a verified pair. `MasteryGate` checks readiness and `RelationSpace` requests a separating observation before composing. [Experimental scope and evidence](MASTERY_RESULTS.md).

**[Intrinsic Relational Curriculum · 3.3](CURRICULUM.md)** · `RSI.curriculum` supervises hidden relationships on PyTorch and MLX. Use `relation_states` and `predict_coordinates` to probe transfer independently of the model's own answers. [Experimental evidence](CURRICULUM_RESULTS.md).

**[Adaptive relational learning · 3.2](ADAPTIVE32.md)** · Call `task.adapt` on an invariant task to compare supervised strategies with complete development answers. Use `task.verify_adaptation` for local recounts. [Evidence and limitations](ADAPTIVE32_RESULTS.md).

**[Relational invariant learning · 3.1](INVARIANT.md)** · `RSI.invariant` compiles verified binary cases across layouts. Train with PyTorch or MLX. A joint gate checks both orders of every required view. See [measurements and limits](INVARIANT_RESULTS.md) before enabling the experimental loss.

**[Recursive learning · 3.0](RECURSIVE.md)** · Use `RecursiveLearner.fit` on separate source skills, `ProbeSpace` for active model review and `learner.run` for a fresh skill with a locked recipe. This experimental path requires complementary A/B practice. The verifier and release gates stay outside the learned procedure.

**[Unified RSI · 2.6](RSI.md)** — `RSI.binary(records, instruction=..., labels=...)`, `RSI(lesson)` or `RSI.from_json(path)`. Start with `origami rsi --help`. After a blocked audit use `generate(prompts, original=True)` or close the session. A rejected branch cannot serve or export.

</details>

**Adapter and inference interfaces** · [Complete integration](DEVELOPER_GUIDE.md#train-from-python) · [All public exports and call signatures](SYMBOLS.md) · [CLI](#cli) · [RC1 compatibility](RC1.md)

Install `origami-local`. Import `origami`. The base package provides NumPy tools, local lesson utilities, report validation, the bundled Compiler reader and the offline Workbench. Add `[apple]` for native MLX training, Compiler fitting and serving, `[evolve]` for PyTorch Evolve training and serving, `[hf]` or `[apple]` for [portable inference](#frozen-inference), or `[compiler]` for [Compiler fitting](#compiler).

~~~python
from origami import Evolve, EvolveConfig
from origami.evolve import (
    starter, review_lesson, prepare, from_source, validate, save_lesson,
    numeric_answer, validate_report, load_verified,
)
~~~

| Need | Reference |
|---|---|
| Bring examples or a dataset | [Lesson functions](#lessons) · [JSON layout](#lesson-schema) |
| Control learning and risk | [All configuration fields](#configuration) · [Training calls](#training-session) |
| Check the deployment decision | [Report fields](#audit-report) · [Loader and inference](#deployment) |
| Inspect or intervene without training | [Session methods](#frozen-inference) · [Runtime methods](SYMBOLS.md#runtime-methods) |
| Find an unfamiliar name or older interface | [Export index with source links](SYMBOLS.md) · [Engine status](ENGINES.md) |

## Unified recursive learning

[Walkthrough](RSI.md) · [Signatures](SYMBOLS.md#rsi-methods)

| Call | Contract |
|---|---|
| `RSI(lesson, *, transfer=None, development=None, references=None, groups=None)` | Copy a short-answer lesson and optional disjoint binary panels. The group map covers all test pair IDs. |
| `RSI.binary(records, instruction=..., labels=..., wrap="plain", layouts=("last","first","bracket"), render=..., protection=...)` | Build the primary lesson, review pool, alternate layouts and test groups from labeled cases. |
| `RSI.from_json(path)`, `RSI.example(wrap="plain")` | Load a local task or generate an editable synthetic example. |
| `origami.evolve.reciprocal_readout(scores, inverse)` | Pool both directional views. Return class IDs, agreement flags and the weaker margin. A tie yields -1 for both. [Usage](MASTERY.md#pool-the-views-with-any-trainer) |
| `RSI.mastery(lesson, weight=1.0)` | Opt into supervised reciprocal training on paired reversible labels. Returns an RSI task. Inspect `report["rounds"][i]["mastery"]` and the final export decision separately. [Planner and scheduler](MASTERY.md) |
| `RSI.curriculum(lesson, rows=..., coordinates=..., objective="intrinsic", geometry_weight=2.0)` | Replace the teaching rows with staged linked pairs. Optional lists of additive path keys. Use `origami.evolve.curriculum_rows(rows, coordinates)` for the low-level compiler. |
| `task.inspect()`, `task.lesson()` | Show counts, action coverage and warnings, or copy the primary Evolve lesson. |
| `task.run(model, out=..., mode="search", **options)` | Use a fresh directory. Returns `status`, `accepted`, `work`, `seconds` and `report`. Only a completed audit has a non-null report. `records=True` enables local recount. |
| `task.run(model, out=..., baseline=True, samples=0)` | Frozen validation only. Up to 10 opt-in private misses. |
| `task.layout(name)` | Copy one target test layout, including answers. |
| `origami.evolve.GitVerifier(contracts, existing="", limit=4096)` | [Git behavior verifier](../examples/git_rules/README.md) as a context manager. |
| `task.verify_run(directory)` | Check the saved task fingerprint and recount completed private evidence without a loaded model. |
| `plan.stability(strategy="relational")` | Estimate sensitivity of a fixed plan to dropping one reference at a time. |
| `development` and `transfer` | Name each alternate layout and map it to a list of paired rows. Development is for preflight and fit. Transfer is for preflight and final audit. `record_context=(layout, groups)` adds binary layout and group identifiers to private audit records. |

## Predictive learning

[Walkthrough and local demo](PREDICTIVE_LEARNING.md) · [Public signatures](SYMBOLS.md#learningplan-methods)

- `Evolve.plan_corrections(corrections, references, *, verify, budget, choices=("A","B"))` returns a `LearningPlan`. Supply disjoint, pre-verified complementary rows. Call once on a fresh session. The plan holds private records in memory.
- `plan.forecasts` contains one `CorrectionForecast` per pair. `plan.selected(strategy)` returns IDs. `plan.estimate(strategy)` gives the group's linearized effect. `plan.job(strategy, require_positive=False)` supplies questions, pair IDs and a scheduled guide. Use that job in the same session for preflight and fit. Scores are fixed before fitting.
- Optional `transfer={"other wording": rows}` in `preflight` and `audit` checks paired token margins with routing. A tie fails. A lost complete pair or no complete baseline pair vetoes export. If preflight specifies transfer panels, pass them unchanged to audit. `check_transfer(transfer)` on a mounted adapter is diagnostic only.
- `report["planning"]` gives reference and gradient counts, elapsed seconds and aggregate forecast values. `report["transfer"]` gives counts by protected panel. Its [readout](SIGNAL_PRESERVATION.md) separates both-order first-token hits, outputs outside the choice set and missed conditional wins. The usual generation audit is separate.


## Decision-guided learning

Use [DecisionGuide](DECISION_GUIDE.md) for complementary binary questions. Pass the same guide to preflight and fit. Set `candidates=0` and use paired or adaptive rehearsal. Each ID in `discovery_pairs` occurs exactly twice in opposite label orders. No scaffold or selective routing.

| Python interface | Contract |
|---|---|
| `DecisionGuide(review, budget, scores=None, strategy="opposition", choices=("A","B"))` | Review up to 1–512 pairs per round. `review(id)` returns the trusted first-order answer or `None`. The verifier must confirm both derived answers. Each choice is one token. |
| `guide.priority(key, first, second)` | Rank a pair using the student's probability for the first label in each prompt order. `opposition` requires a score per pair. Omit scores for `uncertainty`, `inconsistency` and `random`. |
| `origami.evolve.d1.D1Scorer(folder)` | Optional MLX reader for local D1-Omni text choices. `score_pairs(states, instruction, choices)` maps IDs to probability of the first option. `read(texts, inst, options)` returns an array in option order. |
| `report["guidance"]` and `round["review"]` | Strategy, budget and aggregate counts for scoring, reviews, deferrals, confirmation and observed errors. No prompts or reviewer scores. `wrong_choices` counts pre-update mistakes, not subsequent gains. |

## Apple and application checks

- `origami.evolve.omni_prompt(text)` formats a single plain user message. Set `stop="eos"`. `origami.evolve.omni_lesson()` returns the editable inventory exercise. [MLX walkthrough](APPLE.md).
- `session.score_choices(prompt, choices)` scores 2–8 distinct single-token continuations in one prefill. A tie for first gives `choice=None`. For two choices `margin` is first minus second. For 3–8 it is best minus runner-up. Check absolute probability as well as the conditional value. Intervention calibration stays binary.
- `session.score_consensus(render, labels, tokens=None)` renders a tuple of labels in forward and reverse order. Returns remapped `first` and `second`, unanimous `answer` or `None` and two raw `readings`. Defaults to positional tokens `" A"` through `" H"`. Reversing the order does not move the middle option for odd counts. Agreement is a baseline, never a guarantee.
- `EvidenceSession.confirm(examples, *, groups, incumbent="evolve")` makes one independent comparison after fitting. [Receiver confirmation](INTEGRATION.md#confirm-a-change-of-receiver).
- `ConsensusGate(false_cost=1, review_cost=1, probe_cost=0)` checks a disagreeing verifier on held-out groups. [Confirmation and deployment](INTEGRATION.md#does-a-verifier-help).

## Lessons

[Source](../src/origami/evolve/lesson.py) · [Examples](DEVELOPER_GUIDE.md#design-the-lesson)

| Call in `origami.evolve` | Returns and contract |
|---|---|
| `starter()` | Fresh alert lesson dictionary. Includes a retry prefix, teaching pairs and protected panels. |
| `review_lesson(weight=0.0)` | Fresh selective alert lesson. `weight` sets the counterfactual loss. Starts with `candidates=0`. |
| `prepare(records, *, prompt="prompt", answer="answer", pair=None, family=None, labels=None, template="{text}", limit=128, teaching_rows=8, seed=42, protect=None)` | Lesson from an iterable of dictionaries. Selects up to `limit` rows, shuffles whole groups and assigns roles. Requires 48–1,024 selected rows. |
| `from_source(source, *, download=False, split="train", subset=None, revision=None, **options)` | Passes rows to `prepare`. Local JSON array, JSONL, CSV, Parquet or saved Dataset directory. Use `hf://owner/name` with `download=True` for a Hub split. Hub and saved Dataset paths require `datasets`. |
| `validate(lesson)` | Dictionary of role counts. Checks schema, settings, group structure and normalized prompt reuse. Raises on failure. Tokenizer checks happen in `preflight`. |
| `save_lesson(lesson, path)` | Validates, creates a new UTF-8 JSON file and returns `None`. Existing paths are refused. Size limit 32 MB. |
| `numeric_answer(text)` | `decimal.Decimal` or `None`. Accepts an entire number or an explicit final marker such as `#### 42`. Rejects ambiguous or malformed endings. |

`prompt`, `answer` and optional `pair` are distinct **source column names**. `template` must contain exactly one literal `{text}`. `labels` maps zero-based integer IDs or digit strings to text in order. `pair` names a column containing integer or string IDs. Each selected ID must occur twice. `protect` supplies `anchors` and non-target validation and test groups from another lesson. Without it, protection is synthetic. Keep official evaluation data separate.

## Lesson schema

A row contains `prompt: str`, `answer: str` and optional `pair: str`. Text must be nonblank and at most 32,768 characters each. Pair IDs have 1–100 characters. Each named pair has two different stripped answers. The tokenizer must distinguish paired answers. Use the same rendering of prompts for training and inference. The answer may need leading whitespace.

| JSON key | Type and limits for `validate` |
|---|---|
| `discover` | 1–1,024 rows. At training time pass prompt strings as `questions` and pair IDs separately. |
| `lessons` | 1–256 verified rows. Use complete pairs for positive `min_pairs`, counterfactual training or non-legacy rehearsal. Lesson files require an even batch. |
| `calibration` | 12–256 separate response rows used to fit trace filters. |
| `anchors` | 12–256 old-skill rows in complete pairs. |
| `validation` and `test` | Two dictionaries with the same keys, `target` plus 1–15 named protected groups. Each group has 1–1,024 rows. Use paired targets for a positive `min_pairs`. |
| `settings` | Keyword arguments for `EvolveConfig`. Omitted arguments take constructor defaults. |
| `scaffold` | Optional string prefix for retries, up to 32,768 characters. Include separators yourself. Keep all evaluation prompts out. |
| `unsupported` | Required exactly when selective. Dictionary of disjoint raw prompt lists `train` and `calibration` (1–256 each) and `test` (1–1,024). Reserve the name `unsupported` for this use. |

## Configuration

`EvolveConfig(**settings)` is a frozen dataclass. The following are **constructor defaults**, independent of the CLI's bundled lesson. The [generated signature](SYMBOLS.md#origamievolve) and [validation code](../src/origami/evolve/engine.py) define the exact options.

| Field | Default | Effect and allowed values |
|---|---|---|
| `rounds` | 3 | 1–12 discovery and update rounds |
| `steps` | 16 | 1–256 optimizer steps per trained round |
| `candidates` | 3 | 0–8 attempts per discovery prompt per round. Zero requires teaching data and disables search |
| `tokens` | 32 | 2–512 generated tokens, including the stop |
| `stop` | `"line"` | `"line"` for one line, `"eos"` for multiline completions |
| `depth` | 4 | 1–16 final decoder blocks, within the model's depth |
| `rank` | 8 | 1–64 LoRA rank |
| `batch` | 8 | 1–32 target rows per step. Use even values with lessons, at least 4 for new rehearsal modes |
| `seed` | 42 | Integer from 0 through 2³²−1. Hardware can still affect results |
| `lr` | 0.0005 | AdamW learning rate, 1e-7 through 0.01 |
| `rehearsal` | `"legacy"` | Retry-weighted draws. Alternatives `"uniform"`, `"paired"` and `"adaptive"` require paired teaching data |
| `frontier` | 0.8 | Fraction favoring retry discoveries in legacy sampling, 0–1 |
| `policy` | `"invariant"` | `"replay"` rehearses old answers and matches teacher distributions. Invariant adds a paired drift penalty |
| `curriculum` | `off` | Use `RSI.curriculum` to prepare `shuffle`, `staged`, `category`, `output` or `intrinsic`. Requires supervised paired training and at least two adapted blocks. |
| `receiver_weight` | `0.0` | Reciprocal first-token loss in [0, 10]. Positive values require supervised paired training without other pair losses. |
| `geometry_weight` | `2.0` | Additional alignment loss weight in [0, 10]. Ignored for ordinary cross-entropy controls. |
| `format_objective` | `off` | Opt in via `RSI.invariant`. Use `random`, `augment`, `consistency`, `worst` or `relational` with supervised paired batches divisible by four. |
| `format_weight` | `0.35` | Multiplier on the extra format loss, from 0 through 2. Both augmentation controls ignore it. |
| `preserve_format` | `False` | Required by `adapt`. Reject a stopped A/B response becoming invalid in any target layout, even if the previous letter was wrong. Requires a format objective. |
| `transfer_guard` | `margin` | Protect conditional pairs, add individual first-token retention with `first`, or also require correct stopped answers to survive with `stopped`. Explicit guards require transfer panels. |
| `review_output` | False | Decode pending guided examples to compare conditional, first-token and full response errors. Always enabled in output mode. |
| `preserve_target` | False | Reject any previously correct target answer lost on validation or final audit. |
| `interference` | 0.0 | 0–2 [offset penalty](SIGNAL_PRESERVATION.md) for complementary single-token pairs. Requires `candidates=0` and `paired` or `adaptive` rehearsal |
| `counterfactual` | 0.0 | 0–2 paired training weight. Positive values require teaching and evaluation pairs |
| `refresh` | `True` | Refresh trace references during training |
| `max_ppl` | 65.0 | Discovery perplexity limit, 1–100,000 |
| `max_z` | 4.5 | Discovery residual cutoff, 0–20 |
| `max_drift` | 0.2 | Maximum relative rise in reference perplexity at validation, 0–1 |
| `max_relative` | 0.04 | Relative adapter norm limit, 1e-8 through 0.25 |
| `project` | `False` | Contract oversized updates before round validation |
| `step_projection` | `False` | Contract after each optimizer step. Mutually exclusive with `project` |
| `scoped` | `False` | Learn a per-prompt switch. If disabled the retained adapter is always active |
| `support` | 0.5 | Tighten the switch cutoff toward the lower positive score range, 0–1 |
| `selective` | `False` | Learn an additional review boundary. Requires `scoped=True` and unsupported panels |
| `max_false_activation` | 0.0 | Allowed fraction of unsupported prompts activating the adapter, from 0 inclusive to 1 exclusive. Positive only with selective mode |
| `min_accuracy` | 0.8 | Target audit accuracy floor, 0–1 |
| `min_pairs` | 0.7 | Fraction of target pairs with both correct, 0–1. Use zero for unpaired tasks |
| `min_class_recall` | 0.0 | Lowest acceptable recall among observed target answer classes, 0–1 |

**Preset differences.** `starter()` enables scope and uses 24 steps, 6 tokens and learning rate 0.001. `prepare` enables scope, uses replay, 24 steps, 16 tokens and 0.001, and disables the pair floor for unpaired data. `review_lesson()` uses scope, selective review, replay, 32 steps and supervised practice. Inspect `lesson["settings"]` or `report["settings"]` before comparing runs. [Rehearsal mechanics](REHEARSAL.md)

## Training session

`Evolve.relation_states(prompts, original=False)` returns last-prompt residuals before the final decoder block for direct, unrouted diagnostics. `origami.evolve.predict_coordinates(primitive_states, primitive_targets, query_states, ridge=0.1)` estimates coordinates from a separate labelled panel. [Scope, limits and worked example](CURRICULUM.md).

`Evolve(model, *, config=EvolveConfig(), device="auto", max_weight_gb=4, backend="auto")` opens a local PyTorch (`hf`) or MLX (`mlx`) causal decoder from a folder or cached ID. Use a context manager for one job. `device` supports `auto`, `cpu`, `cuda` and `mps`. `max_weight_gb` is greater than 0 and at most 64. Total runtime memory may exceed that value. Prompts plus generation budget must fit the smaller of model context and 1,024 tokens.

**Lifecycle** · open → optional plan → optional preflight → fit once → audit once → save report → export on acceptance → close. Load the adapter for inference in a separate session. [Exact signatures](SYMBOLS.md#evolve-methods) · [Runnable example](../examples/generative/custom_evolve.py)

~~~text
preflight(questions, validation, *, anchors, lessons, calibration, tests,
          scaffold="", unsupported=None, reject_calibration=None,
          unsupported_test=None, transfer=None, discovery_pairs=None, guide=None, development=None) -> None

fit(questions, validation, *, anchors, verify, scaffold="", calibration=None,
    lessons=None, unsupported=None, reject_calibration=None, progress=None,
    discovery_pairs=None, guide=None, development=None) -> dict

audit(tests, *, predictions=False, unsupported=None, records=False, transfer=None,
      record_context=None)
    -> dict or (report, base_predictions, deployed_predictions)
~~~

- `questions` is a list or tuple of 1–1,024 distinct raw prompts. `discovery_pairs` is an aligned list or tuple of nonempty string IDs, each exactly twice, or `None`. Supply IDs explicitly for known contrasts. Pair-aware search without IDs uses a restricted inference heuristic.
- `preflight` checks encoding, token budgets and overlap without scoring. Supply complete rows for lessons and calibration here. `fit` alone also supports omitted lessons for search-only training and uses anchors if calibration is omitted. The complete lesson format has stricter requirements.
- `verify(prompt, completion) -> bool` receives the raw prompt and stripped text. It must accept every teaching answer. In generative search, a candidate needs a passing verifier **and** the trace checks to enter practice. Built-in evaluation compares stripped answers exactly.
- `progress(event)` receives `stage`, `round`, `elapsed` and cumulative `work`. Validation also includes `correct`, `n`, `promoted` and `reasons`. Callback errors propagate. On training failure discard the session.
- For selective jobs pass negative training prompts to `unsupported` and calibration prompts to `reject_calibration` in preflight and fit. Pass the negative test list as `unsupported_test` in preflight, then as `unsupported` in audit.
- `fit` returns an intermediate report. `audit` seals the job and scores disjoint examples once. `predictions=True` changes its return type to a triple with predictions by group. `records=True` separately retains private rows for `save_predictions`. Start a fresh job after an audit error.

| Method | Result |
|---|---|
| `report()` | Deep copy of the current fitted or audited report |
| `save_report(path)` | New JSON file, returns `Path`. Save **after audit** for deployment |
| `save_predictions(path)` | Private JSONL, returns `Path`. Requires `audit(..., records=True)` |
| `export(path)` | New safetensors file, returns `Path`. Requires an accepted, unchanged audited adapter |
| `close()` | Releases session resources. Automatic on context exit |

Use existing parent directories and new filenames on a filesystem supporting hard links. The Python example saves a report and any accepted adapter. The CLI also exports `index.html`.

## Audit report

`validate_report(data) -> EvolveConfig` takes a **parsed final report**, checks structural and numerical consistency and raises `ValueError` on inconsistent evidence. A valid report may have `accepted=False`. Always check the decision separately. [Validator](../src/origami/evolve/evidence.py) · [Read a real report](DEVELOPER_GUIDE.md#read-the-audit)

| Key | Meaning |
|---|---|
| `schema`, `settings`, `parameters` | `origami.evolve.v1`, effective configuration and trainable parameter count |
| `rounds[i].search` | Attempts, archive size and discoveries that needed retries. Archive size alone cannot tell you which rows were used |
| `rounds[i].training.rehearsal` | When present, `eligible_pairs`, `lesson_rows`, `archive_rows`, `distinct_rows`, `peak_reuse` and `returned_pairs` describe actual sampling |
| `rounds[i].training.projection` | With per-step projection, `peak` is the largest proposed relative norm and `contractions` counts rescalings. Round projection uses `rounds[i].proposed_relative`. `relative` is the evaluated size |
| `rounds[i].candidate`, `retained`, `promoted`, `reasons` | Validation scores before and after the decision, whether the round was kept and why it rolled back |
| `audit[group]` | Final deployed behavior compared with the base. Counts include `n`, `initial`, `correct`, `lost`, `gained`, `changed`, `pairs`, `both`, `initial_pairs` and `lost_pairs` |
| `forced[group]`, `routed[group]` | With scope enabled, scores with the adapter always on and the number of requests routed to the adapter |
| `classes`, `unsupported` | Per-target-label counts in first-occurrence order. Selective jobs also count unsupported activations, answers and forced answers |
| `work`, `setup_seconds`, `fit_seconds`, `audit_seconds` | Updates, attempts, position counts and elapsed stage times. Positions are workload indicators |
| `accepted`, `reasons`, `identifier` | Final export decision, any blocking reasons and the audited fold identifier |
| `predictions_sha256` | Optional digest of the exact private JSONL bytes. The file includes prompts, expected answers and predictions |

**Two separate decisions.** Validation requires a strict target gain over the retained branch, no drop in complete target pairs, no previously correct protected answer lost and acceptable update size and reference drift. A failed round restores the previous branch. Export requires at least one promoted round, strict target gain over the base on the final panel, the configured target and paired floors, a nonzero original baseline for each old skill and no losses on those skills. Class and unsupported activation limits apply when enabled. A passing run can still lose individual **target** answers or fail on other distributions.

## Deployment

~~~text
load_verified(model, fold, report, *, device="auto", max_weight_gb=4, backend="auto") -> Evolve
~~~

Pass the original model folder or cached ID, a **file path** to `skill.safetensors` and a **file path** to `report.json`, in that order. Enter the returned session with `with`. The loader checks acceptance, report consistency, base compatibility and adapter integrity. Treat both files as trusted inputs. Checksums cannot establish authorship. The fold is specific to Evolve. Direct `mount` is a lower-level operation that bypasses the full report workflow.

| Method | Return and behavior |
|---|---|
| `route(prompts)` | List of booleans. True activates the adapter. With scope disabled every entry is true. This says nothing about correctness |
| `generate(prompts, *, original=False, fallback=False)` | List of strings or `None`, in order. Greedy generation. `original=True` bypasses the adapter. In ordinary scoped mode, bypass uses the base. In selective mode, bypass defaults to `None`. `fallback=True` permits base answers on bypass. An unfinished answer can also be `None`. After a blocked audit, only `original=True` may serve answers. |
| `decide(prompts)` | Selective mode only, after a passing audit or verified load. One dictionary per request with `action` (`answer` or `review`), `answer` (text or `None`), `routed` (bool) and `reason` (`answered`, `outside` or `no completion`) |

Supply 1–1,024 raw prompt strings as a list or tuple, even for one prompt. The checkpoint and prompt format must match training. Keep unsupported traffic out of automatic dispatch. Inspect [the review example](REVIEW.md) for a real failure on unseen labels.

## Frozen inference

`origami.from_pretrained(model, *, backend="auto", device="auto", download=False, revision=None, max_weight_gb=24, autonomous=False)` normally returns a context-managed portable `Session`. This is a different interface from Evolve. Use `backend="hf"` for dense PyTorch or `"mlx"` with [supported Apple models](PORTABLE.md). For a context runtime, see `origami.autonomous` and [Runtime](AUTONOMOUS.md).

| Session method | Result |
|---|---|
| `measure(first, second)` | Dictionary of `layers`, `last` and `pooled` cosine similarities |
| [`states(texts, *, layer=None, pooled=False)`](#choosing-a-layer-and-pooling) | One row per text. Inspect `session.layers` before selecting a depth |
| `learn(pairs, protect=...)` | A model-bound `Transform` from ordered before/after strings. Save with `direction.save(path)`, reload with `Transform.load(path)` |
| `rank(source, candidates, relation=...)` | Ranking with `order`, `answer` and `reason`. A small gap can yield no answer |
| `reconstruct(source, relation, also=...)` and `match(target, candidates)` | Build a target before seeing candidates, then rank them. Inconsistent paths may raise `ReconstructionError` |
| `audit(prompt, relation, strength=..., layer=...)` | Four next-token reads. Inspect `baseline`, `intervention`, `restored`, `repeatable` and `js_bits` |
| `calibrate(pairs, checks, confirm=..., protected=...)` | A calibration decision from distinct probing, confirmation and protection prompts. [Calibration formats](CALIBRATION.md) |
| `sensitivity(source, donor, target=..., ...)` | Receiver-specific probe and optional transfer checks. [Sensitivity examples](SENSITIVITY.md) |
| `generate(prompt, ...)` | One text string. Optionally supply a relation, reconstructed target or plan. Edits are transient |

[Runnable example](DEVELOPER_GUIDE.md#work-without-training) · [Exact session signatures](SYMBOLS.md#session-methods) · [Evaluation suites](ACCEPTANCE.md)

### Choosing a layer and pooling

`session.states(texts, *, layer=None, pooled=False) -> numpy.ndarray` returns a copy of shape `(len(texts), session.width)` in input order. For a standard portable decoder, use `session.layers` or `session.info["layers"]` to discover the three supported block numbers without running a prompt. `measure(a, b)["layers"]` reports the same depths after reading two texts.

| Argument | Contract |
|---|---|
| `texts` | List or tuple of 1–256 nonempty strings. Each must fit the model's session limit. At most 16,384 total tokens across distinct strings per call. Duplicates retain their positions in the result. |
| `layer` | A member of `session.layers`. The default `None` selects `session.layers[1]`. Numbers refer to outputs after that many blocks. Invalid depths raise `ValueError`. |
| `pooled` | `False` returns the last token's state. `True` averages token states after individual L2 normalization, including any special tokens encoded by the backend. The mean is not necessarily unit length. |

With a session open and a list of strings called `texts`, read the first available block.

~~~python
depth = session.layers[0]
matrix = session.states(texts, layer=depth, pooled=True)
assert matrix.shape == (len(texts), session.width)
~~~

Use `session.profile` to guard against mixing checkpoints or runtimes and store the layer and pooling choice separately. Each call reads the texts again. [Runnable batch example](DEVELOPER_GUIDE.md#read-a-batch-of-hidden-states) · [Shelf Finder](../examples/shelf_finder/README.md)

## Compiler

Import `Compiler` from `origami`. The bundled synthetic profile works on a constrained set of named-record tasks. [Try a complete example](DEVELOPER_GUIDE.md#compile-a-relationship) · [Method signatures](SYMBOLS.md#compiler-methods)

- `Compiler.load(path=None)` returns a reader. Omit the path for the bundled profile. `reader.save(path)` creates a new JSON file.
- `reader.compile(text, choices)` returns diagnostics including `status`, `candidate`, `focus`, `trace` and `scores`. Inspect failures before acting on a candidate.
- `reader.answer(text, choices, mode="safe")` returns `answer`, `route`, `diagnostics` and `seconds`. Without a model, safe mode returns a supported answer or abstains. Keep `answer=None` as an explicit unresolved result.
- `Compiler.fit(rows, backend="mlx")` uses MLX. Choose `backend="torch"` for PyTorch. Both export JSON profiles. Each row has `text`, `choices` and `answer` as a matching string or zero-based index. Optional `group` links aligned variations with identical ordered choices. Split by group and evaluate unseen wording separately.

## Adaptive evidence integration

[Worked example, equations and failure handling](INTEGRATION.md) · [Session methods](SYMBOLS.md#evidencesession-methods) · [Controller methods](SYMBOLS.md#evidenceintegrator-methods)

- `origami.EvidenceSession(model, run, *, template="{text}", device="auto", backend="auto", layer=None, max_weight_gb=4, false_cost=1.0, on_error="raise")` manages two local HF or MLX decoders. Call `fit(examples, groups=...)` once, then `decide(texts, blocked=..., policy="adaptive")` for a list of `EvidenceDecision` records. `measure(texts)` exposes states, raw outputs and route flags. Never use diagnostics to override a refusal.
- `origami.EvidenceIntegrator(false_cost=1.0)` is NumPy-only. Fit with `fit(states, answers, targets, groups=..., routed=...)`. Call `decide(states, answers, routed=..., blocked=..., policy=...)`. Keep the layer, template, basis and checkpoint fixed. Discard the fitted object after a model change.
- `decision.to_dict()` serializes a trace. `decision.restrict(evolve=..., frozen=...)` removes a proposal if neither application branch cleared it. `None` means review. Scores are raw fitted values.
- `load_verified` normalizes safetensors decoding errors to `ValueError`. Missing files can raise `OSError`. Keep strict loading by default. The explicit session review mode handles load failures without answering.

## CLI

Run `origami evolve COMMAND --help` for flags. [All examples](DEVELOPER_GUIDE.md) · [Implementation](../src/origami/evolve/cli.py)

| Command | Inputs and outputs |
|---|---|
| `demo` | Recorded pass and rejection. No training |
| `init FILE` | Write an editable starter. Add `--review` for selective mode |
| `prepare SOURCE --prompt COL --answer COL --out FILE` | Build a lesson. Optional `--pair`, `--protect`, `--labels`, `--template` or `--unsupported` |
| `run --model MODEL --lesson FILE --check` | Load and check inputs without scoring. Omitting `--lesson` selects the bundled starter |
| `run --model MODEL --lesson FILE --out NEW_DIR` | Train, audit, write report and HTML, and export on pass. `--predictions` adds private rows |
| `compare DIR --model MODEL --text TEXT` | One JSON answer comparison using a verified fold. Omit `--text` to read standard input. Literal `\n` in `--text` becomes a newline |

For `run`, exit 0 can mean a successful check or a passed run. Exit 1 indicates a runtime/input failure. Exit 2 can mean a completed rejection **or** a CLI syntax error. Check the report and stderr for that exact run. A missing adapter, malformed evidence or any loader error should leave the previous deployment in place.

## Relational Signal Preservation

[Train and audit swapped-choice pairs](SIGNAL_PRESERVATION.md) with `EvolveConfig(interference=0.4, counterfactual=0.4, candidates=0, rehearsal="paired")`. Experimental on PyTorch and MLX. The penalty targets unequal margins. Test transfer on unseen formats before export.
