# 11.6.0 · Teaching when a rule applies

- Compare strategies on the same requests with [Evolve.harness](docs/HARNESS.md). Check fresh examples, collect independently verified lessons and audit a reloaded model with the hints removed.
- Use [paired contrasts](docs/CONTRAST.md) and [verified outcomes](docs/VERIFIED_OUTCOMES.md) to check whether a change follows the rule across different wordings. Optional training losses support PyTorch and MLX.
- [Discover a useful lesson](docs/LESSON_DISCOVERY.md) with bounded observations, independent confirmation and a review budget.
- Fit a [RelationalTransform](docs/RELATIONAL_TRANSFORM.md) on frozen states. Teach [RelationalPolicy](docs/RELATIONAL_POLICY.md) when to apply, reverse, combine or skip the edit. Try the [offline example](examples/relational_policy.py).
- These APIs are experimental and opt-in. Callers supply the candidate relations, representations and verifier. Both tested models passed the withheld combination on 27 of 32 pages, and both lost previously correct answers on other active requests. Existing training and serving defaults are unchanged.

# 11.5.0 · Blind grading and candidate coverage

- Freeze held-out predictions with `task.propose()` and [grade them later](docs/TASKS.md#blind-predictions-and-candidate-coverage) against independent references. Keep the private export and its original journal. Audit answers stay out of training.
- Measure which subgroups never received a correct candidate. Use `expand` to check rivals from a supplied catalog before buying an observation. Try the [parcel example](examples/blind_tasks.py).
- Use `task.ranked()` for a single response containing several candidates. Separate draft requests, candidate counts, physical model calls and declared host lookups. The Workbench reports unknown model usage explicitly.
- Fix silent changes to observations and false ties when callbacks reuse list buffers. Rerun affected checks with the original evidence. Existing journals are unchanged.
- Defer on malformed ranked JSON or custom decoder rejection while preserving valid alternatives for coverage. Errors from the independent checker remain visible.

# 11.4.1 · Isolate task verification from in-place edits

- Fix a case where a callback could change the data used to grade its own answer. This could admit a wrong result to memory or reject a correct result in practice and misgrade a held-out audit.
- Snapshot each record before an iterator can reuse its buffers. Give each planning, generation, prediction and observation call a separate copy of the selected input. A custom checker sees the original row. When using a target column, unrelated fields need no copy.
- Existing journals stay intact. If you used mutable inputs with 11.4.0, [recheck affected answers](docs/TASKS.md#input-isolation) against independent originals before reuse.

# 11.4.0 · Verified task sessions

- Connect a local model or Python function to [Evolve.task](docs/TASKS.md). Process bounded slices of CSV, JSONL, dataset splits or iterators with independent labels or a custom verifier.
- Score held-out cases with `audit=True`. Keep audit outcomes out of reusable answers and lessons, separate declared groups, and prepare reviewed practice pairs for `EvolveJob.from_rows`.
- Investigate follow-up questions under a read and cost budget. Recheck prices before reusing a question. Replay an exact set of expected keys and distinguish cached drafts, fresh generations and incomplete outputs.
- Use the [offline walkthrough](examples/verified_tasks.py) or [local model example](examples/model_tasks.py). The task API shares its journal with [Coding Engineer](docs/CODING_ENGINEER.md). Existing journals remain readable. Older receipts lack the new cost breakdown.

# 11.3.0 · Coding Engineer, Investigator and NEXUS

- Use [Coding Engineer](docs/CODING_ENGINEER.md) to keep verified helpers and tests in a scoped SQLite session, check new combinations, replay previous skills and assess consolidation costs. The host supplies generation, isolation and independent verification.
- Run `origami investigate demo` offline. [Investigator](docs/INVESTIGATOR.md) finds a separating observation among supplied possibilities, records independent evidence and can abstain.
- Protect NEXUS evaluation history across failed callbacks and rollback. Older journals remain readable for inspection. They need fresh evidence in a new session before qualification. [Migration guidance](docs/NEXUS11.md).
- Track the usability of intermediate model checkpoints and review changes across multiple question formats. These features are opt-in. The controlled demos and model studies have separate outcomes.

The development milestones below ship together in this release.

## 11.3 · Transformation-Invariant Active Learning

- Ask for one verified outcome across several phrasings. Fit a bounded decision adjustment while constraining drift on historical disputes.
- Require correct decisions across unfamiliar phrasings and opposing cases before deployment. Inspect which errors exceed the range of the existing correction.
- [API](docs/INVARIANT113.md) · [Two-model results](docs/INVARIANT113_RESULTS.md) · [Protocol and reproduction](examples/invariant113/README.md).

## 11.2 · Active Interference Discovery

- Choose informative disagreements under an explicit review budget. Project verified changes away from historical switches. Replay the exact review order and roll back the complete intervention.
- Inspect the range of answers reachable with a fixed set of reviewed questions. Enforce an independent check against the earlier isolated receiver as well as the frozen and full endpoints.
- [API](docs/ACTIVE112.md) · [Measured transfer and limitations](docs/ACTIVE112_RESULTS.md) · [Reproduction](examples/active112/README.md). Both study exports remained blocked.

## 11.1 · Predictive Interference Isolation

- Measure the correction strength at which a binary answer changes. Fit a constant or one additional hidden-state direction using verified repair pairs and previous gates.
- Block isolated exports on losses against either endpoint. Replay calibration and undo without editing base weights.
- [Walkthrough](docs/ISOLATION111.md) · [Two-model study](docs/ISOLATION111_RESULTS.md) · [Recount](examples/isolation111/README.md). Both real candidates failed independent qualification.

## 11.0 · Generalized Bounded RSI

- Compile paired corrections from application events, documents, single-turn conversations and dataset iterables. Request decisive answers from an external verifier.
- Learn one shared binary receiver with a bounded rehearsal loop. Replay private journals, undo lessons and require separate qualification before exporting a prompt-free receiver.
- Observe short text with the experimental mixed Inkling Mini reader or supported MLX and Hugging Face backends. Hand approved evidence to the separate text trainer with fresh evaluation.
- [Walkthrough](docs/NEXUS11.md) · [Flagship study and limitations](docs/NEXUS11_RESULTS.md).

## 10.5 · Receiver-Verified Relational Equivalence

- Anchor earlier skills to actual parent successes. Use bounded extra decodes to check risky development answers and compare checkpoints under matched access.
- Audit a single answer or a four-request family offline. Inspect per-state counts, generation work and corrected alerts in Python and local reviews.
- Replay the query schedule, grades, nominations and decision. Existing modes keep their original defaults.
- [Usage](docs/EQUIVALENCE105.md) · [Study and limitations](docs/EQUIVALENCE105_RESULTS.md).

## 10.4 · Relational Capability Tracking

- Add opt-in fixed development probes to inherited shared-adapter training on MLX and PyTorch. Check earlier answers, opposing requests and changes in presentation.
- Compare matched training-loss, validation-loss and positive-margin selectors. Inspect every measured step and its additional cost in Python or the offline HTML review. Preserve existing defaults and separate export gates.
- [Development guide](docs/TRACKING104.md) · [Experiment and limitations](docs/TRACKING104_RESULTS.md).

# 10.3.0 · Adaptive Consolidation Windows

First public package since 10.0.0. Includes the 10.1 and 10.2 development work below.

- Add [checkpoint windows](docs/WINDOWS103.md) for inherited relational rehearsal and Homeostasis. Keep the most promising intermediate state in memory, spend one development check per epoch and require an independent audit before export.
- Inspect `SharedResult.selected_step` and `window_history()`. See the chosen checkpoint, training continuation and signal history in the offline HTML review. Existing calls use their original epoch boundaries.
- Reproduce the [Qwen3-4B comparison](examples/windows103/README.md) and review [candidate and retained results](docs/WINDOWS103_RESULTS.md). Recount the nine runs without a model using `python examples/windows103/recount.py`. Both intermediate selectors approved the same checkpoint. It gained 29 reminder answers and lost one earlier calendar answer on an outside panel.

## 10.2 · Relational Homeostasis

- Add [memory-only, automatic and shared-weight paths](docs/HOMEOSTASIS102.md) to completed courses with a verified shared parent. Check deployment of each artifact separately.
- Use verified paired replay, fast memory support, preservation margins, effective DeltaAnchor contraction and private block restoration on MLX and Hugging Face PyTorch.
- Add an aggregate offline review, replay checks and a [reproducible Qwen3-4B continuation](examples/homeostasis102/README.md). The strict controller can reject every segment. Epoch-level recovery is an explicit experiment.

## 10.1 · Adaptive consolidation

- Rehearse complete verified practice pairs, allocate training weight by paired receiver errors, and optionally compare a fresh start with inheritance within one explicit update budget.
- Qualify a single adapter against both the earlier shared state and the active named skills. Check protected answers, reload before export and serve every prompt through one fixed adapter.
- Review [qualification and limits](docs/ADAPTIVE_CONSOLIDATION.md) or [reproduce the experiment](examples/consolidate/README.md). The original named routes stay unchanged.

# 10.0.0 · Unified Bounded RSI

- Use `origami.api` to bind a local checkpoint, protect existing answers, inspect and train paired lessons, evaluate and export approved revisions. Keep earlier root imports available on demand.
- Replay the exact active set before export. Require all lessons by default and close explicit subsets over their dependencies. Show forced interference by protected task in offline reports.
- Inspect paired hidden states and fit an experimental reversible one-row repair under separate diagnosis, fitting, qualification and restoration checks. Verify arbitrary paired artifacts through an application checker.
- Stop greedy single-prompt MLX decoding at the first complete line or stop token. Expose the optional SciPy dependency for permutation fitting.
- Include a [Qwen3-4B study](docs/PROGRESSIVE.md), [reproduction scripts](examples/progressive/README.md) and [developer walkthrough](docs/UNIFIED.md). No checkpoints or private histories are distributed.

# 9.1.1 · Application readiness and reproducible serving

- Declare required routes, block incomplete exports and replay live and digest-bound serving calls. Runtime qualification and inference now process prompts individually, including base bypass and receiver readout. Expect lower throughput on large lists.
- Explain every gate, training gains, retries and recorded costs in status and offline reports. Export private paired outcomes and compare the original native foundation on later lessons.
- Apply decimal mastery and runtime floor thresholds exactly at whole-count boundaries. Older ledgers retain their historical verification rules. Use a fresh run for new learning.
- Add a local backend doctor, contextual pair errors and the [installed workshop](docs/READINESS.md). Score complete requests, unfamiliar wording and deferrals outside training. No promotion thresholds were relaxed.

# 9.1.0 · Bounded RSI and Relational Mastery Verification

- Add an opt-in `RelationalMasteryGate` for wording, reversal, distractors and composition. Check earlier routes before every new record and replay the decisions offline.
- Add `foundation` and `mastery` training histories, `LearningOutcome.measure` and `origami runtime compare`. Existing courses continue to default to a fresh start.
- Include a [settings assistant](examples/mastery91/README.md), [developer guide](docs/MASTERY91.md) and [matched study](docs/MASTERY91_RESULTS.md). The new checks are optional and limited to exact two-way decisions.
- Refresh the README, Ori artwork, Workbench walkthrough and agent instructions with reproducible Bounded RSI examples. The study found transfer on SmolLM and no net family gain on Qwen. General compounding remains unproven.

# 9.0.0 · Unified Recursive Learning Runtime

- Added [LearningRuntime](docs/RUNTIME.md), `compile_course` and `origami runtime` for local MLX and PyTorch courses. Keep a revision per approved skill and recheck decisions without a model.
- Added paired hidden-state readers, verified rehearsal, diagnosis across lessons and four independent settings for learning history. Explicit skill selection preserves a frozen base path.
- Added guarded review, offline HTML reports and digest-bound serving exports. Keep the private ledger separate from deployment.
- Added [Forge](examples/forge/README.md), a proposal-only Git attributes assistant, and a [two-model study](docs/RUNTIME_RESULTS.md). The existing compiler and job interfaces remain available.

# 8.0.0a1 · Autonomous Learning Diagnosis

- Added opt-in `DiagnosisPolicy` and `Diagnosis` for costed evidence selection, conditional paths, stop decisions and one externally verified sandbox retry. Includes fixed and greedy comparators, support thresholds, authorization callbacks and receiver-bound persistence.
- Added a local worked example, MLX and PyTorch probes, old-skill rechecks and a BANKING77 replay. See [conditions, negative results and costs](docs/EVOLVE80_RESULTS.md). Existing training, inference and promotion defaults stay unchanged.

# 7.9.0a1 · Relational Credit Assignment

- Attribute failures to sufficient changes or interacting sets of changes. Expose missing evidence, multiple solutions and reversals.
- Fit and reload a numeric intervention policy. Check paired regressions before promotion. Keep a verified answer or try at most one candidate in an application sandbox.
- Add a [local two-backend workflow](examples/credit79/README.md), a [study of verified and unchecked repair](docs/EVOLVE79_RESULTS.md) and dependency-light unit tests. No changes to existing inference defaults.

# 7.8.0a1 · Autonomous Relational Scope Discovery

- Identify the supported operation from verified counterfactual responses, then teach a portable, receiver-bound readout to propose it on new wording.
- Authorize at most two reversible native reads, check agreement, compare answers and defer on missing, conflicting or stale skills. Add an optional final-clause veto and support pinned 7.7 histories.
- Include [local MLX and PyTorch examples](examples/scope78/README.md), [evaluation and costs](docs/EVOLVE78_RESULTS.md) and regression tests. Research alpha. No change to prior default model behavior.

# 7.7.0a1 · Relational Memory Lifecycle

- Adds a model-specific readout for delivery instructions, scope and targeted withdrawals, with development selection and optional response-profile features.
- Adds bounded event histories, conflict and expiry checks, counterfactual previews, review holds and event-bound reversible numeric skill versions.
- Adds [offline examples](examples/lifecycle77/README.md) and [MLX and PyTorch evaluation](docs/EVOLVE77_RESULTS.md). Approval and scope remain application responsibilities. No migration of earlier skills or automatic deployment.

# 7.6.0a1 · Temporal Relational Intelligence

- Trains a temporal readout on six checked outcomes per request. Supports fixed lifetimes, immediate and scheduled changes, default recall, clarification and handoff.
- Adds protected rank-one revisions and per-subject version isolation with explicit admission, digest checks and rollback. Shared writes remain experimental.
- Includes a [local demo](examples/temporal76/README.md), [integration guide](docs/EVOLVE76.md) and [MLX and PyTorch findings](docs/EVOLVE76_RESULTS.md). The application must verify durable changes.

# 7.5.0a1 · Relational Applicability Learning

- Adds [a conditional readout](docs/EVOLVE75.md) on frozen MLX and PyTorch model states. Learn when to apply, reverse or override a preference, request evidence, or preserve ordinary behavior.
- Adds scope checks, optional development calibration, a single independently verified clarification, rollback and hash-bound numeric controller files. The 7.4 preference adapter is separately managed.
- Adds [an offline demo](examples/applicability75/README.md) and [a blind comparison and follow-up](docs/EVOLVE75_RESULTS.md). Use for review. General applicability and error-free routing remain open.

# 7.4.0a1 · Autonomous Evidence Discovery and Internalization

- Adds [local evidence investigation](docs/EVOLVE74.md) with provenance groups, calibrated voting, priced observations, abstention and repeated event verification.
- Adds a reversible final-MLP Evolve update for two one-token labels on dense MLX and PyTorch decoders. Includes checked persistence, bounded retries and opt-in scoped recall.
- Adds a [shipping demo](examples/internalize74/README.md), [cold tests and negative findings](docs/EVOLVE74_RESULTS.md). A learned default can override explicit instructions. Prior skills and default inference paths are unchanged.

# 7.3.0a1 · Autonomous Concept Resolution

- Adds [ConceptResolver and ResolutionProbe](docs/EVOLVE73.md) with per-role diagnosis, priced questions, queue ranking, independent decision checks and a scope-bound fact ledger.
- Adds a [local account example](examples/resolution73/README.md) and [model evidence](docs/EVOLVE73_RESULTS.md) on both backends. Prior APIs and model weights are unchanged.

# 7.2.0a1 · Relational Concept Grounding

- Adds [ConceptGrounder](docs/EVOLVE72.md) for separately affine operators, including 16 counterfactuals, agreement across aligned restatements and protected native calls.
- Adds [a shipping review](examples/grounding72/README.md) and [evidence](docs/EVOLVE72_RESULTS.md) on Qwen and SmolLM. Single-prompt changes remain experimental and disabled by default. No migration of older skills.

# 7.1.0a1 · Learned Relational Operators

- Adds [RelationalOperator](docs/EVOLVE71.md) on top of three ordered skill references. Fit a continuous conditional outcome on verified triples and synthesize it before looking at any answer candidates.
- Supports direct matching, calibrated native attention, bounded rank and refinement, rejection of incompatible skill maps and separate local checkpoints.
- Includes a [shipping example](examples/operators71/README.md) and [two-backend study](docs/EVOLVE71_RESULTS.md). New crossings worked. A tuned conventional bilinear network was competitive. No change to automatic training or serving defaults.

# 7.0.0a1 · Latent Skill Composition

- Adds [LatentComposer](docs/EVOLVE70.md) with independently fitted continuous skill maps, reversible save and reload, an external similarity baseline and a calibrated native attention intervention on PyTorch and MLX.
- Includes a [travel desk demo](examples/latent70/README.md), replayable comparison and [paired results](docs/EVOLVE70_RESULTS.md) including removed skills, broken pair links and reassigned answers. Both models composed the fields. The internal intervention did not establish an advantage over direct matching.
- Opt-in research preview. No changes to existing training, inference or publication defaults.

# 6.9.0a1 · Relational Transport

- Adds [RelationalTransport](docs/EVOLVE69.md) to send predictions from a trained source reader into one to four slots in a frozen decoder. Refit small, bounded vectors from isolated code examples on PyTorch or MLX.
- Includes template verification and selection, explicit token and ablation controls, checked abstention and a [ticket demo](examples/transport69/README.md).
- Reports the [held-out comparison](docs/EVOLVE69_RESULTS.md). Visible inputs tied or beat internal transport. An exact rule remains preferable when available. No changes to existing training or serving defaults.

# 6.8.0a1 · Relational Invariant Consolidation

- Adds [InvariantConsolidator](docs/EVOLVE68.md), a reversible, single-direction adapter at the input to the last transformer block. Supports local MLX and HF PyTorch decoders.
- Compares actual label margins and hidden displacement across lessons. Includes individual and pair guards, rollback, counterfactual reversal and standalone research checkpoints.
- Includes [eight-lesson experiments](examples/consolidate68/README.md) and a [study report](docs/EVOLVE68_RESULTS.md). Existing training, inference and publication defaults stay unchanged.

# 6.7.0a1 · Relational Invariant Memory

- Adds [InvariantMemory and boundary_pair](docs/EVOLVE67.md) for continual binary learning on one LoRA adapter with verified cutoffs or measured neighboring examples.
- Adds a per-lesson retention audit, strict check vetoes, rollback, exact private replay and weights-only research checkpoints. Existing training and deployment defaults stay unchanged.
- Includes [reproduction scripts](examples/memory67/README.md) and [results](docs/EVOLVE67_RESULTS.md) for executable policies and public intent tasks.

# 6.6.0a1 · Relational Consequence Verification

- Adds [ConsequenceVerifier and Consequence](docs/EVOLVE66.md) for local MLX and PyTorch. Preview a question, verify competing outcomes, construct integer counterexamples and replay trusted receipts.
- Adds [reproducible checks](examples/consequence66/README.md) for 6.5 confusions, public effects, SQLite rules and role reversals. [Results](docs/EVOLVE66_RESULTS.md) distinguish question selection from answer prediction. Existing deployment and training defaults stay unchanged.

# 6.5.0a1 · Semantic Relational Equivalence

- Adds [SemanticEquivalence and RelationCase](docs/EVOLVE65.md) for checked two-participant statements on frozen MLX and PyTorch models. Includes four-view interaction measurements, abstention, private replay and one-step rollback.
- Adds opt-in two-value matching from input embeddings. [Experiments](docs/EVOLVE65_RESULTS.md) cover unseen expressions, changed roles, near misses, a PAWS subset and numerical batch sensitivity. Existing training and inference defaults stay unchanged.

# 6.4.0a1 · Relational Boundary Discovery

- Adds [BoundaryDiscovery](docs/EVOLVE64.md) for selective, independently checked changes to a frozen binary receiver. Active comparisons, scope diagnostics, inspectable conditions and private version replay work with MLX or PyTorch.
- Includes a [dispatch example](examples/boundary64/tickets.py) and [controlled transfer study](docs/EVOLVE64_RESULTS.md) with matched probes, a CPU-only comparator and independent recount. Existing Evolve, Compiler, Inference and Workbench defaults remain unchanged.

# 6.3.0a1 · Adaptive Relational Consolidation

- Adds [AdaptiveConsolidation](docs/EVOLVE63.md) for two-choice learning on local models. Try a memory readout, LoRA, fitted mixtures and selective preservation of older responses.
- Includes MLX prefix reuse, a PyTorch implementation, traceable decisions, private replay and rollback. Earlier APIs and Workbench defaults are unchanged.
- Includes a [ticket tutorial](examples/arc63/tickets.py) and [continual study](docs/EVOLVE63_RESULTS.md) with matched computation and independent training alternatives. Source preview.

# 6.2.0a1 · Dynamic Relational Engram

- Adds [DynamicEngram](docs/EVOLVE62.md) for shared two-label decisions on frozen local models. Combine token and character lookup with native model features, fit compact alternatives and bound a residual edit before the last decoder block.
- Checks writes, supports transfer under a changed answer rule and replays private histories with rollback. Existing job defaults stay unchanged.
- Includes a [ticket example](examples/engram62/tickets.py) and [continual study](docs/EVOLVE62_RESULTS.md) against LoRA, an Engram retrofit and simpler controls. Local source preview.

# 6.1.0a1 · Predictive Learning Inheritance

- Adds four reversible starts to adaptive Evolve jobs. Predict which parts of a recent eligible parent to keep, with a token-loss control and fixed alternatives.
- Charges trial updates to the existing budget. Reports the actual choice, paired evidence, time and abstentions in Python, the CLI and Workbench. Existing job manifests keep their previous behavior.
- Includes a two-skill [walkthrough](docs/EVOLVE61.md) and [matched local-model comparison](docs/EVOLVE61_RESULTS.md). This is a source preview.

# 6.0.0a1 · Evolve continual learning preview

- Adds `EvolveJob.continual`, `from_feedback` and `origami job init --continual` with preflight, review budgets and named scenario groups.
- Compares native paired directions for inheritance, builds removable adapters and checks locked choices against regression, side-effect and optional incumbent limits.
- Adds a private cross-job training archive, guarded serving, Workbench review details and a nine-skill evaluation with frozen comparators. See [the walkthrough](docs/EVOLVE60.md).
- Existing schema 1 jobs keep their earlier protocol. This preview makes no promise of compounding gains.

# 5.1.0a8 · NEXUS 1.7

- Added [adaptive relational verification](docs/ADAPTIVE17.md) for frozen, local MLX receivers. Separate fit and guard data control a bounded, optional hidden-state intervention.
- Added a [runnable audit](examples/adaptive17/README.md), an independent replay checker and grouped tests of transfer. Keep automatic correction off until your own held-out cases support it.

# 5.1.0a7 · NEXUS 1.6

- Added `RelationalVerifier` for a local frozen model, with inspection by default, explicit activation changes and a separate format-repair option.
- Added a model-specific threshold workflow, code-free likelihood checks, layer contrasts and a short-clause reread. See the [guide](docs/VERIFICATION16.md) for tradeoffs.
- Included a reproducible original-answer audit with independent recovery and damage counts, a transfer stress test, feature comparisons and an offline response inspector.

# 5.1.0a6 · NEXUS 1.5

- Added an experimental MLX `ReceiverCorrector` for two labeled records. A single-continuation policy and an optional second continuation share one input. The default keeps any valid answer. The conventional `invalid_forced` baseline can run without calibration.
- Added local calibration, receiver checks, bounded activation edits, counterfactual controls and paired reanalysis. See [the guide](docs/CORRECTION.md) for scope and limitations.

# 5.1.0a5 · NEXUS 1.4

- Added paired role and ordinal learning, matched controls and an offline order audit. Each evidence-order change must exchange two adjacent lines verbatim.
- Added position, role and ordinal activation contrasts, downstream replay controls and a live preservation screen. Candidates remain research-only and the original model is restored.
- Added a local developer example and a reproducible comparison with a standalone event viewer.

# 5.1.0a4 · NEXUS 1.3

- Added an experimental binding learner, a controlled comparison with ordinary supervised training, and checks for exact answers under role exchange and rewording.
- Added prompt-only causal replay with erasure, reversal, equal-length rotation, cross-layout transfer and restoration. The unedited path checks the full vocabulary against the model.
- Added an offline record check and a live preservation screen. Both training and the screen return to the base model. Saved candidates require explicit opt-in.

# 5.1.0a3 · NEXUS 1.2

Local alpha. [Relational invariant consolidation](docs/CONSOLIDATION.md) adds aligned relationship families, weakest-view practice, a shared MLX adapter, separate live confirmation, protected examples and a replayable decision log. Includes a CPU scorer, counterfactual controls and a [reproducible study](examples/consolidation/README.md). Research checkpoints require separate evaluation.

# 5.1.0a2 · Relational Homeostasis

Local alpha for SmolLM3 and Qwen3 on Apple MLX. Adds a shared multi-layer Evolve learner, counterfactual layer checks, staged recovery, live regression audit and CPU-only decision verification. All trajectories remain experimental. See [NEXUS 1.1](docs/HOMEOSTASIS.md).

# 5.1.0a1 · NEXUS research preview

Local alpha. Adds sequential native-projection training, resumable histories, live retention audits and standalone SmolLM3 export on MLX. The original shared model failed retention. See [evidence](docs/NEXUS_RESULTS.md). Existing EvolveJob behavior remains unchanged.

# 5.0.0 · Unified recursive learning engine

This release brings the 3.x and 4.x research milestones below into the public package alongside a unified job API. Upgrading from 2.6.0 keeps the existing RSI and Evolve interfaces. Start a fresh run directory for `origami job`.

- `EvolveJob`, `origami job` and a local Workbench share one lesson, budget, checkpoint and decision format. Resume at skill boundaries. Replay decisions offline and export only enabled skills.
- Compare prompting, a receiver fitted to frozen representations, supervised LoRA, verified practice and transfer. Run controlled comparisons explicitly. Prior strategy estimates remain experimental.
- [Walkthrough](docs/UNIFIED50.md) · [Example](examples/operations50/README.md) · [Measured limitations](docs/UNIFIED50_RESULTS.md). Older Evolve and RSI APIs remain available. A successful audit covers explicitly selected routes only.

# 4.1.0 · Autonomous Observation Discovery

- Add `origami.evolve.discover_observations`. Find reproducible combinations of simultaneous binary readings, learn an executable finite model and optionally attach a task using trusted answers.
- `ObservationModel.diagnose` plans paid experiments from the same unknown starting condition. `audit` tests alternate paths and returns a counterexample or a refusal when appropriate.
- Include a [buffer demo](examples/observation41/README.md), [guide](docs/OBSERVATION41.md) and [controlled results](docs/OBSERVATION41_RESULTS.md). Experimental NumPy API. No change to LLM training or inference defaults.

# 4.0.0 · Experimental system identification

- Add `origami.evolve.identify_system` to learn an executable predictor from resettable, scalar observations. Track cost, test longer sequences, inspect operations and decline predictions outside the checked horizon.
- Support finite transitions that merge or reset states, continuous coordinates, noisy measurements and optional scalar response curves. Extend accepted finite and polynomial models with externally grounded commands.
- Include a [no-model demo](examples/identification40/README.md), [API](docs/IDENTIFICATION40.md) and [study with controls](docs/IDENTIFICATION40_RESULTS.md). Existing training and inference defaults stay unchanged.

# 3.9.0 · Compositional Relational Dynamics

- Learn a small interpreter from terminal answers with `discover_dynamics`. Choose short diagnostic sequences, inspect the recovered matrices and abstain when the evidence is ambiguous or inconsistent.
- Resolve new command descriptions with an optional frozen `Evolve.bind_dynamics` reader or pay for explicit external checks with `resolve_commands`. Unknown commands fail closed.
- Add a [local demo](examples/dynamics39/README.md), [API and equivalence argument](docs/DYNAMICS39.md) and [controlled results](docs/DYNAMICS39_RESULTS.md). Experimental, limited to a reversible two-coordinate grammar. No changes to training defaults or model weights.

# 3.8.0 · Contextual Relational Synthesis

- Test whether reordering exactly the same tokens changes a frozen model's answer. Fit `Evolve.contextual_receiver` for individual questions or `Evolve.crossed_receiver` for a known exclusive assignment.
- Check decisions on independent groups, preserve a fallback and count regressions. Both receivers are experimental, session-only and opt-in.
- Add a [local example](examples/context38/README.md), [API guide](docs/CONTEXT38.md) and [controlled study](docs/CONTEXT38_RESULTS.md) including simple text baselines and failures.

# 3.7.0 · Receiver Synthesis

- Fit a task-specific readout to paired frozen activations with `Evolve.synthesize_receiver` on PyTorch and MLX.
- Diagnose answer collisions, test format changes and optionally keep the previous decision on uncertain examples. Reject candidates that fail independent verification or lose protected answers.
- Add a [local support exercise](examples/synthesis37/local.py), [guide](docs/SYNTHESIS37.md) and [two studies](docs/SYNTHESIS37_RESULTS.md). Opt-in and session-only. No changes to existing training or export defaults.

# 3.6.0 · Adaptive Receiver Engineering

- Compare unchanged responses, calibrated first-token decisions and temporary paired adapter training in a single session on PyTorch or MLX. Existing training defaults stay unchanged.
- Use `ReceiverFrame` and `ReceiverPolicy` with your own logits. Keep trial costs and action costs separate, check previous successes and replay a decision.
- Add [a queue routing example](examples/receiver36/local.py), [API guide](docs/RECEIVER36.md) and [paired controls](docs/RECEIVER36_RESULTS.md). No automatic shipping of experimental weights.

# 3.5.0 · Adaptive Learning Strategy Discovery

- Compare paired training strategies with a single budget through `Evolve.discover` on PyTorch or MLX. Resume the selected optimizer, measure optional untouched pairs and restore the original model.
- Add `DiscoveryFrame` and `StrategyDiscovery` for custom streams, protection checks, explicit work accounting and decision replay.
- Include a [local example](examples/discovery/local.py), [reproduction guide](examples/discovery/README.md) and [paired evidence](docs/DISCOVERY_RESULTS.md). Existing Evolve training and promotion defaults remain unchanged.

# 3.4.0 · Receiver-Guided Relational Mastery

- Add opt-in `RSI.mastery` training on PyTorch and MLX with reciprocal competition across declared labels. Keep the ordinary generation and preservation checks.
- Expose `MasterySchedule` for bounded weak-pair review and `MasteryGate` for acquisition and transfer checkpoints. Add `RelationSpace` with ambiguity witnesses, budgeted verification and compiled path execution.
- Include an [offline example](examples/mastery/demo.py), [finite verification](examples/mastery/certificate.py) and [language and composition comparisons](docs/MASTERY_RESULTS.md). No new default optimizer or automatic deployment.

# 3.3.0 · Intrinsic Relational Curriculum

- Teach relations inside a frozen backbone using `RSI.curriculum` on PyTorch or MLX. Supervise endpoints or additive paths with bounded adapter training. These objectives are opt-in.
- Inspect representations with `Evolve.relation_states` and decode them with `predict_coordinates`. Recount curriculum coverage, review loss consistency and retain the usual promotion gates.
- Add a [StepGame workflow](docs/CURRICULUM.md) and [matched comparisons](docs/CURRICULUM_RESULTS.md) with new combinations, longer paths and separate noisy questions.

# 3.2.0 · Adaptive Relational Learning

- Add [bounded strategy selection](docs/ADAPTIVE32.md) for supervised invariant tasks on PyTorch and MLX. Compare up to 16 configurations on development only and check the winning refit before the final audit.
- Preserve valid response formats and protected development hits. Recount choices, work and the final decision with `origami rsi verify-adaptation`.
- Add [measurements on three new public tasks](docs/ADAPTIVE32_RESULTS.md), including activation probes, frozen-layer controls and comparisons at matched training budgets. The selector remains experimental.

# 3.1.0 · Relational Invariant Learning

- Train on linked question layouts and reversed answer orders through `RSI.invariant`, the CLI, PyTorch and MLX. Ordinary Evolve defaults stay unchanged.
- Recount cases that pass every layout and block regressions on the same cases. Inspect order effects with `order_readout` and `format_diagnostics`.
- Include a [gated sentiment lesson](examples/invariant/lesson.py) and [controlled augmentation comparison](docs/INVARIANT_RESULTS.md) on four public validation sets. The relational penalty is opt-in.

# 3.0.0 · Recursive Learning Architecture

- Fit and replay a bounded cross-skill recipe with `RecursiveLearner`. Use source validation only and seal each new skill with the existing export gates.
- Add finite decision-value inquiry, live model review, a frozen reviewer control and Git-generated separating paths.
- Add `origami rsi learn`, `transfer`, `verify-sources` and `run --mode inquiry --probes`. Existing single-task workflow defaults remain unchanged.
- Include the [three-loop walkthrough](docs/RECURSIVE.md), a reproducible SmolLM2 study and a model-free recount. Strategy learning is experimental.

# 2.6.0 · Auditable recursive learning

- Add frozen validation preflight, opt-in private misses and structured failure records.
- Bind decisions, identities, training reports, predictions and exported adapters in local receipts. Label historical unbound recounts.
- Separate scored and emitted first tokens, trace batch shapes and precision, preserve emitted hits and expose alternate prompts.
- Report actual rehearsal use, planning cost and validation changes. Warn about constant semantic answers and near ties.
- Add [GitVerifier and a complete .gitignore lesson](examples/git_rules/README.md) with two curricula and three training controls.

# 2.5.0 · Unified local RSI

- [RSI and origami rsi](docs/RSI.md) run existing Evolve lessons and domain-defined binary tasks with bounded training, paired splits and write-once outcomes.
- Protect alternate validation layouts before promotion. Keep the conditional veto and optionally guard first tokens and complete answers in the sealed transfer audit.
- Add output-aware review, reference sensitivity, group and action scores, and optional private per-layout evidence.
- Recount completed private traces locally with `origami rsi verify`. Inspect group and action coverage before loading a model. Report complete responses by action and layout, including reversals.
- Reject contradictory conditional and readout changes and impossible zero-offset summaries. Existing v2.4 reports remain readable if internally consistent.

# 2.4.0 · Relational Signal Preservation

- Add [optional offset control](docs/SIGNAL_PRESERVATION.md) to supervised Evolve training and predictive correction planning in PyTorch and MLX. Keep the previous loss and settings by default.
- Inspect the mean signal, absolute offset, weaker margin and penalty in each trained round. Reject invalid token pairs and inconsistent diagnostics. The existing transfer and retention gates still decide whether to export.
- Compare full-vocabulary first tokens with head-to-head margins in transfer audits without additional forward passes.
- Try both weights independently with `origami evolve run` or the local guided example.

# 2.3.0 · Predictive Relational Learning

- Add an experimental [correction planner](docs/PREDICTIVE_LEARNING.md) for PyTorch and MLX Evolve. Compare paired transfer, independent gradient alignment, student uncertainty and random selection before taking an optimizer step.
- Verify all candidate and reference answers, reserve the references, track planning time and signal likely interference. Preview a lesson with `--plan relational --preview`.
- Add optional transfer panels to preflight and audit. A lost complete pair on protected wording blocks export. Inspect additional panels on a mounted fold with `check_transfer`.
- Keep existing selection and release defaults. A predicted loss decrease does not guarantee an improvement in accuracy.

# 2.2.0 · Decision-guided recursive learning

- Add an opt-in DecisionGuide for two-choice tasks. Reassess each unreviewed pair after a round, apply a review budget and admit independently confirmed corrections to paired practice.
- Compare optional D1-Omni text scores with uncertainty, ordering consistency and random review. D1 is unnecessary at serving time.
- Check reviewer errors, deferrals, budget accounting, archive consistency and rollback. Provide a [local walkthrough](docs/DECISION_GUIDE.md) and [runnable example](examples/v22/guided.py).

# 2.1.1 · Updated project banners

- Update the desktop and mobile headlines and accessible text on GitHub and PyPI. Training, inference and APIs are unchanged.

# 2.1.0 · Native Apple training and verifier checks

- Run Evolve, Compiler fitting and verified evidence sessions with MLX. Read the LFM3-Omni text tower directly and start with its stock lesson.
- Use semantic family holdouts, private row-level token diagnostics and one-prefill scores for two to eight choices.
- Check verifier value on an independent queue before paying for it in deployment. Existing Evolve audits and export gates remain in effect.

# 2.0.1 · Visual developer guide

- Walk through paired learning, reversible model edits, review decisions and release checks with runnable examples on GitHub and PyPI.
- Show the training rounds, a decision trace and gains alongside regressions on the same requests. The GitHub guide includes phone layouts.
- Documentation and packaging only. Model behavior and public APIs are unchanged.

# 2.0.0 · Adaptive Relational Evidence Integration

- Add [EvidenceSession and EvidenceIntegrator](docs/INTEGRATION.md) for calibrated local classification, abstention and inspection of Evolve and frozen-state decisions. Opt-in. The controller requires separate labeled calibration examples.
- Choose the supervised allocation with `prepare(teaching_rows=...)` or `origami evolve prepare --teaching-rows`. Existing splits keep their eight-row default.
- Invalid safetensors data now raises `ValueError` at fold load. The verified loader still rejects corrupt, unapproved or mismatched adapters. Existing Evolve report and fold formats stay unchanged.

# 1.9.0 · Adaptive relational rehearsal

- Opt in with `--rehearsal adaptive`. Use complete verified discovery pairs, limit exposure and return practice slots to trusted lessons as support falls or protected responses drift. Compare with uniform and fixed paired sampling. Existing configurations retain their original behavior.
- Use `--project` independently to contract oversized LoRA proposals before validation. Alternatively, `--step-projection` constrains each optimizer step and records peak proposals and contractions. Use `--lr` for matched comparisons. The acceptance criteria are unchanged.
- Inspect exposure and proposed versus evaluated update sizes in CLI and Workbench. See [rehearsal](docs/REHEARSAL.md) for limits and reproducible controls.

## Documentation added after publication

- Try [Shelf Finder](examples/shelf_finder/README.md) with a lending inventory and compare frozen-model search with TF-IDF. The [batch guide](docs/DEVELOPER_GUIDE.md#read-a-batch-of-hidden-states) shows how to discover measured layers and choose pooling.

- Follow the [developer guide](docs/DEVELOPER_GUIDE.md) to build a custom Evolve workflow, inspect a frozen model or use the Compiler. The [API reference](docs/API.md) includes a generated [signature index](docs/SYMBOLS.md) and the [coding assistant guide](llms.txt) points to the same examples.

# 1.8.0 · Evolve with selective review

- [Train a review decision](docs/REVIEW.md) with nearby unsupported requests. Audit false activation, target recall and old skills separately.
- Opt into a contrast loss on pairs with the same history and different answers. Check both-pair accuracy and interference.
- Bind new exports to their report, validate score arithmetic and reject missing scope evidence. Keep legacy fold loading.
- Follow live progress and inspect private per-item predictions in Workbench. Accept numeric CSV class IDs and repeated inference inputs.

# 1.7.0 · Evolve and Relational Invariant Preservation

- Run `origami evolve demo` or install `origami-local[evolve]` for end-to-end practice and verification. Prepare a private lesson from local data or a Hugging Face split, inspect the generated Workbench and compare a passing adapter with the frozen model. [Get started](docs/LESSONS.md).
- Review the [SST-2 validation comparison](docs/LESSONS.md#check-the-official-validation-split). Search and verification cost extra.

- Try [Evolve](docs/EVOLVE.md) in Training. Replay a successful incident policy and a rejected inventory adapter. Check what changes with the same adapter forced on.
- Search for verified completions, teach pairs, rehearse old tasks and reverse a bad round. Run a separate audit before exporting a complete fold. Reload with `origami.evolve.load_verified`.
- Opt into [relational invariant protection](docs/INVARIANTS.md) during full-weight generative training. Use related examples requiring different outputs to constrain a proposed repair. Unseen losses remain possible.
- The new training paths use optional PyTorch dependencies. Existing inference and training defaults are unchanged.

# 1.6.0 · Predictive Relational Preservation

- Preview an AdamW proposal in a separate copy, forecast threatened greedy answers and test a bounded correction before the live model changes. Enable with `Preservation()` and a separate `protect` set.
- Inspect forecasts, alternative updates and independent losses in **Training → Before an update**. The existing unguarded workflow remains the default.
- Reproduce [the paired study](docs/PRESERVATION.md). Watched responses survived while some unseen arithmetic answers still changed.

# 1.5.0 · Generative fine-tuning

- Train all weights on complete responses in a separate PyTorch decoder. Score greedy continuations and compare decisions across counterfactual prompts.
- Select by held-out monitors, rehearse earlier skills and check previously correct answers individually. Inspect a sealed audit before allowing an export.
- Explore generated answers in the Training tab and reproduce the [local two-model study](docs/GENERATION.md). Existing frozen inference and two-choice training remain available.

# 1.4.0 · Adaptive Relational Training

- Train a bounded sequence of two-choice tasks on a local Hugging Face decoder. Keep the base checkpoint intact. Export a small update or an independent safetensors model.
- Inspect answer-order sensitivity, candidate updates, replay, preservation and an independent final audit in the Training tab.
- Compare matched interventions on two SmolLM2 checkpoints. Guarded distillation is the conservative starting point. Stronger relational weighting remains experimental. See [the results](docs/LEARNING.md).

# 1.3.0 · Test the receiver first

- Probe real donor states, unchanged writes and clean replay at individual blocks on HF and MLX decoders. Test a learned direction against its reverse, a verification input and protected examples.
- Open supported local single-label HF sequence classifiers with from_classifier and the optional classifier extra.
- Inspect failed inverse paths by layer and reject incompatible transforms in the low-level solver.
- Explore Receiver lab with two recorded models, editable live tasks, generated Python and private JSON export. No existing inference defaults change.

# 1.2.1 · Check the answers you actually deliver

- Apply review limits during selection, confirmation and prediction. Distinguish tie resolutions, corrections, lost answers and new errors.
- Compare up to 64 fresh cases in Python and Workbench against the unchanged model and a frozen practice cutoff with shared reads.
- Preserve multiline protected text. Show backend availability, prefer an installed compatible backend for SmolLM2 and reproduce discovered checkpoints locally in generated Python.
- The guide also rejects a change from review to a wrong answer, including a raw tie. Saved tasks can produce a more conservative decision on rerun.

# 1.2.0 · Guided intervention calibration

- Find cached checkpoints offline with `origami model discover` and inspect two candidate scores with `model.score_choices()`.
- Compare reversible interventions, protect existing answers and confirm one setting on fresh cases in [Python or the Workbench](docs/CALIBRATION.md). Existing inference defaults stay unchanged.
- Inspect per-class accuracy, constant answers, score thresholds and the difference between a protected token flip and a distribution shift. Reuse a task by pasting a Workbench export. Only the inputs carry over.
- Fixed Workbench model initialization and bounded the size of the bulk text area for large reports.

# 1.1.1 · Check the change

- Reject incomplete HF checkpoints, including incomplete shards, before issuing a portable profile. Model info includes runtime versions. The CLI reports loading on stderr.
- Check a proposed answer against a task validator with `.checked(...)`. Try the [shipment example](examples/field/shipments.py) with and without a valid answer. Count distinct training pairs and reconstruction paths. The Workbench requires a separate probe.
- [Verify the bundled results](docs/PANEL.md) offline or recalculate local scores and intervals from pinned inputs, frozen receivers and saved decisions. Detect conflicting partial runs, stale dashboards and inconsistent export metadata. No published scores changed.
- **Migration.** Local `benchmark.summary` now requires `inputs=`. Research exports of cross-model maps require `experimental=True` in addition to `transfer=True`. A successful score fit alone cannot approve a transfer. Existing T1 transforms still load. Older files report unknown distinct pair counts. Relearn any transform created from a checkpoint that warned about missing weights.

# 1.1.0 · Relational intelligence

- Added a [seven-task SmolLM2-360M trial](docs/PANEL.md), training to a development plateau, reusable local task receivers and an offline dashboard for model comparisons, geometry, cross-model transfer and steering.
- Added [roleplay, coding and cross-model transfer](docs/USE_CASES.md) on PyTorch and MLX. The Workbench opens in Direction lab. Custom model sessions accept an explicit backend.
- Added dense SmolLM2-135M and 360M on MLX and a [public validation notebook](docs/BENCHMARKS.md) with full-parameter training, compiled receivers, inference controls and paired comparisons.
- Meet Ori in the README, Workbench and offline reports. The new [refund test](docs/USE_CASES.md) replays option swaps and individual decision stages from two local models. Added runnable support, dependency and monitoring examples.
- Added opt-in dense training plans, anchored updates, selective contrast loss, cache checks and a packed key codec.
- Added two-direction activation trials, grouped transfer checks and additive versus interaction diagnostics. See the [geometry guide](docs/GEOMETRY.md) and [measured limitations](docs/GEOMETRY_RESULTS.md).
- Existing frozen inference and training defaults are unchanged.

# 1.0.1 · Relational Acceptance Testing

- Freeze task contracts and run every cyclic start. Re-score complete reports offline and inspect corrections, harms, abstentions and protected answers. CLI failures distinguish unmet requirements from incomplete checks.
- Compare the draft, first read, order winners, averaging, calibration, edited native read, controller and returned answer. Keep the original native field.
- Check reverse logits through direct replay, transplantation and cancellation. Check the audit work ledger. Full captures cost three additional prefills. Older evidence remains readable with explicit coverage limits.
- No change to model decision policy or weights.

# 1.0.0 · First public release candidate

- Added first-class reflection reports, private offline evidence, independent SVD reconstruction, next-block transplant and cancellation, and interactive activation views.
- Added a receiver margin, symmetric strength sweep, protected prompts and held-out transfer checks. No automatic model edits outside explicit requests.
- Added a clean GitHub source snapshot and a guarded PyPI release workflow. The distribution name is origami-local. The import is origami.
- Earlier 2.x numbers below refer to internal experiments. Install v1 in a new environment to avoid version ordering conflicts with those private builds.

# 2.9.0.dev1 · Frozen self-audit agent

- Added Runtime.reflect, Session.reflect and the [origami-agent runner](docs/SELF_AUDIT.md). Includes local draft generation, order controls, a temporary edit, replay checks and optional model review. Existing defaults outside this experiment are unchanged.

# 2.9.0.dev0 · Local development

- Added an opt-in [subject binding policy](docs/READOUT.md#right-quote-wrong-subject) with explicit field checks, abstention on conflicts and evidence diagnostics for free text. Existing defaults are unchanged.

# 2.8.0a2 · First developer preview

- Report final token IDs and the decoding stop reason in Runtime.reply control. No change to token selection.
- Label edited inputs, wrap longer questions and explain how four readers can preserve one mistaken draft.
- Added a [plain batch example](docs/PREVIEW.md#independent-requests) and surfaced the 256-token generation limit.
- The release ZIP filename follows the Python distribution name for direct installation.

# 2.8.0a1 · Preview candidate

- Added a [local checkpoint walkthrough](docs/START.md) and runnable [first run](examples/portable/first_run.py) with layer discovery, restoration and a prompt-order control.
- Linked the two workbench views through one boat example. Custom folders open in Live, with runtime details after a run. No automatic model downloads.
- Added Runtime.compare_readers for four source-selection policies sharing a single unedited generation. Ordinary generation is unchanged. [Scope and feedback](docs/PREVIEW.md)

# 2.7.0a1

- Added **origami ui** for recorded and live runs, with a standalone offline export. The base install replays 25 examples across five models.
- Added **Session.sweep** for next-token probabilities, layer comparisons, work counts and a clean read after intervention. No change to ordinary generation.
- Added a [quick tour](docs/WORKBENCH.md), [evidence summary](docs/EVIDENCE.md) and [installation guide](docs/START.md).

# 2.6.0a1

- Added Runtime.read for cited source spans, refusal, draft preservation and matched controls across PyTorch and MLX.
- Added a small shared ranking profile, local SQuAD calibration and evaluation scripts, and multiword counterfactual probes. No change to ordinary chat.

# 2.5.0a1

- Added experimental Runtime.predict with binary receiver control, an early exit, role-specific measurements and bounded final-state reconstruction.
- Added three-depth token access for supported PyTorch and MLX models, paired transfer checks, control replay and cost accounting. Ordinary chat remains unchanged.

# 2.4.0a1

- Added opt-in Runtime.answer with matched factual and hypothetical views, order-protected output control and a separate single-word extraction option.
- Included matched controls, cost and intervention traces, paired examples and a local scorer. Ordinary chat behavior is unchanged.

# 2.3.0a1

- Local Autonomous Runtime with a portable chat interface, existing PyTorch model attachment, correction history, inferred relationship links, online ranking and observation during decoding.
- Exact-prefix reuse with bounded snapshots, invalidation, drift measurements and a close-decision replay heuristic.
- Native query reranking and guarded activation writes are opt-in. The earlier portable API is still the default for ordinary calls to from_pretrained.
- Read [the guide](docs/AUTONOMOUS.md) for constraints and reproducible examples.

# 2.2.0rc2

- One local entry point for Transformers and MLX, with model inspection, measurement, directional ranking, inverse reconstruction and greedy decoding.
- Reusable checkpoint-specific directions, reversible changes during prefill, measured calibration, protected prompts and rollback checks.
- Command line, first-session notebook, executable examples, installed-package tests and archive verification.
- Distribution change from RC1. The default compiler is newly fitted on synthetic data. Re-evaluate saved workflows against their own bundles. The old calibrated comparison endpoints now require the original files via ORIGAMI_PROFILE_DIR. The portable API requires no calibration pack.
