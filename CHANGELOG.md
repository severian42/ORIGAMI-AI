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
