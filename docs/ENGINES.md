# Release status by engine

[Conditional transformation policy](RELATIONAL_POLICY.md) · Experimental in 11.6. The held-out inversion after remapping worked on 27 of 32 pages for each tested model. Both models lost earlier correct answers on active tasks. [Tests](../tests/test_relational_policy.py) include counterexamples to factorization, ambiguous evidence and native MLX agreement.

[Relational transformation](RELATIONAL_TRANSFORM.md) · Opt-in NumPy fit and MLX forward for two outcomes with ordered fields. [Tests](../tests/test_relational_transform.py) check activation bounds, counterfactual changes and rollback. Model-specific calibration and independent preservation tests remain necessary.

[Autonomous lesson discovery](LESSON_DISCOVERY.md) · Experimental in 11.6. Bounded queries, independent confirmation and receiver-specific selection. [Checks](../tests/test_lesson_discovery.py) include conflicting evidence, failed reads and exhausted budgets.

[Verified consequences](VERIFIED_OUTCOMES.md) · Experimental. [Tests](../tests/test_verified_outcomes.py) cover collisions, abstention, disagreement, transfers, regressions and both differentiation backends. Neither tested model passed the [acquisition and retention check](VERIFIED_OUTCOMES.md#evidence-from-two-local-models). Existing Evolve training defaults stay unchanged.

[Distinguishing a strategy from a shared answer bias](CONTRAST.md) · Experimental. [Numerical checks](../tests/test_contrast.py) cover offsets, reversals, ties and gradients. The auxiliary objective is opt-in. Keep the original receiver available.

[Evolve strategy discovery](HARNESS.md) · Experimental. [Tests](../tests/test_harness.py) cover fresh confirmation, capped edits, protected losses and held-out audits. The host owns model isolation. Transfer remains task-dependent.

**[TaskSession in 11.5](TASKS.md#blind-predictions-and-candidate-coverage)** · The [regression tests](../tests/test_task_proposals.py) check reusable output buffers, sealed predictions, delayed grading, audit isolation, ranked generation, declared host costs and coverage before and after expanding a shortlist. The [parcel example](../examples/blind_tasks.py) uses a supplied catalog and deterministic measurements. A larger catalog can increase work and change previously correct answers. Inspect coverage and selection errors separately.

[Verified tasks](TASKS.md) · Available in 11.4. The [11.4.1 checks](../tests/test_task_session.py) exercise nested in-place edits, competing interpretations, reused iterator buffers and rejected lesson export. Evolve shares one decision journal across Coding Engineer, local MLX and Transformers decoders, deterministic checks and cached drafts. The [offline walkthrough](../examples/verified_tasks.py) exercises opposite date conventions, replay and audit isolation. Model compatibility depends on the local decoder and chat template. Cross-domain accuracy and automatic weight improvement remain separate tests.

[Coding Engineer](CODING_ENGINEER.md) · Use `Evolve.engineer` to reuse verified programs and distinguishing tests, check new combinations, replay earlier skills and evaluate whether consolidation pays.

[Investigator](INVESTIGATOR.md) · Exact finite rules, bounded observations, explicit ambiguity, candidate list programs and Evolve teaching pairs. [Regression tests](../tests/test_investigator.py) cover all 130 emitters. Independent validation remains required.

**[11.3 · Transformation-Invariant Active Learning](INVARIANT113.md)** · Experimental grouped review, constrained decision fit and verification across different wordings. [Two-model evidence](INVARIANT113_RESULTS.md). The base checkpoint remains frozen.

**[11.2 · Active Interference Discovery](ACTIVE112.md)** · Experimental review selection and protected binary correction. [The independent gate blocked both models](ACTIVE112_RESULTS.md). Old switch protection was effective on recorded cases only.

**[11.1 · Predictive Interference Isolation](ISOLATION111.md)** · Experimental control over the strength of the learned NEXUS decision. [Both application exports were refused](ISOLATION111_RESULTS.md).

**[11.0 · Generalized Bounded RSI](NEXUS11.md)** · Experimental shared decision receiver, verified experience, adaptive rehearsal, fresh qualification and artifact replay. [Evidence](NEXUS11_RESULTS.md) covers two frozen local MLX decoders. General compounding remains unverified.

**[10.5 · Receiver-Verified Relational Equivalence](EQUIVALENCE105.md)** · Opt-in, bounded extra generations on the inherited shared path. Distinguishes receiver-approved alternatives from actual lost responses on checked cases. Qwen3-4B cleared 48 false alarms on development, but independent transfer vetoed all three receiver-selected revisions. Use the diagnostic and keep the selector experimental. [Matched study and limits](EQUIVALENCE105_RESULTS.md).

**[10.4 · Relational Capability Tracking](TRACKING104.md)** · Opt-in development selector for inherited relational adapters. MLX and PyTorch support, one development nomination per epoch, private offline report and separately counted probe work. [Validation against lowest loss](TRACKING104_RESULTS.md). Three internal passes, zero outside captures with full retention. The strict margin probe missed all nine observed old regressions on one repeated development example.

[10.3 Adaptive Consolidation Windows](WINDOWS103.md) · Optional checkpoint selection on the inherited shared-adapter path. Reads existing training evidence and can reuse Homeostasis probes. [Study outcomes](WINDOWS103_RESULTS.md) · [Comparison scripts](../examples/windows103/README.md). No guarantee of generalization or immunity to forgetting. In three Qwen3-4B shuffles, adaptive and loss selection both approved step 19 once. That adapter improved reminders but lost one previous calendar answer on the outside test.

[10.2 Relational Homeostasis](HOMEOSTASIS102.md) · Available in 10.3, experimental on supported MLX and HF decoder backends. Bounded private rehearsal, effective-update anchoring, forecast probes, single-block rollback trials and separate memory and adapter gates. [Measured gains and limits](HOMEOSTASIS102_RESULTS.md).

[Adaptive consolidation](ADAPTIVE_CONSOLIDATION.md) · Shared adapter training, checked replay, development selection and un-routed serving. The original course remains independently usable.

**ORIGAMI 10** · [One local workflow](UNIFIED.md) · [Qwen3-4B results](PROGRESSIVE.md) · [Reproduce the course](../examples/progressive/README.md)

[**10.0.0 application walkthrough**](READINESS.md) · Installed workshop, all runtime settings, gate counts, required skills, external scoring, transfer and single-request replay. Existing 9.1.0 records can be verified and served. Start new training in a fresh directory.

[**Evolve 9.1 · Relational Mastery Verification**](MASTERY91.md) · 9.1.1 · Opt-in checks for exact two-way decisions. Paired transformations, prior-route replay and a cross-course comparison. The task owner supplies semantics and truth. [Two-model study and limits](MASTERY91_RESULTS.md).

[**Evolve 9 · Unified runtime**](RUNTIME.md) · 9.0.0 · Learn LoRA or a frozen reader per skill, verify a course offline and mount approved branches. Explicit routing and application-owned checks. [What transferred](RUNTIME_RESULTS.md).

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

**[NEXUS 1.6 · Check a valid answer](VERIFICATION16.md)** · A model returned one of the allowed letters. Did it pick the right person? Inspect the evidence under relabeling, reordering and question removal. Optionally try a bounded internal correction. Experimental MLX verifier for two records. On the scoped role panel the intrinsic rule corrected 92 valid errors and lost zero correct answers across two checkpoints. Forced transfer fixed seven and lost seven. Inspection is the default.

**[NEXUS 1.5 · One-prompt correction](CORRECTION.md)** · Can a model identify the writer regardless of line order and still tell you who is listed first? Calibrate a small controller on labeled cases, then measure which answers an internal edit fixes or breaks. Experimental MLX alpha. The bounded intervention steered the requested score on 297/297 active primary role edits on adapted checkpoints. Neither model passed the joint preservation and shortcut test.

**[NEXUS 1.4 · Relational disentanglement](DISENTANGLEMENT.md)** · If you reverse two lines, who wrote the draft should stay the same. Who appears first should change. Teach both behaviors and measure when a local model confuses them. Experimental Apple MLX workflow.

**[NEXUS 1.3 · Intrinsic relational binding](BINDING.md)** · When two people trade roles, does the answer follow? Train a reversible adapter, inspect the interaction inside the model and check what happens when you reverse it. Local MLX research preview.

**[NEXUS 1.2 · Relational invariant consolidation](CONSOLIDATION.md)** · Can a model keep the right answer when the wording changes and reverse it when the roles change? Use `InvariantLearner` to practice weak transformations and reject damaging updates. Score your own responses with `score_families` on CPU. Local research alpha.

**[NEXUS 1.1 · Relational Homeostasis](HOMEOSTASIS.md)** · Use `HomeostaticLearner` to try shared multi-layer updates on SmolLM3 and Qwen3. Reopen previous visits, verify the decision ledger and test for lost answers before considering deployment. Research only.

**[NEXUS · local alpha](NEXUS.md)** · Use `origami.ContinualLearner` with dense BF16 SmolLM3-3B and MLX for experiments on one shared native matrix. A verified export requires retention on fresh live completions. [Results and limitations](NEXUS_RESULTS.md).

**[Unified Evolve jobs · 5.0](UNIFIED50.md)** · Start with `origami.EvolveJob` or `origami job init lesson.json`. Import paired records, try frozen fixes and verified practice, resume skills and audit once. Use `job.export` and `EvolveJob.open_bundle` for explicit serving. [Transfer and interference](UNIFIED50_RESULTS.md).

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

**[Unified RSI · 2.5](RSI.md)** — `RSI.binary(records, instruction=..., labels=...)`, `RSI(lesson)` or `RSI.from_json(path)`. Start with `origami rsi --help`. After a blocked audit use `generate(prompts, original=True)` or close the session. A rejected branch cannot serve or export.

[Developer guide](DEVELOPER_GUIDE.md) · [API reference](API.md) · [Python signatures](SYMBOLS.md)

The [offline regression tests](../tests/test_rsi.py) exercise group isolation, decision integrity, layout vetoes, model rollback and private evidence. Binary review requires two single-token choices. Short-answer lessons support supervised training and verified retries. Preservation applies to the supplied panels. A favorable forecast may still lead to rejection.

**Relational Signal Preservation · 2.4** — [Control swapped-choice margins](SIGNAL_PRESERVATION.md) on PyTorch and MLX. Training and readout diagnostics are tested. In a local test on sentiment and cause-and-effect questions, we swapped the choices in three unseen layouts. At a common learning rate, the combined objective tied ordinary paired training on LFM3-Omni and fell behind it on SmolLM3. Both proposed adapters failed the deployment checks. The penalty is experimental and off by default.

**Predictive learning · 2.3** — [Plan before training](PREDICTIVE_LEARNING.md). Experimental paired gradient scoring and cross-format audit for PyTorch and MLX Evolve. An offline pilot found that improvements on a familiar request can coincide with losses on changed wording. Start with uncertainty as the cheap comparator. Forecasts do not authorize export.

**Decision-guided training · 2.2** — [Experimental correction path](DECISION_GUIDE.md). Optional MLX D1 text scoring, shared MLX and PyTorch paired training, trusted verification and independent audit. It requires explicit binary complements. A deployment can pass with some changed target answers. Check losses and forced-on behavior separately. No universal retention or D1 advantage is established.

**Native Apple training · 2.1** — [Training, compatible layouts and parity checks](APPLE.md). [Verifier confirmation](INTEGRATION.md#does-a-verifier-help) measures incremental decision value on held-out groups.

**Evidence integration · 2.0** — [Calibration, evaluation and review](INTEGRATION.md) for discrete labels on a local checkpoint. The fitted controller is separate from the Evolve audit. It has no open-ended generation or general preservation guarantee.

**Evolve · 1.9** — [Adaptive rehearsal](REHEARSAL.md) supports complete verified contrasts, round-local feedback from answer margins and anchors, and an independent LoRA size constraint. Inspect training exposure in Workbench. These experimental controls do not guarantee retention outside the audit.

All portable operations work without the original calibration files. The table separates callable behavior from evidence of utility.

| Engine | Public operation | Boundary |
|---|---|---|
| Selective review | [decide, paired contrast, prediction replay](REVIEW.md) | Opt-in for Evolve. Needs separate unsupported panels. Novel topics can still activate the adapter. |
| Evolve | [fit, audit, export, load_verified](EVOLVE.md) | Local PyTorch and MLX decoders. Verifier, task examples and protected prompts required. External switch can account for preservation. |
| Invariant preservation | [Preservation("invariant")](INVARIANTS.md) | Experimental. Protected watched paths in four runs. Lost other answers in all four. |
| Predictive preservation | [Preservation, protect and the pre-update replay](PRESERVATION.md) | Experimental PyTorch option. Verified watched greedy paths on two SmolLM2 sizes. Extra memory and forward passes. Still lost some unseen answers. |
| Generative training | [GenerativeTrainer.fit, audit, acceptance, save_verified](GENERATION.md) | All-parameter PyTorch updates. Tested on short synthetic commands and bounded completions. A finite set of probes cannot certify general retention. |
| Adaptive Relational Training | [AdaptiveTrainer.fit_task, protect, audit, save_pretrained](LEARNING.md) | Dense PyTorch decoders, binary decisions, final MLP. Protected examples are finite. Existing inference and MLX training paths are unchanged. |
| Multitask training | benchmark.train_panel, compile_panel, score_panel | [Fine-tune separate 360M copies and freeze each receiver](PANEL.md). All layers update. |
| Local task deployment | benchmark.export_receiver, PanelSession.predict | Serve a trained receiver or confirmed transfer with its exact checkpoint. Inspect choice order and answer projection without additional training. |
| Relational acceptance | AcceptanceSuite.run, verify | [Score labeled task changes and protected answers](ACCEPTANCE.md) in every cyclic order. |
| Causal audit | Runtime.audit, replay_audit, load_evidence | SVD reconstruction and next-block controls on a real probe. See [the audit guide](AUDITING.md). |
| Receiver verification | Runtime.control, result.verify(receiver) | Specified label margin, signed intervention trials, held-out transfer and explicit protection checks. Experimental. |
| Geometry measurement | measure, rank | Last-token and pooled measurements at three depths. Sensitive to phrasing. |
| Receiver analysis | sweep, audit, select | Paired native logits, repeated reads and no-edit restoration. One next-token interface. |
| Inverse reconstruction | reconstruct, fit_direction | Directed unit-sphere endpoints or supervised joint recovery. Infeasible and conflicting inputs may be rejected. |
| Representation synthesis | Target.vectors, match | Three independently formed vectors in the receiver's width. 896, 960 and 2048 tested on pretrained models. |
| Causal transformation | generate with relation or target | Bounded single-site write. No persistent update. Changes can harm answers. |
| Protected memory | Transform.save and load, plan bypass | Immutable directions, checksum, runtime binding, protected token sequences. No blanket protection for related capabilities. |
| Recursive feedback | select with layer="auto" | Experimental. Re-read calibration probes after bounded trials at different layers. No open-ended self-correction. |
| Adaptive control | select, generate with plan | Experimental. Preserve or apply. Requires explicit validation examples and protected prompts. |

## Worked checks

The portable examples are engineering checks on invented prompts. On one local run all five listed checkpoints ranked the requested color change first. The endpoint solver returned the matching candidate on two and rejected three. Three models qualified under the margin-only criterion. None qualified under the default token criterion. The route example likewise selected preservation on all five. Explicitly rewording the route question produced the requested first token twice each for SmolLM2 and LFM3. Single-token scoring misses multi-token continuations. These tiny cases provide no estimate of broader performance.

The [older comparison API](RC1.md) also offers two independent slots, complementary questions and abstention with specific local calibration files. In prior controlled work a direct scalar comparison was competitive or better. A change at one slot could affect unrelated responses. Explicitly excluding unused inputs mitigates that specific path. Ordinary generation, direct text comparisons and unedited controls remain essential.

## Guided decisions in 1.2.1

[Guided calibration](CALIBRATION.md) checks the served decision alongside raw choices. An opt-in evaluation batch compares the original, the guided policy and a forced cutoff without selecting on evaluation labels. See `tests/test_calibration.py` for rejection, overlap, gate and read-count checks. This workflow covers two single-token completions only. Exact guards do not cover paraphrases or guarantee task accuracy.

## Receiver sensitivity and controllability in 1.3

[Receiver lab](SENSITIVITY.md) tests individual token substitutions before learning and can check one learned direction in both signs. On the bundled SmolLM2-360M grammar example, all donor placements changed the verb. The forward edit changed the held-out verb but exceeded the protected margin limit. In the DeBERTa-v3-base NLI example, the final donor reproduced the other prediction while earlier placements did not clear the gain threshold. Both recordings preserve the original. They demonstrate local tests and conservative refusals. The source data, measured scores, absolute layer numbers and environment metadata are included in [the two reports](../src/origami/workbench/receivers.json). These examples do not estimate an accuracy advantage.
