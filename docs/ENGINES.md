# Release status by engine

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
