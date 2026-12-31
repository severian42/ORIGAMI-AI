# Python signature index

[API contracts](API.md) · [Developer guide](DEVELOPER_GUIDE.md)

Generated from the installed package with `python tools/api_index.py`. Use the same version as the checkout. Names link to their implementations. The first two sections cover both export lists. Selected session methods follow. Exports include experimental and compatibility interfaces. For new integrations start with the [API guide](API.md).

[Evolve exports](#origamievolve) · [Root exports](#origami) · [RSI](#rsi-methods) · [Evolve](#evolve-methods) · [Session](#session-methods) · [Runtime](#runtime-methods) · [Compiler](#compiler-methods) · [Transform](#transform-methods)

## origami.evolve

- [`Acquisition`](../src/origami/evolve/consequence_audit.py) `(missing: 'bool', recovered_order: 'bool', correct_actions: 'int', correct_results: 'int', lost_actions: 'int', lost_results: 'int', gained_actions: 'int', gained_results: 'int') -> None`
- [`AdaptiveConsolidation`](../src/origami/evolve/adaptive_consolidation.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', strategy='adaptive', steps=24, seed=630, max_weight_gb=4)`
- [`AdaptiveVerifier`](../src/origami/evolve/adaptive_verify.py) `(model, *, policy=None, checkpoint=None, restrict_invalid=False)`
- [`ApplicabilityRouter`](../src/origami/evolve/applicability75.py) `(skill, *, scope, terms)`
- [`binding_contrast`](../src/origami/evolve/binding.py) `(states)`
- [`binding_profile`](../src/origami/evolve/binding_profile.py) `(events, answers)`
- [`BindingConfig`](../src/origami/evolve/binding.py) `(seed: int = 73, depth: int = 6, rank: int = 8, tap: int = 3, steps: int = 128, mode: str = 'binding', lr: float = 0.00025, weight: float = 0.12) -> None`
- [`BindingLearner`](../src/origami/evolve/binding.py) `(model, *, config=None)`
- [`boundary_pair`](../src/origami/evolve/invariant_memory.py) `(snapshot, axis, render)`
- [`BoundaryDiscovery`](../src/origami/evolve/boundary_discovery.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', max_weight_gb=4, feature_order='short')`
- [`CodingEngineer`](../src/origami/evolve/coding_engineer.py) `(path, *, scope)`
- [`CommandReader`](../src/origami/evolve/dynamics_language.py) `(e, receiver, model, report)`
- [`compile_course`](../src/origami/evolve/runtime/course.py) `(records, *, kinds, settings=None, verifiers=None, verifier_versions=None)`
- [`ConceptGrounder`](../src/origami/evolve/ground72.py) `(operator)`
- [`ConceptResolver`](../src/origami/evolve/resolve73.py) `(operator, *, scope)`
- [`Consequence`](../src/origami/evolve/consequence.py) `(key: 'str', first: 'str', second: 'str', context: 'str' = '', cost: 'int' = 1) -> None`
- [`consequence_loss`](../src/origami/evolve/verified_outcomes.py) `(actions, results, outcomes, *, backend)`
- [`consequence_profile`](../src/origami/evolve/consequence_audit.py) `(*, before_actions, after_actions, before_results, after_results, answers, outcomes) -> 'tuple[Acquisition, ...]'`
- [`ConsequenceVerifier`](../src/origami/evolve/consequence.py) `(model, *, backend='auto', device='auto', max_weight_gb=4, labels=('A', 'B'))`
- [`ConsolidationConfig`](../src/origami/evolve/consolidation.py) `(seed: 'int' = 73, rank: 'int' = 16, depth: 'int' = 3, steps: 'int' = 32, rounds: 'int' = 4, lr: 'float' = 0.00024, strength: 'float' = 0.12, max_norm: 'float' = 0.16, objective: 'str' = 'family', focus: 'str' = 'weakest', gate: 'str' = 'invariant') -> None`
- [`ContextualReceiver`](../src/origami/evolve/context_session.py) `(e, reader, report, keys, seen, stop, ids, groups)`
- [`ContinualLearner`](../src/origami/evolve/nexus.py) `(model, memory, *, mode='nexus', seed=73)`
- [`Contrast`](../src/origami/evolve/contrast.py) `(margins: 'tuple[float, float]', correct: 'int', ties: 'int') -> None`
- [`contrast_anchor`](../src/origami/evolve/contrast.py) `(scores, parent, *, backend, mode='common')`
- [`contrast_loss`](../src/origami/evolve/contrast.py) `(scores, answers, *, backend)`
- [`contrast_profile`](../src/origami/evolve/contrast.py) `(scores, answers) -> 'tuple[Contrast, ...]'`
- [`CorrectionForecast`](../src/origami/evolve/predictive.py) `(pair: str, uncertainty: float, gain: float, downside: float, alignment: float, wrong: int) -> None`
- [`CreditPolicy`](../src/origami/evolve/credit79.py) `(components, *, features, receiver, costs=None)`
- [`CrossedReceiver`](../src/origami/evolve/crossed.py) `(e, reader, report, keys, seen, stop, ids, groups)`
- [`curriculum_rows`](../src/origami/evolve/curriculum.py) `(rows, coordinates)`
- [`DecisionGuide`](../src/origami/evolve/guide.py) `(review: collections.abc.Callable[[str], str | None], budget: int, scores: collections.abc.Mapping[str, float] | None = None, strategy: str = 'opposition', choices: tuple[str, str] = ('A', 'B'), inquiry: object = None) -> None`
- [`Diagnosis`](../src/origami/evolve/diagnosis80.py) `(repair: 'str | None', probes: 'tuple[str, ...]', spent: 'int', support: 'int', reason: 'str') -> None`
- [`DiagnosisPolicy`](../src/origami/evolve/diagnosis80.py) `(*, receiver, probes, repairs, budget=2)`
- [`discover_dynamics`](../src/origami/evolve/dynamics.py) `(symbols, *, verification, protected, observations=None, query=None, budget=32, seed=39)`
- [`discover_lesson`](../src/origami/evolve/lesson_discovery.py) `(probes: 'dict', checks: 'dict', *, observe: 'Callable', confirm: 'Callable', budget: 'int', costs: 'dict | None' = None, max_probes: 'int' = 4) -> 'LessonDecision'`
- [`discover_observations`](../src/origami/evolve/observations.py) `(symbols, sensors, observe, *, target=None, budget=7200, target_cost=64, cost=None, max_order=3, max_states=20, horizon=64, seed=41)`
- [`discover_scope`](../src/origami/evolve/scope78.py) `(relations, outcomes)`
- [`Discovery`](../src/origami/evolve/internalize74.py) `(scope: 'str', subject: 'str', answer: 'str | None', reason: 'str', spent: 'int', margin: 'float', trace: 'tuple', snapshot: 'str') -> None`
- [`DiscoveryFrame`](../src/origami/evolve/discovery.py) `(checkpoint: 'str', keys: 'tuple', targets: 'np.ndarray', scores: 'np.ndarray', protected: 'dict' = <factory>, parent: 'str | None' = None, block: 'int' = 0, work: 'int' = 0) -> None`
- [`Draft`](../src/origami/evolve/task_session.py) `(source: 'str', tokens: 'int', seconds: 'float' = 0.0, prompt_tokens: 'int' = 0, cached: 'bool' = False, truncated: 'bool' = False, model_calls: 'int | None' = None, host_reads: 'int' = 0, host_units: 'int' = 0) -> None`
- [`DynamicEngram`](../src/origami/evolve/engram.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', cap=0.12, max_weight_gb=6, site='block')`
- [`DynamicsReceiver`](../src/origami/evolve/dynamics.py) `(symbols, report)`
- [`EvidenceInquiry`](../src/origami/evolve/internalize74.py) `(sources, *, scope, topic, choices, extract=None)`
- [`EvidenceSkill`](../src/origami/evolve/imprint74.py) `(model, *, labels, backend='auto', device='auto', max_weight_gb=6)`
- [`EvidenceSource`](../src/origami/evolve/internalize74.py) `(name: 'str', path: 'str | Path', origin: 'str', correct: 'int', total: 'int', cost: 'int' = 1) -> None`
- [`Evolve`](../src/origami/evolve/engine.py) `(model=None, *, config=EvolveConfig(rounds=3, steps=16, candidates=3, tokens=32, stop='line', depth=4, rank=8, batch=8, seed=42, scoped=False, refresh=True, support=0.5, lr=0.0005, policy='invariant', frontier=0.8, max_relative=0.04, max_drift=0.2, max_ppl=65.0, max_z=4.5, min_accuracy=0.8, min_pairs=0.7, selective=False, max_false_activation=0.0, counterfactual=0.0, min_class_recall=0.0, rehearsal='legacy', project=False, step_projection=False, interference=0.0, transfer_guard='margin', review_output=False, preserve_target=False, format_objective='off', format_weight=0.35, preserve_format=False, curriculum='off', geometry_weight=2.0, receiver_weight=0.0), device='auto', max_weight_gb=4, backend='auto')`
- [`EvolveConfig`](../src/origami/evolve/engine.py) `(rounds: int = 3, steps: int = 16, candidates: int = 3, tokens: int = 32, stop: str = 'line', depth: int = 4, rank: int = 8, batch: int = 8, seed: int = 42, scoped: bool = False, refresh: bool = True, support: float = 0.5, lr: float = 0.0005, policy: str = 'invariant', frontier: float = 0.8, max_relative: float = 0.04, max_drift: float = 0.2, max_ppl: float = 65.0, max_z: float = 4.5, min_accuracy: float = 0.8, min_pairs: float = 0.7, selective: bool = False, max_false_activation: float = 0.0, counterfactual: float = 0.0, min_class_recall: float = 0.0, rehearsal: str = 'legacy', project: bool = False, step_projection: bool = False, interference: float = 0.0, transfer_guard: str = 'margin', review_output: bool = False, preserve_target: bool = False, format_objective: str = 'off', format_weight: float = 0.35, preserve_format: bool = False, curriculum: str = 'off', geometry_weight: float = 2.0, receiver_weight: float = 0.0) -> None`
- [`EvolveJob`](../src/origami/evolve/job.py) `(spec, *, verifiers=None, verifier_versions=None)`
- [`find_witness`](../src/origami/evolve/verified_outcomes.py) `(trials: 'Iterable[T]', *, predict: 'Callable[[T], Iterable[int]]', verify: 'Callable[[T], Iterable[int]]', cost: 'Callable[[T], float]', budget: 'int') -> 'Witness | None'`
- [`format_diagnostics`](../src/origami/evolve/invariant.py) `(margins, correct, greedy)`
- [`format_rows`](../src/origami/evolve/invariant.py) `(cases, views=('lines', 'inline', 'list', 'short'), *, render=None)`
- [`FormatCase`](../src/origami/evolve/invariant.py) `(key: str, text: str, question: str, choices: tuple, correct: int) -> None`
- [`from_source`](../src/origami/evolve/lesson.py) `(source, *, download=False, split='train', subset=None, revision=None, **options)`
- [`GitVerifier`](../src/origami/evolve/git_rules.py) `(contracts, *, existing='', limit=4096)`
- [`GroundingTrial`](../src/origami/evolve/system_grounding.py) `(model, report)`
- [`HomeostasisConfig`](../src/origami/evolve/homeostasis.py) `(depth: 'int' = 3, rank: 'int' = 16, seed: 'int' = 73, steps: 'int' = 64, lr: 'float' = 0.00038, mode: 'str' = 'paired', strength: 'float' = 0.12, max_norm: 'float' = 0.16) -> None`
- [`HomeostaticLearner`](../src/origami/evolve/homeostasis.py) `(model, *, config=None)`
- [`identify_system`](../src/origami/evolve/identification.py) `(symbols, observe, *, budget=2400, cost=None, objective='auto', seed=40, max_states=20, horizon=64, expand=False)`
- [`Inquiry`](../src/origami/evolve/inquiry.py) `(space: 'ProbeSpace', strategy: 'Strategy', frozen: 'bool' = False) -> None`
- [`InquiryRequest`](../src/origami/evolve/applicability75.py) `(scope: 'str', subject: 'str', message: 'str', reason: 'str', alternatives: 'tuple') -> None`
- [`InvariantConsolidator`](../src/origami/evolve/consolidate68.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', mode='joint', guard='strict', anchor='cone', ridge=0.08, cap=0.16, numeric=None, max_weight_gb=6)`
- [`InvariantLearner`](../src/origami/evolve/consolidation.py) `(model, *, config=None)`
- [`InvariantMemory`](../src/origami/evolve/invariant_memory.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', max_weight_gb=6, mode='invariant', slots=4, steps=24, lr=0.001, strength=0.25, seed=67, gate=True)`
- [`Investigator`](../src/origami/evolve/investigator.py) `(profiles, *, costs=None, budget=8, max_queries=4)`
- [`LatentComposer`](../src/origami/evolve/latent70.py) `(model, *, backend='auto', device='auto', rank=None, ridge=0.03, max_weight_gb=6)`
- [`LearningOutcome`](../src/origami/evolve/runtime/transfer.py) `(model: 'str', order: 'str', stage: 'int', skill: 'str', history: 'str', panel: 'str', budget: 'str', families: 'int', solved: 'int', wrong: 'int', unanswered: 'int', acquired: 'int', dev_pairs: 'int', inherited: 'bool', emphasis: 'bool', retained: 'bool') -> None`
- [`LearningPlan`](../src/origami/evolve/predictive.py) `(forecasts: tuple[origami.evolve.predictive.CorrectionForecast, ...], references: int, seconds: float, _orders: tuple, _pool: tuple, _choices: tuple, _effects: tuple, _identifier: str, _review: object, _budget: int) -> None`
- [`LearningRuntime`](../src/origami/evolve/runtime/engine.py) `(model, *, directory, backend='auto', history='reset', mastery=None)`
- [`LessonDecision`](../src/origami/evolve/lesson_discovery.py) `(status: 'str', rule: 'str | None', discovery: 'tuple[str, ...]', confirmation: 'str | None', spent: 'int') -> None`
- [`LifecycleIntent`](../src/origami/evolve/lifecycle77.py) `(kind: 'str', target: 'str | None' = None) -> None`
- [`LifecycleReceiver`](../src/origami/evolve/lifecycle77.py) `(skill, *, scope, terms)`
- [`LifecycleReview`](../src/origami/evolve/lifecycle77.py) `(memory)`
- [`LifecycleSkills`](../src/origami/evolve/lifecycle77.py) `(memory, receiver, *, authorize, limit=32)`
- [`load_verified`](../src/origami/evolve/__init__.py) `(model, fold, report, *, device='auto', max_weight_gb=4, backend='auto')`
- [`mapped_signals`](../src/origami/evolve/relational_policy.py) `(preference, before, after)`
- [`MasteryGate`](../src/origami/evolve/mastery.py) `(acquisition: float = 0.95, transfer: float = 0.75, patience: int = 2) -> None`
- [`MasterySchedule`](../src/origami/evolve/mastery.py) `(stages, *, threshold=0.95, review=0.25, seed=42)`
- [`MemoryChange`](../src/origami/evolve/lifecycle77.py) `(scope: 'str', subject: 'str', event: 'str', order: 'int', priority: 'int', intent: 'LifecycleIntent', reference: 'str | None', message_hash: 'str', parent: 'str') -> None`
- [`MemoryDecision`](../src/origami/evolve/lifecycle77.py) `(action: 'str', answer: 'str | None', sources: 'tuple[str, ...]') -> None`
- [`MemoryLifecycle`](../src/origami/evolve/lifecycle77.py) `(*, scope, subject, labels, authorize, limit=256)`
- [`numeric_answer`](../src/origami/evolve/traces.py) `(text)`
- [`ObservationModel`](../src/origami/evolve/observations.py) `(record)`
- [`omni_lesson`](../src/origami/evolve/omni.py) `()`
- [`omni_prompt`](../src/origami/evolve/omni.py) `(text)`
- [`order_contrasts`](../src/origami/evolve/disentangle.py) `(states)`
- [`order_event`](../src/origami/evolve/disentangle.py) `(key, participants, statements, questions, *, ordinal=('Who is first?', 'Who is last?'), prefix='', suffix='\nAnswer:')`
- [`order_profile`](../src/origami/evolve/disentangle.py) `(events, role_answers, order_answers)`
- [`order_readout`](../src/origami/evolve/invariant.py) `(margins)`
- [`OrderLearner`](../src/origami/evolve/disentangle.py) `(model, *, method='selective', **settings)`
- [`PolicyDecision`](../src/origami/evolve/relational_policy.py) `(effect: int, write: int, margin: float, reason: str) -> None`
- [`predict_coordinates`](../src/origami/evolve/curriculum.py) `(primitive_states, primitive_targets, query_states, *, ridge=0.1)`
- [`prepare`](../src/origami/evolve/lesson.py) `(records, *, prompt='prompt', answer='answer', pair=None, family=None, labels=None, template='{text}', limit=128, teaching_rows=8, seed=42, protect=None)`
- [`ProbedCommands`](../src/origami/evolve/dynamics_probe.py) `(receiver, report)`
- [`ProbeSpace`](../src/origami/evolve/inquiry.py) `(profiles, *, costs=None, importance=None)`
- [`ReceiverCorrector`](../src/origami/evolve/correction.py) `(model, *, checkpoint=None, policy=None)`
- [`ReceiverFrame`](../src/origami/evolve/receiver.py) `(checkpoint: 'str', keys: 'tuple', targets: 'np.ndarray', scores: 'np.ndarray', protected: 'dict' = <factory>, updates: 'int' = 0, parent: 'str | None' = None) -> None`
- [`ReceiverPolicy`](../src/origami/evolve/receiver.py) `(max_updates: 'int' = 256, min_gain: 'float' = 0.02, sufficient: 'float | None' = 0.9, rule: 'str' = 'adaptive') -> None`
- [`ReceiverTrial`](../src/origami/evolve/receiver_session.py) `(e, report, frames, weights, forms, ids, labels, keys, seen, stats)`
- [`reciprocal_loss`](../src/origami/evolve/mastery.py) `(scores, targets, inverse, *, backend)`
- [`reciprocal_readout`](../src/origami/evolve/mastery.py) `(scores, inverse)`
- [`RecursiveLearner`](../src/origami/evolve/recursive.py) `(*, budget)`
- [`RelationalMasteryGate`](../src/origami/evolve/runtime/mastery.py) `(minimum: 'float' = 1.0) -> None`
- [`RelationalOperator`](../src/origami/evolve/operator71.py) `(composer, left, right, outcome)`
- [`RelationalPolicy`](../src/origami/evolve/relational_policy.py) `(intent: origami.evolve.relational_policy._Axis, context: origami.evolve.relational_policy._Axis, channels: int) -> None`
- [`RelationalTransform`](../src/origami/evolve/relational_transform.py) `(width: 'int', center: 'np.ndarray', offset: 'np.ndarray', linear: 'np.ndarray', interaction: 'np.ndarray', context: 'np.ndarray', scope: 'np.ndarray', direction: 'np.ndarray') -> None`
- [`RelationalTransport`](../src/origami/evolve/transport69.py) `(receiver, *, codes=('1', '3'), blank='0', sites=(1, 2), cap=0.5)`
- [`RelationalVerifier`](../src/origami/evolve/receiver_verify.py) `(model, *, policy=None, checkpoint=None)`
- [`RelationCase`](../src/origami/evolve/semantic_reader.py) `(reference: 'str', statement: 'str', first: 'str', second: 'str') -> None`
- [`RelationSpace`](../src/origami/evolve/composition.py) `(candidates)`
- [`remove_position_bias`](../src/origami/evolve/position_projection.py) `(scores)`
- [`repair_credit`](../src/origami/evolve/credit79.py) `(components, outcomes)`
- [`RepairCredit`](../src/origami/evolve/credit79.py) `(status: 'str', alternatives: 'tuple[tuple[str, ...], ...]', necessary: 'tuple[str, ...]', reversals: 'tuple[tuple[tuple[str, ...], str], ...]') -> None`
- [`ResolutionProbe`](../src/origami/evolve/resolve73.py) `(role: str, left: str, right: str, outcome: str) -> None`
- [`resolve_commands`](../src/origami/evolve/dynamics_probe.py) `(receiver, phrases, *, probe, budget)`
- [`response_codes`](../src/origami/evolve/relational_policy.py) `(signals, answers)`
- [`review_lesson`](../src/origami/evolve/lesson.py) `(weight=0.0)`
- [`RSI`](../src/origami/evolve/rsi.py) `(lesson, *, transfer=None, development=None, references=None, groups=None)`
- [`save_lesson`](../src/origami/evolve/lesson.py) `(lesson, path)`
- [`scope_worlds`](../src/origami/evolve/scope78.py) `(relations)`
- [`ScopeBank`](../src/origami/evolve/scope78.py) `(router, *, authorize)`
- [`ScopeDecision`](../src/origami/evolve/scope78.py) `(action: 'str', relations: 'tuple[str, ...]', margin: 'float | None' = None) -> None`
- [`ScopeRouter`](../src/origami/evolve/scope78.py) `(skill, *, relations)`
- [`score_bindings`](../src/origami/evolve/binding.py) `(events, answers)`
- [`score_families`](../src/origami/evolve/consolidation.py) `(families, answers)`
- [`select_lessons`](../src/origami/evolve/lesson_selection.py) `(*, evidence, strata, actions, results, answers, outcomes, limit: 'int') -> 'tuple[int, ...]'`
- [`select_strategy`](../src/origami/evolve/adaptive.py) `(base, candidates, *, rule='adaptive')`
- [`SemanticEquivalence`](../src/origami/evolve/equivalence.py) `(model, *, backend='auto', device='auto', max_weight_gb=4, anchors=('Alice', 'Bob'), answers=('Yes', 'No'))`
- [`starter`](../src/origami/evolve/lesson.py) `()`
- [`Strategy`](../src/origami/evolve/inquiry.py) `(weights: 'tuple' = (0.35, 0.25, 0.15, 0.1, 0.15), counterfactual: 'float' = 0.2, rehearsal: 'str' = 'adaptive') -> None`
- [`StrategyDiscovery`](../src/origami/evolve/discovery.py) `(blocks: 'int' = 12, pilot: 'int' = 2, rule: 'str' = 'persistent') -> None`
- [`StrategyEvidence`](../src/origami/evolve/adaptive.py) `(keys: tuple, views: tuple, hits: numpy.ndarray, margins: numpy.ndarray, protected: numpy.ndarray) -> None`
- [`SynthesizedReceiver`](../src/origami/evolve/synthesis_session.py) `(engine, reader, report, seen, keys, labels, ids)`
- [`SystemModel`](../src/origami/evolve/identification.py) `(symbols, record)`
- [`TaskSession`](../src/origami/evolve/task_session.py) `(path, *, scope)`
- [`TemporalBranches`](../src/origami/evolve/temporal76.py) `(receiver, *, authorize, limit=128)`
- [`TemporalProposal`](../src/origami/evolve/temporal76.py) `(scope: 'str', subject: 'str', order: 'int', event: 'str', parent: 'str | None', message_hash: 'str', kind: 'str', target: 'str | None', margin: 'float') -> None`
- [`TemporalReceiver`](../src/origami/evolve/temporal76.py) `(skill, *, scope, terms)`
- [`validate`](../src/origami/evolve/lesson.py) `(lesson)`
- [`validate_report`](../src/origami/evolve/evidence.py) `(data)`
- [`verify_binding`](../src/origami/evolve/binding.py) `(folder)`
- [`verify_compounding`](../src/origami/evolve/runtime/transfer.py) `(treatment, control, *, warmup=2, minimum_points=5.0, seed=9101, require_emphasis=False)`
- [`verify_consolidation`](../src/origami/evolve/consolidation.py) `(folder)`
- [`verify_homeostasis`](../src/origami/evolve/homeostasis_audit.py) `(folder)`
- [`Witness`](../src/origami/evolve/verified_outcomes.py) `(index: 'int', cost: 'float', outcomes: 'tuple[int, ...]', checked: 'int') -> None`

## origami

- [`AcceptanceReport`](../src/origami/auditing/acceptance.py) `(contract, results, metadata)`
- [`AcceptanceSuite`](../src/origami/auditing/acceptance.py) `(*, choices, cases, pairs)`
- [`Action`](../src/origami/grok_control.py) `(name: str, lr: float = 0.01, decay: float = 1.0, shrink: float = 0.0, within: float = 0.0, smooth: float = 0.0, mode: str = 'none', period: int = 25, keep: int = 2, strength: float = 0.5, pairing: tuple = ()) -> None`
- [`AdaptiveConsolidation`](../src/origami/evolve/adaptive_consolidation.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', strategy='adaptive', steps=24, seed=630, max_weight_gb=4)`
- [`AdaptiveInference`](../src/origami/adaptive/engine.py) `(model, *, policy='orig', context=384, memory_limit='24GB')`
- [`AdaptiveVerifier`](../src/origami/evolve/adaptive_verify.py) `(model, *, policy=None, checkpoint=None, restrict_invalid=False)`
- [`agreement`](../src/origami/transition_clock.py) `(n, ids, labels, left, right, readout)`
- [`analyze`](../src/origami/_compat.py) `(model, dataset, **kwargs)`
- [`ApplicabilityRouter`](../src/origami/evolve/applicability75.py) `(skill, *, scope, terms)`
- [`apply_recipe`](../src/origami/_compat.py) `(model, data, recipe, out, *, device='auto')`
- [`audit_change`](../src/origami/receiver/audit.py) `(app, question, index, replacement, choices=(), *, mode='auto', budget=None, k=None, history=False)`
- [`AuditResult`](../src/origami/auditing/result.py) `(answer: str, draft: str, action: str, trace: dict, work: dict) -> None`
- [`auto_plan`](../src/origami/anchoring.py) `(model, *, top_k=None, names=None, max_anchor_bytes=None)`
- [`autonomous`](../src/origami/portable/runtime.py) `(model, *, capacity=96, top_k=2, cache_bytes=67108864, steer=False, geometry=False, **options)`
- [`AutonomousBinder`](../src/origami/binding/engine.py) `(model=None, *, memory=None, context=2048, k=6, cache_bytes=0, memory_limit='24GB')`
- [`batches`](../src/origami/core.py) `(counts, sizes, steps, seed)`
- [`binding_contrast`](../src/origami/evolve/binding.py) `(states)`
- [`binding_profile`](../src/origami/evolve/binding_profile.py) `(events, answers)`
- [`binding_stability`](../src/origami/binding/stability.py) `(measurement)`
- [`BindingConfig`](../src/origami/evolve/binding.py) `(seed: int = 73, depth: int = 6, rank: int = 8, tap: int = 3, steps: int = 128, mode: str = 'binding', lr: float = 0.00025, weight: float = 0.12) -> None`
- [`BindingEngine`](../src/origami/completion/bindings.py) `(model=None, *, k=3, **kwargs)`
- [`BindingLearner`](../src/origami/evolve/binding.py) `(model, *, config=None)`
- [`boundary_pair`](../src/origami/evolve/invariant_memory.py) `(snapshot, axis, render)`
- [`BoundaryDiscovery`](../src/origami/evolve/boundary_discovery.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', max_weight_gb=4, feature_order='short')`
- [`bounded_step_`](../src/origami/safe_tangent.py) `(w, amount, iterations=5)`
- [`Budget`](../src/origami/intrinsic/control.py) `(attempts: int = 3, min_gap: float = 0.5, min_margin: float = 1.0, check_text: bool = True) -> None`
- [`Calibration`](../src/origami/portable/calibration.py) `(action: str, reason: str, choices: tuple[str, str], layer: int | None, strength: float, report: dict, _model: object, _relation: origami.portable.direction.Transform | None, _blocked: frozenset, min_margin: float, min_mass: float, _cutoff: float, _seen: frozenset) -> None`
- [`CautiousGate`](../src/origami/witness.py) `(model, optimizer, recipe, action_model=None, *, count, force=None)`
- [`check_cache`](../src/origami/cache_check.py) `(model, input_ids, *, steps=4, atol=0.001, rtol=0.0001)`
- [`Classifier`](../src/origami/ml.py) `(train, probe, gate, test, *, lr=0.18)`
- [`ClassifierSession`](../src/origami/portable/classifier.py) `(backend, layers)`
- [`CodingEngineer`](../src/origami/evolve/coding_engineer.py) `(path, *, scope)`
- [`compile_course`](../src/origami/evolve/runtime/course.py) `(records, *, kinds, settings=None, verifiers=None, verifier_versions=None)`
- [`compile_readout`](../src/origami/quotient.py) `(net, slopes)`
- [`Compiler`](../src/origami/compiler/core.py) `(weights, known, *, threshold=0.85, article=None, meta=None)`
- [`CompletionEngine`](../src/origami/completion/engine.py) `(model=None, *, k=3, **kwargs)`
- [`ConceptGrounder`](../src/origami/evolve/ground72.py) `(operator)`
- [`ConceptResolver`](../src/origami/evolve/resolve73.py) `(operator, *, scope)`
- [`Config`](../src/origami/core.py) `(batch: 'int' = 8, pilot: 'int' = 4, steps: 'int' = 24, seed: 'int' = 42, risk: 'float' = 0.25, margin: 'float' = 0.002, max_harm: 'float | None' = None, weights: 'dict[str, float] | None' = None, pairs: 'bool' = True) -> None`
- [`ConsensusGate`](../src/origami/consensus.py) `(*, false_cost=1.0, review_cost=1.0, probe_cost=0.0)`
- [`Consequence`](../src/origami/evolve/consequence.py) `(key: 'str', first: 'str', second: 'str', context: 'str' = '', cost: 'int' = 1) -> None`
- [`ConsequenceVerifier`](../src/origami/evolve/consequence.py) `(model, *, backend='auto', device='auto', max_weight_gb=4, labels=('A', 'B'))`
- [`ConsolidationConfig`](../src/origami/evolve/consolidation.py) `(seed: 'int' = 73, rank: 'int' = 16, depth: 'int' = 3, steps: 'int' = 32, rounds: 'int' = 4, lr: 'float' = 0.00024, strength: 'float' = 0.12, max_norm: 'float' = 0.16, objective: 'str' = 'family', focus: 'str' = 'weakest', gate: 'str' = 'invariant') -> None`
- [`ContinualLearner`](../src/origami/evolve/nexus.py) `(model, memory, *, mode='nexus', seed=73)`
- [`Continuous`](../src/origami/intrinsic/continuous.py) `(model='smol')`
- [`ControlReport`](../src/origami/auditing/control.py) `(action: str, reason: str, receiver: origami.auditing.control.Receiver, profile: str, sites: tuple, trials: tuple, selected: dict | None, checks: tuple, work: dict) -> None`
- [`CorrectionForecast`](../src/origami/evolve/predictive.py) `(pair: str, uncertainty: float, gain: float, downside: float, alignment: float, wrong: int) -> None`
- [`CreditPolicy`](../src/origami/evolve/credit79.py) `(components, *, features, receiver, costs=None)`
- [`dashboard`](../src/origami/integrated/dashboard.py) `(reference, candidate, path)`
- [`DecisionGuide`](../src/origami/evolve/guide.py) `(review: collections.abc.Callable[[str], str | None], budget: int, scores: collections.abc.Mapping[str, float] | None = None, strategy: str = 'opposition', choices: tuple[str, str] = ('A', 'B'), inquiry: object = None) -> None`
- [`DeltaAnchor`](../src/origami/anchoring.py) `(named_parameters, *, rate=0.05625, every=5, max_loss=1.25, offload=False)`
- [`Desk`](../src/origami/intrinsic/native.py) `(request: str, first: str, second: str) -> None`
- [`diagnosis`](../src/origami/integrated/workflow.py) `(report)`
- [`Diagnosis`](../src/origami/evolve/diagnosis80.py) `(repair: 'str | None', probes: 'tuple[str, ...]', spent: 'int', support: 'int', reason: 'str') -> None`
- [`DiagnosisPolicy`](../src/origami/evolve/diagnosis80.py) `(*, receiver, probes, repairs, budget=2)`
- [`discover_models`](../src/origami/portable/discovery.py) `(root=None)`
- [`discover_scope`](../src/origami/evolve/scope78.py) `(relations, outcomes)`
- [`Discovery`](../src/origami/evolve/internalize74.py) `(scope: 'str', subject: 'str', answer: 'str | None', reason: 'str', spent: 'int', margin: 'float', trace: 'tuple', snapshot: 'str') -> None`
- [`Draft`](../src/origami/evolve/task_session.py) `(source: 'str', tokens: 'int', seconds: 'float' = 0.0, prompt_tokens: 'int' = 0, cached: 'bool' = False, truncated: 'bool' = False, model_calls: 'int | None' = None, host_reads: 'int' = 0, host_units: 'int' = 0) -> None`
- [`DynamicEngram`](../src/origami/evolve/engram.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', cap=0.12, max_weight_gb=6, site='block')`
- [`Evidence`](../src/origami/intrinsic/policy.py) `(records: tuple[tuple[str, origami.intrinsic.native.Desk], ...] = ()) -> None`
- [`EvidenceDecision`](../src/origami/fusion.py) `(answer: str | None, action: str, reason: str, evolve: str | None, frozen: str | None, policy: str, margin: float, scores: dict, routed: bool, warning: str | None = None, layer: int | None = None) -> None`
- [`EvidenceInquiry`](../src/origami/evolve/internalize74.py) `(sources, *, scope, topic, choices, extract=None)`
- [`EvidenceIntegrator`](../src/origami/fusion.py) `(*, false_cost=1.0)`
- [`EvidenceSession`](../src/origami/fusion.py) `(model, run, *, template='{text}', device='auto', backend='auto', layer=None, max_weight_gb=4, false_cost=1.0, on_error='raise')`
- [`EvidenceSkill`](../src/origami/evolve/imprint74.py) `(model, *, labels, backend='auto', device='auto', max_weight_gb=6)`
- [`EvidenceSource`](../src/origami/evolve/internalize74.py) `(name: 'str', path: 'str | Path', origin: 'str', correct: 'int', total: 'int', cost: 'int' = 1) -> None`
- [`Evolve`](../src/origami/evolve/engine.py) `(model=None, *, config=EvolveConfig(rounds=3, steps=16, candidates=3, tokens=32, stop='line', depth=4, rank=8, batch=8, seed=42, scoped=False, refresh=True, support=0.5, lr=0.0005, policy='invariant', frontier=0.8, max_relative=0.04, max_drift=0.2, max_ppl=65.0, max_z=4.5, min_accuracy=0.8, min_pairs=0.7, selective=False, max_false_activation=0.0, counterfactual=0.0, min_class_recall=0.0, rehearsal='legacy', project=False, step_projection=False, interference=0.0, transfer_guard='margin', review_output=False, preserve_target=False, format_objective='off', format_weight=0.35, preserve_format=False, curriculum='off', geometry_weight=2.0, receiver_weight=0.0), device='auto', max_weight_gb=4, backend='auto')`
- [`EvolveConfig`](../src/origami/evolve/engine.py) `(rounds: int = 3, steps: int = 16, candidates: int = 3, tokens: int = 32, stop: str = 'line', depth: int = 4, rank: int = 8, batch: int = 8, seed: int = 42, scoped: bool = False, refresh: bool = True, support: float = 0.5, lr: float = 0.0005, policy: str = 'invariant', frontier: float = 0.8, max_relative: float = 0.04, max_drift: float = 0.2, max_ppl: float = 65.0, max_z: float = 4.5, min_accuracy: float = 0.8, min_pairs: float = 0.7, selective: bool = False, max_false_activation: float = 0.0, counterfactual: float = 0.0, min_class_recall: float = 0.0, rehearsal: str = 'legacy', project: bool = False, step_projection: bool = False, interference: float = 0.0, transfer_guard: str = 'margin', review_output: bool = False, preserve_target: bool = False, format_objective: str = 'off', format_weight: float = 0.35, preserve_format: bool = False, curriculum: str = 'off', geometry_weight: float = 2.0, receiver_weight: float = 0.0) -> None`
- [`EvolveJob`](../src/origami/evolve/job.py) `(spec, *, verifiers=None, verifier_versions=None)`
- [`FeedbackController`](../src/origami/feedback.py) `(action, threshold=0.75, replay=None)`
- [`finetune`](../src/origami/_compat.py) `(model, data, out, config=Config(batch=8, pilot=4, steps=24, seed=42, risk=0.25, margin=0.002, max_harm=None, weights=None, pairs=True), *, compare=False, plan_only=False, **kwargs)`
- [`fit_bridge`](../src/origami/bridge.py) `(source, native, *, split, groups, receiver=None, min_gain=0.05)`
- [`fit_clock`](../src/origami/transition_clock.py) `(x, y, penalty=12.0)`
- [`fit_direction`](../src/origami/intrinsic/session.py) `(train, labels, development, development_labels, *, method='inverse')`
- [`forecast`](../src/origami/core.py) `(w, singles, pairs)`
- [`from_classifier`](../src/origami/portable/classifier.py) `(model, *, device='cpu', revision=None, layers=None, max_weight_gb=4)`
- [`from_pretrained`](../src/origami/portable/session.py) `(model, *, backend='auto', device='auto', download=False, revision=None, max_weight_gb=24, autonomous=False)`
- [`from_torch`](../src/origami/portable/runtime.py) `(model, tokenizer, **options)`
- [`GateRecipe`](../src/origami/relational_gate.py) `(decay: float, strength: float, period: int = 10) -> None`
- [`geometry`](../src/origami/geometry.py) `(result)`
- [`Geometry`](../src/origami/unified/geometry.py) `(states: 'np.ndarray', profile: 'str', revision: 'str | None' = None) -> None`
- [`GrokController`](../src/origami/grok_control.py) `(actions, calibration=None, *, augmented=True)`
- [`HiddenGrokController`](../src/origami/transformer_control.py) `(n, calibration=None)`
- [`HomeostasisConfig`](../src/origami/evolve/homeostasis.py) `(depth: 'int' = 3, rank: 'int' = 16, seed: 'int' = 73, steps: 'int' = 64, lr: 'float' = 0.00038, mode: 'str' = 'paired', strength: 'float' = 0.12, max_norm: 'float' = 0.16) -> None`
- [`HomeostaticLearner`](../src/origami/evolve/homeostasis.py) `(model, *, config=None)`
- [`infer`](../src/origami/_compat.py) `(model, question, *, choices=None, **kwargs)`
- [`Inference`](../src/origami/studio/inference.py) `(session)`
- [`InferenceEngine`](../src/origami/free/engine.py) `(model=None, *, memory=None, context=2048, k=6, cache_bytes=0, memory_limit='24GB')`
- [`Inquiry`](../src/origami/evolve/inquiry.py) `(space: 'ProbeSpace', strategy: 'Strategy', frozen: 'bool' = False) -> None`
- [`InquiryRequest`](../src/origami/evolve/applicability75.py) `(scope: 'str', subject: 'str', message: 'str', reason: 'str', alternatives: 'tuple') -> None`
- [`Intrinsic`](../src/origami/intrinsic/engine.py) `(model='smol', *, _reader=None)`
- [`InvariantConsolidator`](../src/origami/evolve/consolidate68.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', mode='joint', guard='strict', anchor='cone', ridge=0.08, cap=0.16, numeric=None, max_weight_gb=6)`
- [`InvariantLearner`](../src/origami/evolve/consolidation.py) `(model, *, config=None)`
- [`InvariantMemory`](../src/origami/evolve/invariant_memory.py) `(model, *, labels=('A', 'B'), backend='auto', device='auto', max_weight_gb=6, mode='invariant', slots=4, steps=24, lr=0.001, strength=0.25, seed=67, gate=True)`
- [`Investigator`](../src/origami/evolve/investigator.py) `(profiles, *, costs=None, budget=8, max_queries=4)`
- [`LatentComposer`](../src/origami/evolve/latent70.py) `(model, *, backend='auto', device='auto', rank=None, ridge=0.03, max_weight_gb=6)`
- [`LearningOutcome`](../src/origami/evolve/runtime/transfer.py) `(model: 'str', order: 'str', stage: 'int', skill: 'str', history: 'str', panel: 'str', budget: 'str', families: 'int', solved: 'int', wrong: 'int', unanswered: 'int', acquired: 'int', dev_pairs: 'int', inherited: 'bool', emphasis: 'bool', retained: 'bool') -> None`
- [`LearningPlan`](../src/origami/evolve/predictive.py) `(forecasts: tuple[origami.evolve.predictive.CorrectionForecast, ...], references: int, seconds: float, _orders: tuple, _pool: tuple, _choices: tuple, _effects: tuple, _identifier: str, _review: object, _budget: int) -> None`
- [`LearningRuntime`](../src/origami/evolve/runtime/engine.py) `(model, *, directory, backend='auto', history='reset', mastery=None)`
- [`lfm3_adapters`](../src/origami/mlx_placement.py) `(model, plan)`
- [`lfm3_spectral_step`](../src/origami/mlx_spectrum.py) `(model, strength, *, policy='fixed', tokens=None, answers=None)`
- [`LifecycleIntent`](../src/origami/evolve/lifecycle77.py) `(kind: 'str', target: 'str | None' = None) -> None`
- [`LifecycleReceiver`](../src/origami/evolve/lifecycle77.py) `(skill, *, scope, terms)`
- [`LifecycleReview`](../src/origami/evolve/lifecycle77.py) `(memory)`
- [`LifecycleSkills`](../src/origami/evolve/lifecycle77.py) `(memory, receiver, *, authorize, limit=32)`
- [`load_evidence`](../src/origami/auditing/storage.py) `(path)`
- [`measure`](../src/origami/_compat.py) `(model, dataset, **kwargs)`
- [`measure_binding`](../src/origami/binding/factorial.py) `(app, question, choices, *, at=None, history=False, token_budget=None)`
- [`Memory`](../src/origami/integrated/memory.py) `(documents=())`
- [`memory`](../src/origami/_compat.py) `(documents=())`
- [`MemoryChange`](../src/origami/evolve/lifecycle77.py) `(scope: 'str', subject: 'str', event: 'str', order: 'int', priority: 'int', intent: 'LifecycleIntent', reference: 'str | None', message_hash: 'str', parent: 'str') -> None`
- [`MemoryDecision`](../src/origami/evolve/lifecycle77.py) `(action: 'str', answer: 'str | None', sources: 'tuple[str, ...]') -> None`
- [`MemoryLifecycle`](../src/origami/evolve/lifecycle77.py) `(*, scope, subject, labels, authorize, limit=256)`
- [`Model`](../src/origami/integrated/model.py) `(engine)`
- [`Nexus`](../src/origami/nexus/session.py) `(read, *, identity, verify, version, budget=Budget(rounds=3, reviews=4, rehearsal=12, reads=256, max_lessons=64, discovery_reviews=8))`
- [`order_contrasts`](../src/origami/evolve/disentangle.py) `(states)`
- [`order_event`](../src/origami/evolve/disentangle.py) `(key, participants, statements, questions, *, ordinal=('Who is first?', 'Who is last?'), prefix='', suffix='\nAnswer:')`
- [`order_profile`](../src/origami/evolve/disentangle.py) `(events, role_answers, order_answers)`
- [`OrderController`](../src/origami/order_aware.py) `(classes: int, decay: float = 0.92, low: float = 1.0, high: float = 1.0, best: float = 1.0, steps: int = 0) -> None`
- [`OrderLearner`](../src/origami/evolve/disentangle.py) `(model, *, method='selective', **settings)`
- [`Origami`](../src/origami/studio/session.py) `(model=None, *, profile=None, k=2, memory_limit='24GB', max_length=2048, settings=None)`
- [`paired`](../src/origami/integrated/assessment.py) `(base, candidate, *, samples=10000, seed=30202)`
- [`permutation_labels`](../src/origami/quotient.py) `(readout)`
- [`Placement`](../src/origami/mlx_placement.py) `(blocks: tuple[int, ...], ranks: tuple[int, ...], scores: tuple[float, ...], seed: int) -> None`
- [`placement_scores`](../src/origami/placement.py) `(energies, target=0)`
- [`plan_lfm3`](../src/origami/mlx_placement.py) `(model, token_ids, answers, *, seed, sites=4)`
- [`Policy`](../src/origami/integrated/assessment.py) `(method: str = 'relational', k: int = 3, views: int = 2, rule: str = 'mean') -> None`
- [`predict`](../src/origami/_compat.py) `(path, x, **kwargs)`
- [`predict_clock`](../src/origami/transition_clock.py) `(model, x)`
- [`ProbeSpace`](../src/origami/evolve/inquiry.py) `(profiles, *, costs=None, importance=None)`
- [`Question`](../src/origami/intrinsic/control.py) `(left: str, right: str | int) -> None`
- [`RankBudget`](../src/origami/placement.py) `(slots: int = 11, total: int = 88, sites: int = 4, minimum: int = 8, maximum: int = 32, quantum: int = 2) -> None`
- [`Readout`](../src/origami/intrinsic/continuous.py) `(words: tuple[str, ...], margins: tuple[float, ...], work: dict, seconds: float, mode: str) -> None`
- [`Receiver`](../src/origami/auditing/control.py) `(target: str, min_gain: float = 0.05, max_interference: float = 0.1) -> None`
- [`ReceiverCorrector`](../src/origami/evolve/correction.py) `(model, *, checkpoint=None, policy=None)`
- [`ReceiverEngine`](../src/origami/receiver/engine.py) `(model=None, *, memory=None, context=2048, k=6, cache_bytes=0, memory_limit='24GB')`
- [`recommend`](../src/origami/integrated/assessment.py) `(reports, *, protect=(), max_harm=0.0, budget=None, min_gain=0.0)`
- [`ReconstructionError`](../src/origami/portable/inverse.py) `(message, diagnostics)`
- [`recover_symmetry`](../src/origami/recovery.py) `(first_weight, readout, *, incoherent=False)`
- [`RecursiveLearner`](../src/origami/evolve/recursive.py) `(*, budget)`
- [`Relation`](../src/origami/intrinsic/records.py) `(profile: str, curve: tuple[float, ...]) -> None`
- [`relation_probe`](../src/origami/spectral_control.py) `(n, observed, labels, queries)`
- [`RelationalEngine`](../src/origami/intrinsic/session.py) `(model='smol')`
- [`RelationalGate`](../src/origami/relational_gate.py) `(model, optimizer, recipe, action_model=None, *, force=None, release='predict', fixed=None)`
- [`RelationalMasteryGate`](../src/origami/evolve/runtime/mastery.py) `(minimum: 'float' = 1.0) -> None`
- [`RelationalOperator`](../src/origami/evolve/operator71.py) `(composer, left, right, outcome)`
- [`RelationalTransport`](../src/origami/evolve/transport69.py) `(receiver, *, codes=('1', '3'), blank='0', sites=(1, 2), cap=0.5)`
- [`RelationalVerifier`](../src/origami/evolve/receiver_verify.py) `(model, *, policy=None, checkpoint=None)`
- [`RelationCase`](../src/origami/evolve/semantic_reader.py) `(reference: 'str', statement: 'str', first: 'str', second: 'str') -> None`
- [`RelationMemory`](../src/origami/intrinsic/records.py) `(records: tuple[tuple[str, origami.intrinsic.records.Relation], ...] = ()) -> None`
- [`RelationPage`](../src/origami/intrinsic/continuous.py) `(profile: str, values: tuple[float, float], curves: tuple[tuple[float, ...], tuple[float, ...]], encoder_tokens: int, seconds: float) -> None`
- [`remove_position_bias`](../src/origami/evolve/position_projection.py) `(scores)`
- [`repair_credit`](../src/origami/evolve/credit79.py) `(components, outcomes)`
- [`RepairCredit`](../src/origami/evolve/credit79.py) `(status: 'str', alternatives: 'tuple[tuple[str, ...], ...]', necessary: 'tuple[str, ...]', reversals: 'tuple[tuple[tuple[str, ...], str], ...]') -> None`
- [`Report`](../src/origami/integrated/assessment.py) `(policy, items, work)`
- [`ResolutionProbe`](../src/origami/evolve/resolve73.py) `(role: str, left: str, right: str, outcome: str) -> None`
- [`resolve_checkpoint`](../src/origami/portable/discovery.py) `(key, *, backend)`
- [`RSI`](../src/origami/evolve/rsi.py) `(lesson, *, transfer=None, development=None, references=None, groups=None)`
- [`run`](../src/origami/core.py) `(task, out, config=Config(batch=8, pilot=4, steps=24, seed=42, risk=0.25, margin=0.002, max_harm=None, weights=None, pairs=True), *, compare=True, plan_only=False, progress=None)`
- [`Runtime`](../src/origami/portable/runtime.py) `(session, *, capacity=96, top_k=2, cache_bytes=67108864, steer=False, geometry=False, own=False)`
- [`RuntimeResponse`](../src/origami/portable/runtime.py) `(text: str, action: str, evidence: tuple, links: tuple, work: dict, observations: dict, control: dict) -> None`
- [`SalienceQuantizer`](../src/origami/quantize.py) `(*, bits=3, n_subspaces=2, min_cell_mass=0.0, max_iter=20, seed=0)`
- [`schedule`](../src/origami/_compat.py) `(recipe, train_rows)`
- [`scope_worlds`](../src/origami/evolve/scope78.py) `(relations)`
- [`ScopeBank`](../src/origami/evolve/scope78.py) `(router, *, authorize)`
- [`ScopeDecision`](../src/origami/evolve/scope78.py) `(action: 'str', relations: 'tuple[str, ...]', margin: 'float | None' = None) -> None`
- [`ScopedEngine`](../src/origami/free/scope.py) `(model=None, *, memory=None, context=2048, k=6, cache_bytes=0, memory_limit='24GB')`
- [`ScopeRouter`](../src/origami/evolve/scope78.py) `(skill, *, relations)`
- [`score_bindings`](../src/origami/evolve/binding.py) `(events, answers)`
- [`score_families`](../src/origami/evolve/consolidation.py) `(families, answers)`
- [`selectivity_loss`](../src/origami/anchoring.py) `(clean, distractor, changed, *, margin=0.04, invariance=0.06, sensitivity=0.12)`
- [`SemanticEquivalence`](../src/origami/evolve/equivalence.py) `(model, *, backend='auto', device='auto', max_weight_gb=4, anchors=('Alice', 'Bob'), answers=('Yes', 'No'))`
- [`SensitivityReport`](../src/origami/portable/sensitivity.py) `(action: str, reason: str, profile: str, position: str, labels: tuple, target: str, baseline: dict, reference: dict, sites: tuple, controls: tuple, restored: bool, work: dict, settings: dict, diagnostics: tuple) -> None`
- [`Settings`](../src/origami/studio/product.py) `(context_management: bool = False, relational_memory: bool = False, verification: bool = False, adaptive_inference: bool = False, policy: str = 'basic', mode: str = 'auto', cache_bytes: int = 0, require_evidence: bool = False) -> None`
- [`SpectralController`](../src/origami/spectral_control.py) `(model, rule, seed=0)`
- [`SpectralRule`](../src/origami/spectral_control.py) `(strength: float = 1.5, every: int = 20, steer: float = 1.0, gamma: float = 0.65, mode: str = 'aligned') -> None`
- [`Strategy`](../src/origami/evolve/inquiry.py) `(weights: 'tuple' = (0.35, 0.25, 0.15, 0.1, 0.15), counterfactual: 'float' = 0.2, rehearsal: 'str' = 'adaptive') -> None`
- [`supervise`](../src/origami/relational.py) `(anchors, targets, pool, cues, channel, *, mode='sphere', cfg=Transport(inverse_temperature=30.0, cue_power=1.0, strength=0.65, neighbors=12, floor=0.02), seed=0)`
- [`tangent_step_`](../src/origami/tangent.py) `(w, amount, iterations=5, *, reverse=False)`
- [`TaskSession`](../src/origami/evolve/task_session.py) `(path, *, scope)`
- [`TemporalBranches`](../src/origami/evolve/temporal76.py) `(receiver, *, authorize, limit=128)`
- [`TemporalProposal`](../src/origami/evolve/temporal76.py) `(scope: 'str', subject: 'str', order: 'int', event: 'str', parent: 'str | None', message_hash: 'str', kind: 'str', target: 'str | None', margin: 'float') -> None`
- [`TemporalReceiver`](../src/origami/evolve/temporal76.py) `(skill, *, scope, terms)`
- [`Timeline`](../src/origami/free/context.py) `(documents=())`
- [`train`](../src/origami/_compat.py) `(model, data, out, *, steps=24, batch=8, seed=42, policy='balanced', evaluate=True, **kwargs)`
- [`Train`](../src/origami/studio/training.py) `(app)`
- [`Trainer`](../src/origami/integrated/training.py) `(model)`
- [`Transform`](../src/origami/portable/direction.py) `(profile: str, layers: tuple[int, ...], width: int, payload: bytes, examples: int, protected: int, coherence: tuple[float, ...], unique_examples: int | None = None, unique_protected: int | None = None) -> None`
- [`Transport`](../src/origami/relational.py) `(inverse_temperature: float = 30.0, cue_power: float = 1.0, strength: float = 0.65, neighbors: int = 12, floor: float = 0.02) -> None`
- [`verify`](../src/origami/_compat.py) `(reference, candidate, **kwargs)`
- [`Verify`](../src/origami/unified/session.py) `(kind: 'str' = 'exact', check: 'Callable | None' = None, version: 'str | None' = None) -> None`
- [`verify_binding`](../src/origami/evolve/binding.py) `(folder)`
- [`verify_compounding`](../src/origami/evolve/runtime/transfer.py) `(treatment, control, *, warmup=2, minimum_points=5.0, seed=9101, require_emphasis=False)`
- [`verify_consolidation`](../src/origami/evolve/consolidation.py) `(folder)`
- [`verify_homeostasis`](../src/origami/evolve/homeostasis_audit.py) `(folder)`
- [`WeightController`](../src/origami/weight_control.py) `(*, incoherent=False)`
- [`witness_probe`](../src/origami/witness.py) `(n, observed, labels, queries, *, limit=12)`
- [`Workbench`](../src/origami/unified/session.py) `(runtime, course=None)`
- [`Workflow`](../src/origami/integrated/workflow.py) `(model, *, policies=(Policy(method='full', k=2, views=1, rule='native'), Policy(method='bm25', k=2, views=1, rule='mean'), Policy(method='expand', k=2, views=1, rule='mean'), Policy(method='graph', k=2, views=1, rule='mean'), Policy(method='relational', k=2, views=1, rule='mean'), Policy(method='relational', k=2, views=2, rule='robust')), protect=(), max_harm=0.0, min_gain=0.0, budget=None)`
- [`xray`](../src/origami/xray.py) `(x, z, y, *, split, groups, rank=4, penalties=(0.01, 0.1, 1.0, 10.0))`

## Consolidation controls

- [`ReceiverVerification`](../src/origami/unified/equivalence.py) `(selector: 'str' = 'receiver', max_examples: 'int' = 4096, checks_per_step: 'int' = 6, max_generations: 'int' = 256) -> None`
- [`receiver_change`](../src/origami/unified/equivalence.py) `(target, before, after, checker)`
- [`receiver_family`](../src/origami/unified/equivalence.py) `(targets, before, after, checker)`
- [`CapabilityTracking`](../src/origami/unified/tracking.py) `(selector: 'str' = 'relational', max_examples: 'int' = 4096) -> None`
- [`ConsolidationWindows`](../src/origami/unified/windows.py) `(mode: 'str' = 'adaptive', history: 'int' = 3) -> None`
- [`Homeostasis`](../src/origami/unified/homeostasis.py) `(mode: 'str' = 'full', interval: 'int' = 4, rate: 'float' = 0.15, reserve: 'float' = 0.6, strength: 'float' = 0.08, max_blocks: 'int' = 4) -> None`

## Nexus methods

- [`check_format`](../src/origami/nexus/session.py) `(pilot, *, formats, generate, min_pairs)`
- [`compile`](../src/origami/nexus/session.py) `(rows, **kwargs)`
- [`course`](../src/origami/nexus/session.py) `(model, *, test, settings=None, rounds=None, render=None)`
- [`decide`](../src/origami/nexus/session.py) `(prompt, *, min_margin=0.0, memory=False)`
- [`discover`](../src/origami/nexus/session.py) `(pool, *, review, limit=None)`
- [`discover_views`](../src/origami/nexus/session.py) `(groups, *, review, limit=None)`
- [`explain`](../src/origami/nexus/session.py) `(prompt)`
- [`investigate`](../src/origami/nexus/session.py) `(events, *, contrast)`
- [`isolate`](../src/origami/nexus/session.py) `(evidence)`
- [`learn`](../src/origami/nexus/session.py) `(experience, *, adapt=None)`
- [`local`](../src/origami/nexus/session.py) `(model, *, verify, version, backend='auto', limits=Limits(memory_gib=25, reserve_gib=6, disk_gib=4, swap_growth_gib=1.25, seconds=3600, max_reads=2500), budget=Budget(rounds=3, reviews=4, rehearsal=12, reads=256, max_lessons=64, discovery_reviews=8), folder='.', labels=(' no', ' yes'))`
- [`plan`](../src/origami/nexus/session.py) `(experience, *, adapt=None)`
- [`qualify`](../src/origami/nexus/session.py) `(test)`
- [`restore`](../src/origami/nexus/session.py) `(path, *, sha256)`
- [`save`](../src/origami/nexus/session.py) `(path, *, serving=False)`
- [`text`](../src/origami/nexus/session.py) `(model, *, directory, backend='auto')`
- [`undo`](../src/origami/nexus/session.py) `()`

## Model methods

- [`analyze`](../src/origami/integrated/model.py) `(dataset, *, capabilities=None, policy=None)`
- [`answer`](../src/origami/integrated/model.py) `(question, choices, *, documents=(), policy=None, extract=False, abstain=False)`
- [`detach`](../src/origami/integrated/model.py) `()`
- [`enable_relational_inference`](../src/origami/integrated/model.py) `(*, memory=True, reconstruction=True, verification=True, compute_budget=2.0, k=3, method=None, chat_mode=True)`
- [`from_pretrained`](../src/origami/integrated/model.py) `(model, *, backend='mlx', adapter=None, **kwargs)`
- [`generate`](../src/origami/integrated/model.py) `(question, *, documents=(), max_tokens=64, chat_mode=None, return_details=False, abstain=False)`
- [`load`](../src/origami/integrated/model.py) `(model, *, directory='origami-run', backend='auto')`
- [`load_adapter`](../src/origami/integrated/model.py) `(path)`
- [`measure`](../src/origami/integrated/model.py) `(dataset, *, policy=None)`
- [`predict`](../src/origami/integrated/model.py) `(dataset, *, policies=None, protect=(), max_harm=0.0, budget=None, min_gain=0.0)`
- [`use_plan`](../src/origami/integrated/model.py) `(plan)`
- [`verify`](../src/origami/integrated/model.py) `(base, candidate, *, protect=(), max_harm=0.0)`

## LocalModel methods

- [`course`](../src/origami/unified/session.py) `(experience, *, verifier='exact', settings=None, rounds=None)`
- [`diagnose`](../src/origami/unified/session.py) `(*, reference, tasks, **options)`
- [`evolve`](../src/origami/unified/session.py) `(experience, *, strategy='auto', mastery=None, progress=None, pause_after=None, **options)`
- [`inspect`](../src/origami/unified/session.py) `(experience, *, strategy='auto', mastery=None, **options)`
- [`measure`](../src/origami/unified/session.py) `(prompts, *, skill=None, weight_gb=10)`
- [`open_engram`](../src/origami/unified/session.py) `(path, *, sha256, parent)`
- [`open_repair`](../src/origami/unified/session.py) `(path, *, sha256)`
- [`open_run`](../src/origami/unified/session.py) `(experience, **options)`
- [`open_shared`](../src/origami/unified/session.py) `(directory, *, sha256)`
- [`open_verified`](../src/origami/unified/session.py) `(directory, *, sha256, required=None)`
- [`protect`](../src/origami/unified/session.py) `(**skills)`
- [`repair`](../src/origami/unified/session.py) `(report, **options)`
- [`serve`](../src/origami/unified/session.py) `(*, required=None)`
- [`workshop`](../src/origami/unified/session.py) `(*, weight_gb=10)`

## Run methods

- [`consolidate`](../src/origami/unified/session.py) `(teach, development, *, audit, protected, parent=None, replay_pairs=0, initialization='inherit', policy='relational', epochs=3, lr=0.0003, seed=811, seconds=1800, max_updates=128, min_pairs=0.5, checkers=None, version=None, observe=None, transfer=None, windows=None)`
- [`evaluate`](../src/origami/unified/session.py) `(panel)`
- [`homeostasis`](../src/origami/unified/session.py) `(teach, development, *, parent, audit, protected, transfer, config=None, strategy='consolidate', windows=None, observe=None, replay_pairs=0, epochs=3, lr=0.0003, seed=811, seconds=1800, max_updates=128, min_pairs=0.5, checkers=None, version=None)`
- [`remember`](../src/origami/unified/session.py) `(teach, development, *, parent, audit, protected, transfer, observe=None, replay_pairs=0, seconds=1800, min_pairs=0.5, checkers=None, version=None)`
- [`report`](../src/origami/unified/session.py) `()`
- [`review`](../src/origami/unified/session.py) `(skill, prompt, *, verify, authorize)`
- [`save_verified`](../src/origami/unified/session.py) `(destination, *, required=None)`
- [`serve`](../src/origami/unified/session.py) `(*, required=None)`
- [`verify`](../src/origami/unified/session.py) `(*, replay=False)`

## SharedResult methods

- [`capability_calibration`](../src/origami/unified/shared.py) `(*, teach, development, audit, protected, transfer, checkers=None, version=None)`
- [`capability_history`](../src/origami/unified/shared.py) `()`
- [`capability_work`](../src/origami/unified/shared.py) `()`
- [`equivalence_history`](../src/origami/unified/shared.py) `()`
- [`save_engram`](../src/origami/unified/shared.py) `(path)`
- [`save_verified`](../src/origami/unified/shared.py) `(destination)`
- [`window_history`](../src/origami/unified/shared.py) `()`
- [`write_report`](../src/origami/unified/shared.py) `(path)`

## Geometry methods

- [`agreement`](../src/origami/unified/geometry.py) `()`
- [`reconstruct`](../src/origami/unified/geometry.py) `(answers, queries)`

## Verify methods

- [`accepts`](../src/origami/unified/session.py) `(prompt, expected, actual)`
- [`artifacts`](../src/origami/unified/session.py) `(rows, *, check)`

## SkillMemory methods

- [`disable`](../src/origami/unified/session.py) `(skill)`
- [`history`](../src/origami/unified/session.py) `(skill)`
- [`restore`](../src/origami/unified/session.py) `(skill, revision)`

## Workbench methods

- [`write`](../src/origami/unified/session.py) `(path, *, required=None)`

## DiagnosisReport methods

- [`summary`](../src/origami/unified/diagnosis.py) `()`

## Repair methods

- [`save_verified`](../src/origami/unified/diagnosis.py) `(destination)`
- [`serve`](../src/origami/unified/diagnosis.py) `()`
- [`verify`](../src/origami/unified/diagnosis.py) `(*, target, protected, token_tasks=())`

## RelationalMasteryGate methods

- [`contract`](../src/origami/evolve/runtime/mastery.py) `()`
- [`evaluate`](../src/origami/evolve/runtime/mastery.py) `(rows, outputs)`
- [`family`](../src/origami/evolve/runtime/mastery.py) `(group, *, answers, anchor, wording, irrelevant, obsolete, select_left, select_right)`
- [`validate`](../src/origami/evolve/runtime/mastery.py) `(course, *, adaptive=False)`

## LearningOutcome methods

- [`measure`](../src/origami/evolve/runtime/transfer.py) `(*, model, order, stage, skill, history, budget, rows, outputs, dev_before, dev_after, inherited, emphasis, retained)`

## LearningRuntime methods

- [`activate`](../src/origami/evolve/runtime/engine.py) `(skill, revision)`
- [`audit_serving`](../src/origami/evolve/runtime/engine.py) `(course, *, bundle=None, sha256=None, required=None)`
- [`compare_foundation`](../src/origami/evolve/runtime/engine.py) `(course)`
- [`dashboard`](../src/origami/evolve/runtime/engine.py) `(path, *, required=None)`
- [`evaluate_panel`](../src/origami/evolve/runtime/engine.py) `(course, panel)`
- [`export`](../src/origami/evolve/runtime/engine.py) `(destination, *, required=None)`
- [`from_pretrained`](../src/origami/evolve/runtime/engine.py) `(model, *, directory, backend='auto', history='reset', mastery=None)`
- [`inspect`](../src/origami/evolve/runtime/engine.py) `(course)`
- [`learn`](../src/origami/evolve/runtime/engine.py) `(course, *, pause_after=None, progress=None)`
- [`open_bundle`](../src/origami/evolve/runtime/engine.py) `(model, directory, *, sha256, required=None)`
- [`paired_results`](../src/origami/evolve/runtime/engine.py) `(course=None)`
- [`readiness`](../src/origami/evolve/runtime/engine.py) `(required)`
- [`recheck`](../src/origami/evolve/runtime/engine.py) `(course)`
- [`report`](../src/origami/evolve/runtime/engine.py) `(*, required=None)`
- [`review`](../src/origami/evolve/runtime/engine.py) `(course, skill, prompt, *, verify, authorize)`
- [`serve`](../src/origami/evolve/runtime/engine.py) `(*, required=None)`
- [`verify`](../src/origami/evolve/runtime/engine.py) `(course)`

## AdaptiveVerifier methods

- [`answer`](../src/origami/evolve/adaptive_verify.py) `(prompt, *, apply=False)`
- [`calibrate`](../src/origami/evolve/adaptive_verify.py) `(fit, guard, *, save_to=None, seconds=900)`
- [`close`](../src/origami/evolve/adaptive_verify.py) `()`

## RelationalVerifier methods

- [`answer`](../src/origami/evolve/receiver_verify.py) `(prompt, *, apply=False, method='intrinsic', restrict_invalid=False, scope='records')`
- [`calibrate`](../src/origami/evolve/receiver_verify.py) `(examples, *, save_to=None, seconds=900)`
- [`close`](../src/origami/evolve/receiver_verify.py) `()`

## ReceiverCorrector methods

- [`answer`](../src/origami/evolve/correction.py) `(prompt, *, method='validity')`
- [`calibrate`](../src/origami/evolve/correction.py) `(teach, development, *, save_to=None, seconds=900)`
- [`close`](../src/origami/evolve/correction.py) `()`

## OrderLearner methods

- [`audit`](../src/origami/evolve/disentangle.py) `(events)`
- [`close`](../src/origami/evolve/disentangle.py) `()`
- [`config`](../src/origami/evolve/disentangle.py) `(method, **settings)`
- [`fit`](../src/origami/evolve/disentangle.py) `(teach, dev, *, rehearsal, folder, seconds=1800)`
- [`generate`](../src/origami/evolve/disentangle.py) `(prompts, *, tokens=6)`
- [`intervene`](../src/origami/evolve/disentangle.py) `(events)`
- [`load_candidate`](../src/origami/evolve/disentangle.py) `(folder)`
- [`reset`](../src/origami/evolve/disentangle.py) `()`
- [`screen`](../src/origami/evolve/disentangle.py) `(folder, events, *, guards)`

## BindingLearner methods

- [`audit`](../src/origami/evolve/binding.py) `(events)`
- [`close`](../src/origami/evolve/binding.py) `()`
- [`fit`](../src/origami/evolve/binding.py) `(teach, dev, *, rehearsal, folder, seconds=1800)`
- [`generate`](../src/origami/evolve/binding.py) `(prompts, *, tokens=6)`
- [`intervene`](../src/origami/evolve/binding.py) `(events)`
- [`load_candidate`](../src/origami/evolve/binding.py) `(folder)`
- [`reset`](../src/origami/evolve/binding.py) `()`
- [`screen`](../src/origami/evolve/binding.py) `(folder, events, *, guards)`

## InvariantLearner methods

- [`audit`](../src/origami/evolve/consolidation.py) `(families, *, guards=None)`
- [`close`](../src/origami/evolve/consolidation.py) `()`
- [`fit`](../src/origami/evolve/consolidation.py) `(teach, dev, confirm, *, rehearsal, guards, folder, seconds=3600)`
- [`generate`](../src/origami/evolve/consolidation.py) `(prompts, *, tokens=12)`
- [`load`](../src/origami/evolve/consolidation.py) `(folder, *, round_number=None)`
- [`open_run`](../src/origami/evolve/consolidation.py) `(model, folder, *, round_number=None)`

## HomeostaticLearner methods

- [`audit`](../src/origami/evolve/homeostasis.py) `(teach, dev, heldout, *, folder)`
- [`close`](../src/origami/evolve/homeostasis.py) `()`
- [`export_research_copy`](../src/origami/evolve/homeostasis.py) `(folder, destination)`
- [`fit`](../src/origami/evolve/homeostasis.py) `(teach, dev, *, order, protect, folder, seconds=3600, unconditional=False)`
- [`generate`](../src/origami/evolve/homeostasis.py) `(prompts, *, tokens=12)`
- [`inspect`](../src/origami/evolve/homeostasis.py) `(pairs)`
- [`load`](../src/origami/evolve/homeostasis.py) `(folder, *, visit=None)`
- [`open_run`](../src/origami/evolve/homeostasis.py) `(model, folder, *, visit=None)`

## ContinualLearner methods

- [`audit`](../src/origami/evolve/nexus.py) `(lessons, *, protected)`
- [`close`](../src/origami/evolve/nexus.py) `()`
- [`export`](../src/origami/evolve/nexus.py) `(destination, *, research=False)`
- [`generate`](../src/origami/evolve/nexus.py) `(prompt, *, stage=None, tokens=16)`
- [`learn`](../src/origami/evolve/nexus.py) `(name, *, teach, dev, protect=None, seconds=180)`

## EvolveJob methods

- [`archive`](../src/origami/evolve/job.py) `(out, destination)`
- [`continual`](../src/origami/evolve/job.py) `(rows, *, kinds, settings=None, **kw)`
- [`disabled`](../src/origami/evolve/job.py) `(out)`
- [`export`](../src/origami/evolve/job.py) `(out, destination)`
- [`from_feedback`](../src/origami/evolve/job.py) `(items, *, kinds, settings=None, probe=None, **kw)`
- [`from_json`](../src/origami/evolve/job.py) `(path, **kw)`
- [`from_jsonl`](../src/origami/evolve/job.py) `(path, **kw)`
- [`from_rows`](../src/origami/evolve/job.py) `(rows, *, kinds, settings=None, **kw)`
- [`guarded`](../src/origami/evolve/job.py) `(model, out, *, validate)`
- [`inspect`](../src/origami/evolve/job.py) `()`
- [`open_bundle`](../src/origami/evolve/job.py) `(model, directory, *additional)`
- [`report`](../src/origami/evolve/job.py) `(out)`
- [`route`](../src/origami/evolve/job.py) `(out, name, *, enabled)`
- [`run`](../src/origami/evolve/job.py) `(model, *, out, backend='auto', pause_after=None, preflight=False, progress=None, prior=None)`
- [`save`](../src/origami/evolve/job.py) `(path)`
- [`serve`](../src/origami/evolve/job.py) `(model, out)`
- [`status`](../src/origami/evolve/job.py) `(out)`
- [`verify`](../src/origami/evolve/job.py) `(out)`

## RSI methods

- [`adapt`](../src/origami/evolve/rsi.py) `(model, *, out, objectives=('augment', 'consistency', 'worst', 'relational'), rates=None, settings=None, backend='auto', device='auto', max_weight_gb=8, rule='adaptive', progress=None)`
- [`binary`](../src/origami/evolve/rsi.py) `(records, *, instruction, labels, **options)`
- [`curriculum`](../src/origami/evolve/rsi.py) `(lesson, *, rows, coordinates, objective='intrinsic', geometry_weight=2.0, **panels)`
- [`example`](../src/origami/evolve/rsi.py) `(*, wrap='plain')`
- [`from_json`](../src/origami/evolve/rsi.py) `(path)`
- [`inspect`](../src/origami/evolve/rsi.py) `()`
- [`invariant`](../src/origami/evolve/rsi.py) `(records, *, instruction, labels, teaching_layouts=('lines', 'inline', 'list', 'short'), **options)`
- [`layout`](../src/origami/evolve/rsi.py) `(name)`
- [`lesson`](../src/origami/evolve/rsi.py) `()`
- [`mastery`](../src/origami/evolve/rsi.py) `(lesson, *, weight=1.0, **panels)`
- [`run`](../src/origami/evolve/rsi.py) `(model, *, out, mode=None, budget=2, settings=None, backend='auto', device='auto', max_weight_gb=8, verify=None, review=None, scores=None, d1=None, records=False, check=False, baseline=False, samples=0, preview=False, require_stable=True, progress=None, inquiry=None, development_only=False, expected_model=None, expected_adapter=None)`
- [`verify_adaptation`](../src/origami/evolve/rsi.py) `(directory)`
- [`verify_run`](../src/origami/evolve/rsi.py) `(directory)`

## RecursiveLearner methods

- [`fit`](../src/origami/evolve/recursive.py) `(model, skills, *, out, budget=2, seed=42, backend='auto', device='auto', max_weight_gb=8, progress=None)`
- [`load`](../src/origami/evolve/recursive.py) `(path)`
- [`run`](../src/origami/evolve/recursive.py) `(model, task, space, *, out, backend='auto', device='auto', seed=42, max_weight_gb=8, control=None, records=True, verify=None, review=None)`
- [`verify_sources`](../src/origami/evolve/recursive.py) `(directory)`

## Investigator methods

- [`affordable`](../src/origami/evolve/investigator.py) `(units)`
- [`ask`](../src/origami/evolve/investigator.py) `()`
- [`candidate`](../src/origami/evolve/investigator.py) `()`
- [`contrast`](../src/origami/evolve/investigator.py) `(first, second)`
- [`lists`](../src/origami/evolve/investigator.py) `(observations, *, max_items=5, budget=12, max_queries=4)`
- [`observe`](../src/origami/evolve/investigator.py) `(key, answer)`
- [`predictions`](../src/origami/evolve/investigator.py) `(key)`
- [`probe`](../src/origami/evolve/investigator.py) `(key)`
- [`report`](../src/origami/evolve/investigator.py) `()`
- [`run`](../src/origami/evolve/investigator.py) `(read: 'Callable')`
- [`teaching_pair`](../src/origami/evolve/investigator.py) `(key, first, second, *, pair, prompts, replies)`

## CodingEngineer methods

- [`assess`](../src/origami/evolve/task_session.py) `(before, after, *, required, setup, old_cost, new_cost, uses, evidence)`
- [`diagnose`](../src/origami/evolve/task_session.py) `(expected, rival, observed)`
- [`generator`](../src/origami/evolve/task_generation.py) `(model, tokenizer, *, backend, prompt=None, max_tokens=128, max_input=4096, chat=True, chat_options=None, delimiter=None)`
- [`grade`](../src/origami/evolve/task_proposals.py) `(batch, targets, *, subgroups=None, verify=None, decode=None)`
- [`history`](../src/origami/evolve/task_session.py) `()`
- [`lessons`](../src/origami/evolve/task_session.py) `(requests)`
- [`progress`](../src/origami/evolve/task_session.py) `()`
- [`propose`](../src/origami/evolve/task_proposals.py) `(rows, *, generate, **options)`
- [`ranked`](../src/origami/evolve/task_data.py) `(rank, *, split)`
- [`recall`](../src/origami/evolve/task_session.py) `(key)`
- [`replay`](../src/origami/evolve/task_session.py) `(check, *, required=None)`
- [`retire`](../src/origami/evolve/task_session.py) `(key, *, reason)`
- [`run`](../src/origami/evolve/task_data.py) `(rows, *, generate, target=None, verify=None, request='input', key='id', evidence=None, group=None, audit=False, decode=None, choices=('answer',), expand=None, known=None, family=None, probes=None, predict=None, observe=None, policy='learned', max_reads=1, budget=64, token_limit=2048, limit=128, total_tokens=None, total_units=None)`
- [`solve`](../src/origami/evolve/task_session.py) `(key, choices, *, draft, verify, evidence, family=None, probes=None, predict=None, observe=None, parts=None, compose=None, policy='learned', known=None, equivalent=False, budget=64, token_limit=2048, max_reads=1, audit=False, group=None, json_mode=None, rivals=(), split=None)`
- [`training_rows`](../src/origami/evolve/task_data.py) `(prompts, *, pairs=None, skill=None)`
- [`workbench`](../src/origami/evolve/task_session.py) `(path)`

## TaskSession methods

- [`assess`](../src/origami/evolve/task_session.py) `(before, after, *, required, setup, old_cost, new_cost, uses, evidence)`
- [`diagnose`](../src/origami/evolve/task_session.py) `(expected, rival, observed)`
- [`generator`](../src/origami/evolve/task_generation.py) `(model, tokenizer, *, backend, prompt=None, max_tokens=128, max_input=4096, chat=True, chat_options=None, delimiter=None)`
- [`grade`](../src/origami/evolve/task_proposals.py) `(batch, targets, *, subgroups=None, verify=None, decode=None)`
- [`history`](../src/origami/evolve/task_session.py) `()`
- [`lessons`](../src/origami/evolve/task_session.py) `(requests)`
- [`progress`](../src/origami/evolve/task_session.py) `()`
- [`propose`](../src/origami/evolve/task_proposals.py) `(rows, *, generate, **options)`
- [`ranked`](../src/origami/evolve/task_data.py) `(rank, *, split)`
- [`recall`](../src/origami/evolve/task_session.py) `(key)`
- [`replay`](../src/origami/evolve/task_session.py) `(check, *, required=None)`
- [`retire`](../src/origami/evolve/task_session.py) `(key, *, reason)`
- [`run`](../src/origami/evolve/task_data.py) `(rows, *, generate, target=None, verify=None, request='input', key='id', evidence=None, group=None, audit=False, decode=None, choices=('answer',), expand=None, known=None, family=None, probes=None, predict=None, observe=None, policy='learned', max_reads=1, budget=64, token_limit=2048, limit=128, total_tokens=None, total_units=None)`
- [`solve`](../src/origami/evolve/task_session.py) `(key, choices, *, draft, verify, evidence, family=None, probes=None, predict=None, observe=None, parts=None, compose=None, policy='learned', known=None, equivalent=False, budget=64, token_limit=2048, max_reads=1, audit=False, group=None, json_mode=None, rivals=(), split=None)`
- [`training_rows`](../src/origami/evolve/task_data.py) `(prompts, *, pairs=None, skill=None)`
- [`workbench`](../src/origami/evolve/task_session.py) `(path)`

## Draft methods


## ProbeSpace methods

- [`experiment`](../src/origami/evolve/inquiry.py) `()`
- [`fingerprint`](../src/origami/evolve/inquiry.py) `()`
- [`from_rules`](../src/origami/evolve/inquiry.py) `(cases, rules, **options)`
- [`inquiry`](../src/origami/evolve/inquiry.py) `(strategy=Strategy(weights=(0.35, 0.25, 0.15, 0.1, 0.15), counterfactual=0.2, rehearsal='adaptive'), *, frozen=False)`

## GitVerifier methods

- [`probe`](../src/origami/evolve/git_rules.py) `(question, text)`
- [`suggest_probe`](../src/origami/evolve/git_rules.py) `(question, candidates)`

## Harness methods

- [`audit`](../src/origami/evolve/harness.py) `(cases, protected, *, plain, assisted, cold, verify)`
- [`discover`](../src/origami/evolve/harness.py) `(practice, confirm, *, solve: 'Callable', edit: 'Callable', verify: 'Callable', min_gain: 'int' = 1)`
- [`lessons`](../src/origami/evolve/harness.py) `(rows, *, solve: 'Callable', verify: 'Callable')`
- [`load`](../src/origami/evolve/harness.py) `(path, *, scope)`
- [`save`](../src/origami/evolve/harness.py) `(path)`

## RelationalTransform methods

- [`apply`](../src/origami/evolve/relational_transform.py) `(fields, states, *, dose, threshold=0.0, minimum=0.1, fixed=False)`
- [`apply_mlx`](../src/origami/evolve/relational_transform.py) `(fields, states, *, dose, threshold=0.0, minimum=0.1, fixed=False)`
- [`fit`](../src/origami/evolve/relational_transform.py) `(fields, states, answers, gradients, *, protected, ridge=0.03, order=2)`
- [`scores`](../src/origami/evolve/relational_transform.py) `(fields, states)`

## RelationalPolicy methods

- [`apply`](../src/origami/evolve/relational_policy.py) `(states, direction, decisions, *, dose)`
- [`apply_mlx`](../src/origami/evolve/relational_policy.py) `(states, direction, decisions, *, dose)`
- [`decide`](../src/origami/evolve/relational_policy.py) `(intents, contexts, signals, *, margin, minimum=0.1)`
- [`fit`](../src/origami/evolve/relational_policy.py) `(intents, contexts, signals, answers, *, intent_ridge=0.3, context_ridge=0.3)`

## ConsensusGate methods

- [`confirm`](../src/origami/consensus.py) `(first, second, verifier, expected, *, groups)`
- [`decide`](../src/origami/consensus.py) `(first, second, *, verify=None, groups=None, blocked=None)`

## EvidenceIntegrator methods

- [`confirm`](../src/origami/fusion.py) `(states, answers, targets, *, groups, routed=None, incumbent='evolve')`
- [`decide`](../src/origami/fusion.py) `(states, answers, *, routed=None, blocked=None, policy='adaptive')`
- [`fit`](../src/origami/fusion.py) `(states, answers, targets, *, groups=None, routed=None)`

## EvidenceSession methods

- [`close`](../src/origami/fusion.py) `()`
- [`confirm`](../src/origami/fusion.py) `(examples, *, groups, incumbent='evolve')`
- [`decide`](../src/origami/fusion.py) `(texts, *, blocked=None, policy='adaptive')`
- [`fit`](../src/origami/fusion.py) `(examples, *, groups=None)`
- [`measure`](../src/origami/fusion.py) `(texts)`

## EvidenceDecision methods

- [`restrict`](../src/origami/fusion.py) `(*, evolve, frozen)`
- [`to_dict`](../src/origami/fusion.py) `()`

## Evolve methods

- [`audit`](../src/origami/evolve/engine.py) `(tests, *, predictions=False, unsupported=None, records=False, transfer=None, record_context=None)`
- [`bind_dynamics`](../src/origami/evolve/engine.py) `(receiver, *, train, development, verification, protected, probe)`
- [`check_transfer`](../src/origami/evolve/engine.py) `(transfer)`
- [`close`](../src/origami/evolve/engine.py) `()`
- [`contextual_receiver`](../src/origami/evolve/engine.py) `(*, train, development, verification, protected, labels)`
- [`crossed_receiver`](../src/origami/evolve/engine.py) `(*, train, development, verification, protected, labels, exclusive)`
- [`decide`](../src/origami/evolve/boundary.py) `(prompts)`
- [`discover`](../src/origami/evolve/engine.py) `(*, train, development, labels, inverse, protected=(), holdout=(), plan=None, sweeps=1, strategies=('plain', 'hard', 'active'), keep_evidence=False)`
- [`engineer`](../src/origami/evolve/engine.py) `(path, *, scope)`
- [`engineer_receiver`](../src/origami/evolve/engine.py) `(*, train, development, labels, inverse, protected=(), epochs=(1, 4, 8), policy=None)`
- [`export`](../src/origami/evolve/engine.py) `(path)`
- [`fit`](../src/origami/evolve/engine.py) `(questions, validation, *, anchors, verify, scaffold='', calibration=None, lessons=None, unsupported=None, reject_calibration=None, progress=None, discovery_pairs=None, guide=None, development=None)`
- [`generate`](../src/origami/evolve/engine.py) `(prompts, *, original=False, fallback=False)`
- [`harness`](../src/origami/evolve/engine.py) `(*, scope, budget=2048, rounds=3)`
- [`mount`](../src/origami/evolve/engine.py) `(path, *, audit_digest=None)`
- [`plan_corrections`](../src/origami/evolve/engine.py) `(corrections, references, *, verify, budget, choices=('A', 'B'))`
- [`preflight`](../src/origami/evolve/engine.py) `(questions, validation, *, anchors, lessons, calibration, tests, scaffold='', unsupported=None, reject_calibration=None, unsupported_test=None, transfer=None, discovery_pairs=None, guide=None, development=None)`
- [`relation_states`](../src/origami/evolve/engine.py) `(prompts, *, original=False)`
- [`report`](../src/origami/evolve/engine.py) `()`
- [`route`](../src/origami/evolve/scope.py) `(prompts)`
- [`save_predictions`](../src/origami/evolve/engine.py) `(path)`
- [`save_report`](../src/origami/evolve/engine.py) `(path)`
- [`synthesize_receiver`](../src/origami/evolve/engine.py) `(*, train, development, verification, protected, labels, inverse, selective=False)`
- [`task`](../src/origami/evolve/engine.py) `(path, *, scope)`

## LearningPlan methods

- [`estimate`](../src/origami/evolve/predictive.py) `(strategy='relational')`
- [`job`](../src/origami/evolve/predictive.py) `(strategy='relational', *, require_positive=False)`
- [`selected`](../src/origami/evolve/predictive.py) `(strategy='relational')`
- [`stability`](../src/origami/evolve/predictive.py) `(strategy='relational')`

## Session methods

- [`audit`](../src/origami/portable/session.py) `(prompt, relation, *, strength=0.25, layer=None)`
- [`calibrate`](../src/origami/portable/session.py) `(pairs, checks, *, confirm, protected, choices=(' Yes', ' No'), strengths=(0.1, 0.25, 0.5), max_js=0.02, min_margin=0.0, min_mass=0.0)`
- [`chord`](../src/origami/portable/session.py) `(first, second, checks, *, confirm, protected, layer=None, step=0.2, max_js=0.02, min_gain=0.1, goal='token')`
- [`close`](../src/origami/portable/session.py) `()`
- [`generate`](../src/origami/portable/session.py) `(prompt, *, relation=None, strength=0.25, layer=None, plan=None, target=None, max_new_tokens=32)`
- [`learn`](../src/origami/portable/session.py) `(pairs, *, protect=())`
- [`match`](../src/origami/portable/session.py) `(target, candidates, *, min_gap=0.001)`
- [`measure`](../src/origami/portable/session.py) `(first, second)`
- [`rank`](../src/origami/portable/session.py) `(source, candidates, *, relation=None, min_gap=0.01)`
- [`reconstruct`](../src/origami/portable/session.py) `(source, relation, *, also=(), max_disagreement=0.05)`
- [`reflect`](../src/origami/portable/session.py) `(question, choices=None, *, compare=False)`
- [`score_choices`](../src/origami/portable/session.py) `(prompt, choices=(' Yes', ' No'))`
- [`score_consensus`](../src/origami/portable/session.py) `(render, labels, *, tokens=None)`
- [`select`](../src/origami/portable/session.py) `(relation, checks, *, protected, strengths=(0.15, 0.3), layer=None, max_js=0.02, min_gain=0.1, goal='token')`
- [`sensitivity`](../src/origami/portable/session.py) `(source, donor, *, target, choices=None, relation=None, strength=0.25, verify_on=None, protect=(), min_gain=0.05, max_interference=0.1)`
- [`states`](../src/origami/portable/session.py) `(texts, *, layer=None, pooled=False)`
- [`sweep`](../src/origami/portable/session.py) `(prompt, relation, *, layer=None)`

## Runtime methods

- [`answer`](../src/origami/portable/runtime.py) `(question, *, policy='adaptive', max_new_tokens=8, gain=1.0, limit=0.22, extract=False)`
- [`audit`](../src/origami/portable/runtime.py) `(question, choices=None, *, review=True)`
- [`chat`](../src/origami/portable/runtime.py) `(message, *, max_new_tokens=64)`
- [`choose`](../src/origami/portable/runtime.py) `(source, candidates, *, policy='mean', min_gap=0.01)`
- [`clear`](../src/origami/portable/runtime.py) `()`
- [`close`](../src/origami/portable/runtime.py) `()`
- [`compare_readers`](../src/origami/portable/runtime.py) `(passage, question)`
- [`control`](../src/origami/portable/runtime.py) `(question, choices, receiver, *, verify_on, protect=(), strengths=(0.04, 0.08, 0.16))`
- [`correct`](../src/origami/portable/runtime.py) `(revision, *, record=None)`
- [`generate`](../src/origami/portable/runtime.py) `(prompt, *, max_new_tokens=32)`
- [`predict`](../src/origami/portable/runtime.py) `(question, *, policy='hybrid', limit=0.22)`
- [`read`](../src/origami/portable/runtime.py) `(passage, question, *, policy='relational', allow_abstain=True)`
- [`records`](../src/origami/portable/runtime.py) `()`
- [`reflect`](../src/origami/portable/runtime.py) `(question, choices=None, *, review=True, compare=False, audit=False)`
- [`remember`](../src/origami/portable/runtime.py) `(text, *, replaces=None)`
- [`replay_audit`](../src/origami/portable/runtime.py) `(result)`
- [`reply`](../src/origami/portable/runtime.py) `(message, *, max_new_tokens=64, chat=True)`
- [`sensitivity`](../src/origami/portable/runtime.py) `(source, donor, **settings)`
- [`transformation`](../src/origami/portable/runtime.py) `(source, *, policy='mean')`

## Compiler methods

- [`answer`](../src/origami/compiler/core.py) `(text, choices, *, model=None, mode='safe')`
- [`ask`](../src/origami/compiler/core.py) `(question, documents, *, model, max_tokens=12)`
- [`compile`](../src/origami/compiler/core.py) `(text, choices)`
- [`fit`](../src/origami/compiler/core.py) `(rows, *, seed=123, epochs=10, lr=0.025, contrast=None, threshold=0.85, backend='auto')`
- [`load`](../src/origami/compiler/core.py) `(path=None)`
- [`save`](../src/origami/compiler/core.py) `(path)`
- [`select`](../src/origami/compiler/core.py) `(question, documents)`

## Transform methods

- [`load`](../src/origami/portable/direction.py) `(path)`
- [`require_compatible`](../src/origami/portable/direction.py) `(profile, layers, width)`
- [`reverse`](../src/origami/portable/direction.py) `()`
- [`save`](../src/origami/portable/direction.py) `(path)`
