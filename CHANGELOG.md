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
