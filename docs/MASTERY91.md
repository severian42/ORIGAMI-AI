# Evolve 9.1 · Relational Mastery Verification

[**10.0.0 application walkthrough**](READINESS.md) · Installed workshop, all runtime settings, gate counts, required skills, external scoring, transfer and single-request replay. Existing 9.1.0 records can be verified and served. Start new training in a fresh directory.

A preference assistant must respect the latest request. Switching the order of two records should leave its decision alone. Changing which record is current should reverse it. A single accuracy score can hide both failures.

Evolve asks two separate questions. **Should this skill be available?** Use the runtime gate and replay. **Is the learner getting better at acquiring subsequent skills?** Use separate, matched courses and new questions. Passing one decision cannot automatically pass the other.

[Local assistant and full study](../examples/mastery91/README.md) · [Measured results](MASTERY91_RESULTS.md) · [Core runtime](RUNTIME.md) · [Signatures](SYMBOLS.md)

The earlier `origami.evolve.MasteryGate` for the reciprocal curriculum retains its original behavior. Import `RelationalMasteryGate` from `origami` for the course checks below.

## First run

Install the matching package in a fresh environment. Set `MODEL` to a supported local checkpoint and keep all run records private. The CLI example works directly from PyPI.

```bash
python -m pip install 'origami-local[apple]==11.4.1'  # or 'origami-local[hf]==11.4.1' for PyTorch
LAB=$(mktemp -d)
origami runtime init "$LAB/course.json" --mastery
origami runtime inspect "$LAB/course.json" --model "$MODEL" --history mastery --mastery
origami runtime train "$LAB/course.json" --model "$MODEL" --run "$LAB/run" --history mastery --mastery
origami runtime verify "$LAB/course.json" --run "$LAB/run"
origami runtime recheck "$LAB/course.json" --run "$LAB/run" --model "$MODEL"
origami runtime dashboard --run "$LAB/run" --out "$LAB/report.html"
```

Set `MODEL` to a local checkpoint first. The two-skill starter exercises the interface. It shares templates across splits and cannot establish generalization. Inspect its prompts before adapting it. Training returns 2 if there are no active routes. Read the dashboard even if none passed. `verify` recomputes decisions offline. `recheck` actually runs the approved routes again. Use `status` for partial courses. Resume training with identical arguments and the unmodified course.

## Four tests for one relationship

A family has twelve separately answered prompts. The model receives no reference answer, group ID or neighboring response. The scorer receives all twelve. Here is one family for a receipts skill.

```python
from origami import RelationalMasteryGate

gate = RelationalMasteryGate()  # all families must pass
rows = gate.family(
    "receipt-a",
    answers=("yes", "no"),
    anchor=("Send receipts.", "Skip receipts."),
    wording=("Deliver a receipt.", "Withhold the receipt."),
    irrelevant=("Send receipts. Theme blue.", "Skip receipts. Theme blue."),
    obsolete=("Current send. Old send.", "Current skip. Old skip."),
    select_left=("Current send. Old skip.", "Current skip. Old send."),
    select_right=("Old send. Current skip.", "Old skip. Current send."),
)
# A simulated shortcut follows the first action every time.
report = gate.evaluate(rows, ["yes", "no"] * 6)
assert report["counts"]["composition"] == 0 and not report["passed"]
```

| Check | What must hold for a family |
| --- | --- |
| Wording | Both anchor decisions and both paraphrases are correct. |
| Reversal | The anchor pair changes answers in the correct direction. Guessing opposite answers earns no credit. |
| Irrelevant or superseded information | The anchor, distractor, agreeing records and both conflicting record pairs all stay correct. |
| Composition | Both decisions are correct with the current record first and with it last. This checks applying an earlier priority rule to the new intent. |

The four indicators overlap. A family passes only at 12/12. The last pair keeps action order fixed and switches authority, so its reference answers are reversed automatically. For a missing route, pass twelve `None` values. Missing and incorrect answers both fail their families. A blank or malformed generated string counts as an error.

Supply one or more whole families in `test` for each skill in a [compiled course](RUNTIME.md). Choose disjoint scenarios and group IDs, use the exact verifier and name exactly one earlier skill in `depends` for each skill after the foundation. The foundation itself tests the priority rule in isolation. You own the truth of every label, the relevance of the transformation and the earlier skill it should require. Structural validation alone cannot certify these semantics or prove which internal circuit produced an answer.

```python
from origami import EvolveJob, LearningRuntime, RelationalMasteryGate

course = EvolveJob.from_json("course.json")
runtime = LearningRuntime(
    "path/to/local/model", directory="private-run",
    history="mastery", mastery=RelationalMasteryGate(minimum=1.0),
)
runtime.inspect(course)
summary = runtime.learn(course)
runtime.verify(course)
print(runtime.recheck(course))
```

The gate adds requirements to existing accuracy, paired success, protected-skill and scope checks. For `N` families and threshold `p` in (0, 1], at least `ceil(p * N)` must pass. The study used `--mastery 0.5` and two qualification families. Freeze this choice before training. The panels used to choose later parents influence future lessons, so reserve an independent final audit.

## What changes while learning

| History | Native initialization | Rehearsal |
| --- | --- | --- |
| `reset` | Fresh | Uniform teaching pairs |
| `foundation` | First approved native prerequisite if the first lesson qualifies | Uniform |
| `weights` | Latest approved native state, else fresh | Uniform |
| `mastery` | Same as weights | Three times the sampling mass for one weak view |

For `mastery`, supply the same six-pair order in `dev` and `teach`. Each teaching pair may swap its two members. The runtime averages the previous lessons’ native development error rates for each of the six views, giving each lesson equal weight, including rejected lessons. It emphasizes the first maximum when scores differ. With no history or all six tied it samples uniformly. Verified practice has its own bounded allocation. Earlier test answers never select a rehearsal view. The matched study used no extra diagnostic probes.

The base stays frozen. Prior active skills keep their own immutable revisions. Before recording each new lesson the runtime remounts every active skill and requires exactly the previously recorded qualification answers, including earlier errors. A replay mismatch aborts the append. Restore disabled routes before resuming an incomplete course. Keep one private directory per model, course and policy. Replaying all previous routes grows quadratically with course length. The dashboard exposes the number of replays. New records also account for replay work separately. Strong isolation does not establish that one unconditionally active adapter retains every capability.

## Fifth check · Does experience make later learning better?

Use `LearningOutcome.measure` on independently answered families for every **post-foundation** lesson. Supply paired Boolean flags for development correctness immediately before and after training, the actual learning history and an identical budget description in both arms. A newly acquired pair had at least one wrong answer before training and both correct afterwards. A pair already known at the start cannot earn acquisition credit. This metric depends on initial headroom. Report the starting and final levels too.

```python
from origami import verify_compounding

decision = verify_compounding(adaptive_rows, foundation_rows, require_emphasis=True)
print(decision["points"], decision["interval"], decision["checks"])
```

See [the full measurement code](../examples/mastery91/results.py) for constructing these lists directly from recorded answers. Use consecutive stages starting at 1. Match model, order, stage, task, family panel, development size and budget. Use the same set of unique skills in every course and at least four scored stages in two equal windows after warmup. The CLI accepts JSON arrays of the dataclass fields. Exit 2 indicates a failed claim or invalid input. Only a valid comparison prints a JSON decision.

The default comparison sets aside two post-foundation stages. It requires at least five percentage points more complete external families, a positive 95% paired skill bootstrap lower bound, positive marginal gains for every model and order, growing advantage, no more wrong answers, retained routes and at least two later non-foundation transfers per course. It also requires more newly solved development pairs. `--require-emphasis` requires actual adaptation in each scored course. To attribute an effect to adaptive scheduling, compare against uniform weight inheritance as well. The bootstrap resamples whole skill IDs 10,000 times with seed 9101. Shared templates and linked histories can still correlate tasks. Small studies are exploratory.

The generic comparison trusts measured inputs, including retention, panel provenance and actual compute. It cannot detect fabricated results or semantic duplicates. Run the supplied independent replay before making any claim. No comparison activates a route or authorizes an external action.
