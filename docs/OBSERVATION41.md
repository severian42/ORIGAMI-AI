# Evolve 4.1 · Autonomous Observation Discovery

**Which readings should we combine, and what should we try next?** A device has five blinking lights. Its blue and green indicators each look random. Compare them at the same moment and whether they agree tells you something stable. Give ORIGAMI the ability to run experiments and it can search for that relationship, reconstruct the device's behavior and decide what to measure to answer a particular question.

[Runnable buffer example](../examples/observation41/README.md) · [Experimental results](OBSERVATION41_RESULTS.md) · [Source](../src/origami/evolve/observations.py)

## Try it with a repeatable fixture

~~~python
from random import Random
from origami.evolve import discover_observations

rng = Random(4)

def observe(steps, requested):
    offset = rng.randrange(2)
    phase = int(len(steps) % 4 < 2)
    row = {"blue": offset, "green": offset ^ phase, "red": rng.randrange(2)}
    return {name: row[name] for name in requested}

model = discover_observations(
    ["advance", "tick"],
    {"blue": 1, "green": 1, "red": 2},
    observe,
    target=lambda steps: len(steps) % 2,
    budget=7200,
)
print(model.explain())
if model.accepted:
    print(model.selected)
    print(model.operations())
    print(model.predict(["tick", "advance"], trace=True))
    unknown = ("tick",) * 3
    result = model.diagnose(
        lambda steps, names: observe(unknown + steps, names),
        budget=32,
    )
    print(result["answer"], result["trace"])
~~~

The first two positions look identical. One tick later their readings diverge. This is why the program needs memory even after it finds the useful lights. The example gives the simulator a hidden starting prefix during diagnosis. The model receives only the readings from its own experiments.

### Choose the right workflow

| Question | Method |
|---|---|
| I have a single numerical or binary endpoint | Use [4.0 system identification](IDENTIFICATION40.md). |
| Which combinations of bits form reproducible observations? | Run `discover_observations` without `target`. The answer is a tuple of learned bits, up to relabeling. |
| How do those observations relate to my task? | Supply a trustworthy `target(steps)` returning a deterministic bit. The learner constructs the state table before asking for task labels. |
| Given a sequence from reset, what happens? | `model.predict(steps, trace=True)` executes locally without further access. |
| The starting condition is unknown, but I can restore it | `model.diagnose(observe, budget=64)` selects follow-up experiments. Every call must restore the same unknown start. |
| Do alternate paths contradict the program? | `model.audit(target, budget=20000, depth=2)` checks fresh paths. Inspect `passed`, `reason` and `witness` before relying on the result. |

**Operate only on restorable test fixtures.** Repeating an observation can include executing a command sequence. Use isolated copies if a command changes state. Keep the cost calculation deterministic and free of side effects. Implement timeouts and authorization in your own callback. Reports contain measured data.

## Contract

`discover_observations(symbols, sensors, observe, *, target=None, budget=7200, target_cost=64, cost=None, max_order=3, max_states=20, horizon=64, seed=41)` requires NumPy and no model weights.

- `symbols` is a list or tuple of 2–6 distinct command names. `sensors` maps 1–12 sensor names to positive integer fees. Names must be trimmed strings of 1–256 characters.
- `observe(steps, requested)` receives two tuples. Return a mapping with exactly the requested keys and binary values. A call is **one synchronized sample** from a common system reset and a new draw of measurement noise. Asking for a subset must preserve its joint law.
- Every call costs `cost(steps)`, default 1, plus the sum of requested fees or `target_cost` for a trusted answer. Each price is an integer from 1 to 1,000,000. Each operation has its own 1–100,000 unit cap. Price estimates may be requested without an observation. Budget exhaustion declines a result. Callback exceptions and invalid inputs raise errors.
- `max_order` is 1–3 sensors per Boolean rule. Several rules can together use more ports. `max_states` is 2–48. `horizon` is 32–256. `seed` is an unsigned 32-bit integer. The budget does not limit callback latency or host resources.
- `model.accepted` gates use. `report` contains a copy of the rules, state refinements, measurements, fees, selected task plan and checks. The records use zero-based positions in `symbols` and `sensors`. `verify()` checks the in-memory digest. It provides no authentication or guarantee of correctness.
- `signature(readings)` decodes one simultaneous sample from the selected ports. `predict` returns `answer`, `signature` and optionally `states`. `predict_many` returns up to 4,096 answers. Rejection or a prediction beyond the horizon returns `None` for the answer. Unknown symbols and sequences longer than 256 raise errors.
- Diagnosis and audit require an accepted task model. Supply the same `cost` callback to these separate operations when using custom reset fees. Check the returned receipt for actual spend. A diagnosis can abstain. A failed audit leaves the original object unchanged. The caller must decide whether to keep using it.

## How discovery works

**1. Measure repeatability before seeing the answer.** Survey all ports simultaneously three times on each of 44 histories and 24 further screening histories. At eight ports with total fee 10 and unit reset cost, this alone costs 2,244 units. The initial survey assumes access to every sensor. Later experiments narrow the panel.

**2. Search for joint information.** Enumerate Boolean rules on up to three inputs, keeping one representative per complement and discarding unused arguments. This leaves 1, 5 and 109 possible partitions per singleton, pair and triple. Table index `sum(bit[j] * 2**j)` follows the order of `indices` in each rule.

For a proposed bit let `pᵢ` be its average on the `R` repeats of history `i`. Estimate its disagreement on two distinct repeats by averaging `2R pᵢ(1−pᵢ)/(R−1)`. Compare with average disagreement `pᵢ(1−pⱼ) + (1−pᵢ)pⱼ` across distinct histories. A useful distinction changes across histories while staying reproducible within each. A fair noise bit and a constant bit each have zero expected gap under the corresponding ideal assumptions. This score is a screening heuristic on the sampled histories.

Require the gap and stability checks on both groups. Merge empirically identical partitions and greedily add up to five complementary rules that split still-confusable histories. Favor repeatability and cheaper new ports. [Thresholds and implementation](../src/origami/evolve/observation_rules.py). The second group participates in selection. It is not the final test.

**3. Reconstruct predictive states.** Cache signatures. For observed within-history disagreement of zero use a vote margin of one. Otherwise use three below 0.095 and five above or at it. Stop without an answer after 19 inconclusive samples. Model states are profiles of responses to diagnostic continuations. If an observed history contradicts the current model, substitute representative histories to find a separating continuation and refine the table. A successful fit reproduces the cached histories.

**4. Attach the task.** When a target is supplied, spend one answer per learned state representative. Verify against 24 distinct fresh histories, including four at the horizon. Require both signature diversity and exact agreement, plus both task outcomes and exact task answers when applicable. Rare distinctions can still be missed.

**5. Plan the next observation.** Predict the possible replies to each short experiment from every candidate state. Choose single rules or the full selected panel for continuations up to length two and the learned separators. Keep the cheapest experiment for each partition. For at most ten states, dynamic programming minimizes mean one-snapshot spend over this menu assuming a uniform prior. Larger machines use greedy task information gain per cost. Stop when all remaining states imply the same answer. The estimate excludes extra noise votes. The actual meter charges all repeats. See [planner](../src/origami/evolve/observation_plan.py).

**6. Check alternate paths when mistakes matter.** The optional audit tries paths to learned states, every command extension from length one through `depth` (1–3), and diagnostic suffixes. It skips task queries already paid for and paths beyond the horizon. Only completing the resulting nonempty set without contradiction passes. This finite test can be expensive. Use a separate independent evaluator where possible.

## Limits

The sensor selection stage optimizes observable distinctions before task labels are available. A stable distractor can consume capacity. The task-specific part is the subsequent readout and diagnostic plan. There is no general guarantee for correlated noise, hidden drift, irreversible live experiments, continuous readings, larger interactions or entirely unobservable goals. This experimental component is independent of LoRA training and does not establish an improvement in language model reasoning.
