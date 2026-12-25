# Evolve 4.0 · Learning an executable model from experiments

**What needs to be remembered to predict the next answer?** Imagine a control panel with three buttons and one indicator. Two sequences leave the light off. Pressing the same button after each turns just one light on. The histories must be kept separate, even though the current reading is identical. ORIGAMI looks for follow-up experiments like that and uses the distinctions to build a program.

[Run the examples](../examples/identification40/README.md) · [Read the evidence](IDENTIFICATION40_RESULTS.md) · [Implementation](../src/origami/evolve/identification.py)

## Give it a way to ask questions

~~~python
from fnmatch import fnmatchcase
from origami.evolve import identify_system

def observe(steps):
    return int(fnmatchcase("".join(steps), "*u?v"))

def price(steps):
    return 1 + len(steps) // 5 + int("v" in steps)

model = identify_system(["u", "v", "w"], observe,
                        budget=2400, cost=price, seed=421)
print(model.explain())
if model.accepted:
    print(model.operations())
    print(model.predict(["u", "w", "v"], trace=True))
else:
    print(model.report["reasons"])
~~~

Here the endpoint happens to be a Python pattern matcher. Only the callback sees the pattern. Try the empty sequence and `["u"]`. Both return 0. Append `["w", "v"]` to each. Now only the second returns 1. That suffix reveals a distinction the immediate light hides. Our [local run](../examples/identification40/local.py) recovered six predictive states. The learned program can answer further queries locally without invoking the matcher.

Use a resettable simulator, test fixture or read-only replay service. **The learner actively tries commands, including repeated commands in unfamiliar orders.** Never attach it to live actions with side effects. Wrap timeouts and authorization in your callback. The budget limits observation spend, leaving CPU, memory, price calculations and callback duration to the host. Keep reports private if command names or values are sensitive.

## Interface and guarantees

| Argument | Meaning |
|---|---|
| `symbols` | List or tuple of 2–6 unique command strings, each trimmed, 1–256 characters. |
| `observe` | Called with a tuple of names, including the empty tuple. Start from the same initial condition each time. Return one finite real number of magnitude at most a million. |
| `budget=2400`, `cost=None` | Cap of 1–20,000 units. Default one per call. A deterministic price function returns an integer from 1 to a million. Estimates can be requested without running the experiment. Every observation, repeat and verification is charged. |
| `objective="auto"` | If all 60 pilot readings are zero or one, use binary prediction, otherwise value prediction. Choose `"value"` explicitly when short prefixes may conceal a continuous reading. `"binary"` requires bits. |
| `max_states=20`, `horizon=64` | Finite state cap 2–48. Requested prediction length 32–256, with paid checks up to that length. A short horizon does not constrain all discovery probes. |
| `seed=40`, `expand=False` | Unsigned 32-bit sampling seed. Set `expand=True` to try scalar response curves alongside the numerical models. Experimental. |

A `SystemModel` exposes `accepted`, `symbols`, `explain()`, `operations()` and a copy of `report`. The report records observations with zero-based command indices, prices, selection losses, fitted parameters on acceptance, checks and refusal reasons. `verify()` checks internal consistency against an in-memory digest. It cannot certify that the source is honest or the rule correct. Use the learner's return value, never an untrusted record as a constructor.

`predict(steps, trace=True)` returns `answer` and `states`. These are the model's own coordinates. `predict_many(rows)` returns answers for up to 4,096 sequences. Expect `None` for rejected fits, out-of-horizon queries or unstable outputs. Unknown commands, invalid settings, malformed observations and sequences longer than 256 raise errors. Callback exceptions propagate. Use the original service or ask for evidence on abstention.

## How the program is inferred

1. **Estimate repeatability.** Measure twelve short sequences five times each. Estimate a symmetric bit-flip rate from pair disagreement, or a pooled within-sequence standard deviation. For noisy bits, repeated votes update approximate odds under independent flips with a conservative minimum assumed error of 14%. Stop at nominal confidence 0.9995 or after 21 observations with a majority. Some challenge screens use one reading. Numeric discovery averages repeats when noise is detected. These are heuristics for stationary measurement noise. Correlated errors, stochastic state transitions and drift need separate treatment.
2. **Build the relevant state.** For a history `p`, store a profile of readings `y(p + s)` for suffixes `s`. For bits, group equal profiles and induce a transition for each command. When a prediction fails, substitute representative prefixes to find a suffix that separates previously indistinguishable histories. Learn a new state only when the answers require it. Transitions can permute, merge or reset states. The reversible [3.9 grid solver](DYNAMICS39.md) also competes for binary systems with at most three commands.
3. **Learn continuous changes.** For numeric outputs use the current reading and each one-command continuation. Center and scale these profiles, try singular-vector projections up to rank six and selected original axes up to three. Fit a linear readout and one affine or degree-two map per command, including interactions and regularization. With three buttons there are at most four observed coordinates. Optional curves fit `y(p + a)` against `y(p)`, subdividing where a straight segment misses measured values. This assumes one observed value can summarize history.
4. **Spend observations deliberately.** Prefer low-cost diagnostic continuations and affordable blocks of related queries. Reserve capacity for selection and checking. Discovery normally stops by 69% of the budget, earlier for long horizons. Price ordering is a heuristic. Exhaustion can force abstention.
5. **Compare and verify.** Select on 32 separate sequences of length 8–16 by mistake rate or RMSE. Break ties after rounding to nine decimal places by a size proxy, then candidate order. Require success on 48 fresh checks including 16 longer probes, four exactly at the horizon, and 32 short checks of length 5–12. Do not use these checks for a second fit.

For a binary check with `n` examples and estimated flip rate `e`, allow error at most `min(0.30, e + 2√(e(1−e)/n))`. Both outcomes must appear and the program must beat the constant majority. With clean observations this requires no mistakes. For values, RMSE must be at most `max(1e−7, 1.6 × estimated noise SD, 0.12 × observed SD)` and below 55% of the observed SD, with SD above `1e−8`. Near-constant tasks may therefore be rejected. Always reserve a further independent test suited to your use case.

## Add commands without replacing earlier ones

~~~python
# The application must be able to execute the named operation.
trial = model.ground(["skip ahead two"], observe=simulator, budget=800)
print(trial.accepted, trial.report["spent"])
model = trial.model  # same parent if the batch was rejected
~~~

See [commands.py](../examples/identification40/commands.py) for two complete working examples. For an accepted finite or polynomial model, supply 1–12 new names per round, at most 64 total. Optional `cost` and `seed` have the same meaning as above. Each round has its own budget. Rejected spending stays on the trial receipt. The observer must understand both old and new commands.

For finite models the next-state hypotheses are split by how many possibilities a follow-up question can eliminate per unit cost. For values the learner estimates where a command lands in the existing coordinates. It can add a quadratic transformation to an affine model by extending earlier maps with zero coefficients. Each command faces 32 separate mixed checks. If even one fails, keep the parent. Accepted batches preserve previous coefficients or transition columns. A new command requiring extra hidden state may fail. Grid and response-curve models do not support this extension.

**The learned meaning comes from the effect of each supplied phrase.** The application segments and interprets language. No language model is trained or required. Composing different operations within a shared state representation works in the examples. Translation between unrelated systems or discovery of arbitrary equations remains open.

## Why the limit matters

Two systems can agree on every affordable query and differ on the next one. Even infinite access to this light cannot reveal a hidden variable that never affects it. A finite predictive state counts distinguishable futures. A numerical coordinate can mix many physical quantities. Treat the result as an executable hypothesis for a particular observation, reset condition, noise model and horizon. Change the receiver and the distinctions that matter may change.
