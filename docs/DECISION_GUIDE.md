# Decision-guided recursive learning

Already have a set of confirmed corrections? [Predict their effect before training](PREDICTIVE_LEARNING.md). This page covers the earlier decision of which cases deserve verification.

**Give your model a second opinion and a short list of homework.** Suppose you have time to check eight movie reviews. Which eight should become tomorrow's lessons?

Evolve asks the student about each review twice with the letter meanings swapped. A reviewer model such as D1 reads the review independently. When the two models disagree, the example becomes a candidate for a trusted check. One confirmed sentiment gives you two labeled prompts.

| Same sentence | A means | B means | Student picks | Confirmed answer |
|---|---|---|---|---|
| "The finale almost made up for the rest. Almost." | Negative | Positive | B | A |
| Same text, reversed choices | Positive | Negative | A | B |

Here the student consistently got the meaning wrong. A search loop that only retains correct generations may have nothing to practice. The guide can supply both corrections even when the student never generated them.

~~~text
    Student reads both orders      Independent D1 score
                   \                /
                    Rank unreviewed pairs
                              |
                   Spend a fixed review budget
                              |
               Trusted answer or defer this case
                              |
                 Verify both answers together
                              |
              Rehearse confirmed pairs and guard skills
                              |
        Validate and keep or undo this round, then rank again
                              |
             Final disjoint audit gates adapter export
~~~

## Try it locally

The [example](../examples/v22/guided.py) uses invented movie reviews with human-readable labels. It doesn't download anything. From the repository root, check its inputs with the base package.

~~~sh
python -m pip install .
python examples/v22/guided.py
~~~

For native Apple training, point the example at existing local folders. Use a new output directory per run. The first command installs the MLX dependencies. The last two lines compare D1 against the student's own uncertainty on the same lesson.

~~~sh
python -m pip install ".[apple]"
python examples/v22/guided.py --family smol --model "$STUDENT" --d1 "$D1" --budget 4 --out runs/d1
python examples/v22/guided.py --family smol --model "$STUDENT" --baseline uncertainty --budget 4 --out runs/self
~~~

Use `--family smol` for dense SmolLM3-3B or `--family lfm` for the LFM3-Omni-2B MLX text tower. Set `D1` to the directory for [LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M). The example uses a fixed 8 GB student weight limit. Plan extra space for activations, training and the scorer. Every run writes an aggregate report. Only a passing run writes `skill.safetensors`. A veto is a valid result, including when the student already solves the task. Never serve a rejected branch.

## Bring your own examples

Add `--data reviews.jsonl`. One line per independent example, with `A` for negative and `B` for positive in the first ordering.

~~~json
{"id":"film-17","split":"practice","text":"The ending left me cold.","label":"A"}
~~~

Include **all five** splits. Use `seed` for trusted teaching examples, `calibration` for at least six separate references, `practice` for the candidate pool, `validation` for selecting rounds and `test` for a single final audit. The example simulates a review service by looking up an existing answer key only for selected pairs. It never sends the labels to D1. It checks normalized text and prompt overlap. You still need to separate related reviews, source documents and paraphrases across splits. Replace the built-in arithmetic and copying protection examples with skills your application actually needs.

## Python integration

`DecisionGuide` is shared by PyTorch and MLX students. Only the optional `D1Scorer` requires Apple MLX. You can score on one machine and provide a local mapping on another. Keep it private. Bind scores to the exact question, option order, checkpoint and text. A changed prompt needs a fresh score.

~~~python
from origami import DecisionGuide, Evolve, EvolveConfig
from origami.evolve.d1 import D1Scorer

def train(model, d1_folder, job, tests, states, review, verify, backend="mlx"):
    scorer = D1Scorer(d1_folder)
    scores = scorer.score_pairs(
        states, "What is the sentiment of this movie review?",
        {"A": "Negative", "B": "Positive"},
    )
    del scorer
    guide = DecisionGuide(review=review, scores=scores, budget=8)
    cfg = EvolveConfig(
        candidates=0, rehearsal="paired", scoped=True, step_projection=True,
        rounds=2, steps=12, tokens=5, stop="eos", counterfactual=0.2,
    )
    with Evolve(model, backend=backend, config=cfg, max_weight_gb=8) as student:
        student.preflight(**job, tests=tests, guide=guide)
        student.fit(**job, verify=verify, guide=guide)
        return student.audit(tests)
~~~

The example file defines `make_lesson` and shows the export path. The function above returns metrics only.

- `job` contains `questions`, aligned `discovery_pairs`, `lessons`, `anchors`, `calibration` and `validation`. Each nonempty pair ID appears twice. The first occurrence uses the scorer's option order. The second reverses the meanings. Both prompts must concern the same fact. The library cannot infer that a swap is valid.
- `states` maps each practice pair ID to plain text. `score_pairs` returns probability of the first option keyed by ID. The native reader supports short text-only choice questions and rejects inputs beyond its 1,024-token limit, long questions and oversized options. It loads local tokenizer and safetensors files without importing checkpoint Python. It does not support audio or images.
- `review(pair_id)` returns the trusted label in first order or `None` to defer. Deferred cases spend a slot. A pair is offered at most once per fit. Each round scores all remaining pairs under the currently retained adapter. A model vote alone is insufficient evidence for training.
- `verify(prompt, completion)` must return a strict Python `True` on every seed and both derived answers. A contradictory check aborts fitting and restores the starting weights. Use an independent test, adjudicated label or audited source. The framework cannot authenticate your reviewer.
- `choices=("A", "B")` must be two distinct single-token completions. The guide uses two conditional token scores per prompt. Greedy generation with a stop requirement determines the actual audit. Guide scores omit the probability of all other tokens.
- Use `candidates=0`, `rehearsal="paired"` or `"adaptive"`, no scaffold and no selective routing. Keep paired seeds for replay. A verified pair can be replayed even if an earlier update rolled back. The decision path bypasses the generative search filters. Ordinary validation, protected-answer checks, drift limits and export gates still apply.

## What to measure

`strategy="opposition"` uses D1's estimate of how many student choices are wrong. If D1 assigns probability `p` to A in the first order, the estimated error for a student A is `1-p` in the first order and `p` in the second. Average the two risks. A student that always emits the same letter gets 0.5. This is a priority heuristic, not a calibrated error guarantee.

For a baseline, omit `scores` and choose `"uncertainty"`, `"inconsistency"` or `"random"`. Uncertainty ranks by one minus the absolute difference between the two student probabilities for A. Inconsistency prioritizes returning the same letter after the swap. Seeded shuffling breaks ties. All strategies perform the same student probes. D1 takes additional compute. `scorer.work` exposes its sequence, token, padded-token and execution-time counters. Charge checkpoint loading and external verification separately.

Read `report["rounds"][i]["review"]`. Compare `wrong_choices` and `corrected_pairs` with held-out `audit.target.correct` and `audit.target.both`. The former count errors identified during review. They say nothing about which corrections survived training. Check individual losses and the forced-on control. For deployment, reopen a passing fold with [load_verified](API.md#deployment) and run new examples without D1. The learned update lives in the adapter. Removing it returns to the base model. A stable reload cannot prove that later training will preserve an earlier skill.
