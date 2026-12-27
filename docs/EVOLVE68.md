# Evolve 6.8 · Relational Invariant Consolidation

**Can the answer stay right while the model changes how it gets there?** You can train a small, removable connection into the final transformer block, inspect the model's response and compare its behavior across up to eight lessons.

[Study and limitations](EVOLVE68_RESULTS.md) · [Runnable demo](../examples/consolidate68/demo.py) · [Reproduction](../examples/consolidate68/README.md)

### Start with one local model

Install from this checkout with `python -m pip install '.[apple]'` for MLX or `python -m pip install '.[hf]'` for PyTorch. Use a supported dense, full-attention decoder with a bias-free label head. The study used Qwen2.5-0.5B and SmolLM2-360M base checkpoints.

~~~sh
python examples/consolidate68/demo.py /path/to/model --backend mlx --save experiment.safetensors
~~~

The demo checks three miniature ticket-routing lessons. It reports regressions, rolls back to the original receiver, then tests the saved adapter without lesson history. A rejected course may leave no file.

### Teach your own lessons

Use two distinct, single-token labels. Every example pair is ordered by label. For example, if A means start or continue a service and B means end it, one pair might be `("Renew my plan", "Close my account")`. Use a trustworthy record to check each label and reject the alternative. Keep duplicates, related templates or documents out of the final audit when they would make the task trivial.

~~~python
from origami import InvariantConsolidator

def verify(text, label):
    return reference.get(text) == label

with InvariantConsolidator(path, backend="mlx") as learner:
    for course in lessons:
        result = learner.teach(course["pairs"], checks=course["checks"], verify=verify)
        print(result["action"], result["chosen"], result["projected"])

    print(learner.predict(["Please renew my subscription."], trace=True))
    audit = learner.audit(held_out, verify=verify)
    print(audit["complete"], audit["any_old_loss"])
    for row in audit["lessons"]:
        print(row["lost_later"], row["relative_change_on_stable"], row["cka"])

    if any(max(step) > 0 for step in audit["edits"]):
        learner.save_receiver("private.safetensors")
~~~

Supply `lessons` as an ordered list of dictionaries. Each contains 8–32 teaching pairs and 2–12 separate check pairs. Supply `held_out` as one list of new pairs per attempted lesson, up to 256 audit pairs in all. Provide an independent `reference` mapping for all three kinds of prompts. Each request has a 256-token limit including the decision suffix and a 2,048-character input limit. Keep a session private to one worker. Inference compares only the two specified next-token logits. A zero margin is an abstention.

### What changes inside the model?

Consider two identical requests at training stages three and eight. Early transformer states remain frozen. The new connection reads a pooled representation from the embedding layer, the middle and the input of the last block. It also reads the final prompt token at that site. The trainable vector converts these features into one bounded scalar. This moves the last prompt token along an axis derived from the difference of the two label rows and final normalization weights. The model's real last attention block, MLP, normalization and output head process the edited state.

For a feature row $x$, learned vector $w$, residual $h$, unit axis $u$ and cap $c$, the requested edit is

$$h'=h+0.98 c\lVert h\rVert_2\,\mathrm{clip}(x^T w,-1,1)u.$$

The cap defaults to 0.16. The code measures the realized change after the native precision cast. It rejects an oversized edit or fails closed. The frozen model's weights never change. Earlier blocks do not learn new features. The main artifact consists of one dense vector with $4D+1$ coefficients for hidden width $D$. It needs no example store or task router at prediction time.

**Read the scope literally.** This is a supervised binary decision adapter. A linear score drives a real internal intervention. On supported models you can measure whether the final block helps beyond simply using the sign of that score. A large effect from reversing the edit does not prove better reasoning. The model can be steered to the wrong answer too.

### Fit the change by working backward

1. Measure the true A-minus-B logit at control values −0.4, 0 and +0.4 on the teaching data. Use the local slope on the side toward zero to estimate a crossing, clipped to ±0.4. Nonmonotone or nearly flat traces use zero offset. A clipped estimate can be an extrapolation.
2. The default `mode="joint"` fits all teaching examples seen so far by dual ridge regression with target crossing plus 0.58 times the signed label. The individual marks A and B form an opposed pair. The joint fit uses their labels independently. Each lesson updates the same shared adapter.
3. Revisit previously correct check prompts. A proposed coefficient change produces a predicted shift in the control for each one. For `anchor="cone"`, let the shift increase confidence or spend at most 55% of the observed margin at the larger of the two measured local slopes. Pin invalid or saturated coordinates. For `anchor="pin"`, request zero shift on all those prompts. Project back to coefficients with a small regularized linear solve.
4. If $X$ contains the protected feature rows, $d$ is the proposed weight change and $v$ is the desired shift after clipping, the adjusted change is

$$d'=d+X^T(XX^T+10^{-7}I)^{-1}(v-Xd).$$

   This is a regularized correction to a particular vector of requested shifts. It does not solve an exact nonlinear safety constraint. Input dependence, other prompts and numerical precision can all defeat the approximation.
5. Reread the final transformer block with 100%, 50% and 20% of the adjusted update. The default strict guard requires a net gain on the new checks and no loss among all old correct checks. Rank eligible proposals by total correct, complete pairs, new gain and clipped mean signed margin. Keep the first exact tie. Otherwise return `preserve`.

**Check prompts become training constraints in later lessons.** They cannot certify retention. Rejected lessons still contribute their verified evidence and checks to the next attempt. Roll back the attempt to remove both. The independent audit is never used by the optimizer. Do not select a policy based on that audit and then treat the score as independent.

### Inspect or change the policy

| Setting | Use |
| --- | --- |
| `mode="joint"` | Calibrated refit on all teaching records |
| `mode="elastic"` | Start at the last vector and iteratively refit with one-sided limits on old targets |
| `mode="rigid"` | Penalize movement of old fitted controls while teaching the next skill |
| `mode="replay"` or `"plain"` | Drop crossing estimation from joint or elastic targets |
| `mode="new"` | Fit just the current teaching set before applying old-check protection |
| `anchor="cone"`, `"pin"`, `"none"` | Permit limited motion, target no motion or skip the correction |
| `guard="strict"`, `"pairs"`, `"off"` | Protect old individual answers, protect only complete opposing pairs or select even if performance falls |
| `numeric=(center, scale)` | Optional explicit input features. Add 2,048 hashed word indicators and their products with one standardized number, clipped to ±4. No contribution when no unique number is found. No rule thresholds or task IDs are supplied. |
| `ridge`, `cap` | Regularization from 0.000001 to 10 and relative edit limit from 0.01 to 0.25 |

The experimental numeric path assumes simple decimal notation and case-folded words. It can conflate units, punctuation and hash collisions. Use a parser for exact calculations. Choose numeric scaling on public domain knowledge or training data. A different feature map requires a new adapter.

### Inspect what survived

`audit` returns every version's actual margins, requested controls, realized edit sizes, correct individuals and complete pairs. `reverse` is the final receiver with the sign of its control flipped. The sign of the control itself gives a cheap direct classifier for comparison. Per-lesson rows list zero-based lost question indices in flattened pair order, including temporary losses.

`relative_change_on_stable` measures the mean final normalized hidden-vector displacement divided by its original norm for questions right after their lesson and at the end. An intermediate loss can still have occurred. `cka` measures centered linear kernel alignment between the two sets of final hidden states. High alignment can coexist with a changed decision. Both values are descriptive, and unavailable values are returned as `None`.

### Save and restore

~~~python
with InvariantConsolidator(path, backend="mlx") as fresh:
    fresh.load_receiver("private.safetensors")
    print(fresh.predict(requests))
    print(fresh.predict(requests, version=0))
~~~

The new receiver must have the same model, backend, label order, cap and numeric setting. A loaded receiver is inference-only. Use `rollback()` in the training session to remove the latest attempt, including a veto. Use a new path for each save. The digest detects inconsistent content and does not authenticate its author. Keep model parameters, logs and private training data local. Loading a file carries no certification of independent performance.

### Cost and portability

MLX caches frozen prefix activations for earlier checks while the session is open. The HF reference uses hooks for a single native call and removes them in a finally block, repeating the full forward pass when needed. It is slower. The training bank grows up to the eight-lesson limit. Each report records validation calls, timings and padded prefix and final-block positions. These counts describe layer work and cannot be added as if all passes cost the same. Expect small numerical differences with different batch shapes. Verify the inference batch size used in your application.
