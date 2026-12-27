# Evolve 7.1 · Learned Relational Operators

[Run the shipping example](../examples/operators71/README.md) · [Study and controls](EVOLVE71_RESULTS.md) · [How the attention route works](EVOLVE70.md)

**Is delivery to a customer's house a mistake?** That depends on whether the customer requested delivery or store pickup. A good system must change its answer in opposite directions for the very same event when the request changes.

In 7.0, each field voted independently for a candidate. In 7.1, an operator learns how a second field changes the interpretation of the first. It can produce a vector representing the expected outcome **before it sees a roster of possible answers**. The operator lives outside the frozen weights. You can use the vector directly or let the model read it inside its own attention layers.

For a known shipping rule with clean fields, use a deterministic checker. The shipping example is deliberately easy to verify. This tool is useful for learning a mapping from historical text when the right interpretation depends on context.

## Start with a runnable case

~~~sh
python -m pip install '.[apple]'
python examples/operators71/demo.py /path/to/model --backend mlx --save ./shipping-example
~~~

The directory must be new. For PyTorch install `.[hf]` and pass `--backend hf`. Use a local dense Qwen2.5-0.5B or SmolLM2-360M base checkpoint. Other models are unverified.

### Bring your own data

Prepare three collections of independently verified pairs, one each for requests, events and outcomes. Each pair is two different texts that should be related within that skill. Then supply verified triples from previous decisions. An example triple is `("Leave it for pickup", "Delivered to the door", "Wrong shipping method")`. Never use the model's own guesses as verification.

~~~python
from origami import LatentComposer, RelationalOperator

with LatentComposer(model_path, backend="mlx") as model:
    for field in ("request", "event", "outcome"):
        model.fit(field, pairs[field], verify=verify_pair[field])

    op = RelationalOperator(model, "request", "event", "outcome")
    fit = op.fit(triples, verify=verify_triple, rank=3, refine=3)
    print(fit["rank"], fit["bytes"])

    request = "Please leave the package in the shop."
    event = "A courier delivered it to the house."
    vector = op.predict(request, event)  # no candidates involved

    records = {" Alice": "Instructions followed", " Bob": "Wrong delivery method"}
    print(op.match(request, event, records))
    if model.calibrate()["action"] == "ready":
        print(op.compose(request, event, records))
    op.save("policy.safetensors")
    for name in model.skills:
        model.save_skill(name, name + ".safetensors")
~~~

Supply your local path, pairs, triples and verification functions. The [example](../examples/operators71/demo.py) includes a complete fixture. A pair verifier receives two texts. A triple verifier receives all three texts in order. Each must return the Python value `True`. A verifier can look up an independently reviewed decision or execute a reliable rule. It is the caller's responsibility to ensure the evidence is trustworthy.

### What to do with the result

| Method | Use | Boundary |
| --- | --- | --- |
| `predict(left, right)` | Inspect the predicted outcome vector or compare it under a change of context. | The coordinates only have meaning within the bound outcome map. |
| `match(left, right, records)` | Choose among descriptions by cosine similarity. This is the cheaper default for routing. | Supports multi-token names. The gap is a difference in cosine scores. |
| `compose(left, right, records)` | Test whether the actual decoder can use the prediction. | Requires calibration and single-token output keys, including any leading spaces. The gap is in logits. |

Inspect `action` before using `answer`. Both paths can abstain for duplicate outcomes, an undefined direction or insufficient separation. The decoder can also abstain before calibration or when a token outside the roster wins. Calibration tests copy behavior on synthetic cases. A calibrated receiver may still get real examples wrong. A gap is not a probability. Set `min_gap` per route on separate validation examples, include requests with no good match, and preserve the original behavior if the guard fails. A high score can still be wrong.

**Reopen** by loading the three maps with `model.load_skill(name, path)`, constructing the operator with the same ordered skill references, then calling `op.load(path)`. Recalibrate the live decoder. Use trusted local files only. Content hashes detect mismatches, without proving provenance. Saving requires a new file. A rejected fit or incompatible checkpoint leaves the active operator intact. Removing or changing a referenced map prevents reuse until the matching map is restored. The operator remains opt-in, with no changes to base weights, default chat, or automatic promotion to a deployed skill.

## Inside the operator

1. **Measure.** Pool three frozen hidden depths and project through each [separately learned skill](EVOLVE70.md). The three resulting unit vectors are input, context and desired outcome. The outcome skill has its own basis.
2. **Learn which products carry the answer.** Center and regularize the two input covariances using training data alone. Let the whitened training inputs be A and B and the standardized outcomes be C. Compute the response-weighted tensor
   ~~~math
   T_{ijk}=n^{-1}\sum_s A_{si}B_{sj}C_{sk}.
   ~~~
   The leading left singular directions of the first two unfoldings give one basis per input. Each optional refinement step projects the other input onto its current basis and recomputes the first, then reverses roles. Rank is bounded by supported directions. This implements response-guided basis discovery. No finite-sample theorem for independent signs applies to these dependent language grids.
3. **Reconstruct.** Keep the original centered main effects and all products of the two compressed views. Scale each block by its total training standard deviation. Fit ridge regression with an unpenalized intercept to reconstruct the raw outcome vector. For two references to the *same* skill only, `aligned=True` adds coordinate-wise products, absolute differences and a centered dot product. These are conventional pair features. There is no supplied policy table or class decoder at prediction time.
4. **Read.** Direct matching uses the output vector and the encoded candidate descriptions. In the native route the normalized prediction becomes a query and the descriptions become keys. ORIGAMI compensates for rotary phase and temporarily changes the projections at calibrated layers. The frozen values, attention computation, downstream layers and vocabulary head produce the token. There is no external winner or restricted output vocabulary. This uses multiple encoding passes plus a final decoder pass. No gradients enter the base model.

### Limits and costs

Each skill accepts 8–256 verified pairs. Each operator accepts 8–4,096 distinct text triples. Repeated inputs under different contexts are intentional. Conflicting labels must be resolved or deliberately modeled by the caller. The maximum text length is 192 tokens or the smaller supported context bound. Use two to eight named records and an open composer with rank at most 64. Operator rank defaults to three and must fit the skill width, with a maximum of 32. `shrink` regularizes whitening relative to the largest eigenvalue. `ridge` regularizes the final readout relative to average feature energy. `refine` defaults to zero and supports up to six alternating steps. Development selected three on the reported tasks. Operator weights scale with the product of the retained ranks times outcome width. The public API serializes access to a live composer. Avoid sharing a model with other concurrent inference code.

This is a supervised, removable component of Evolve. It needs verified joint experience, unlike the independent composition experiment in 7.0. It does not discover the task, field boundaries or verifier. Run your own preservation and regression checks before routing user traffic.
