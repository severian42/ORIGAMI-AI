# The music in the bits

Can the receiver still hear the melody if we change the instrument? ORIGAMI now lets you ask that question of two internal directions, two models or two representations of the same attention keys.

These are **opt-in experimental tools in the source tree**. Get the [example files](START.md#scripts-and-notebooks). Install from PyPI with `python -m pip install origami-local` for NumPy experiments or `python -m pip install 'origami-local[hf]'` for local Transformers and PyTorch. The existing inference, training, compiler and workbench defaults stay the same. Do not install a second distribution that owns the same `origami` import.

| Question | Try from the repository root |
| --- | --- |
| Are the two views more useful together? | `python examples/geometry/diagnostics.py` |
| Can I transfer a feature between two frozen models? | `python examples/geometry/transfer.py check` |
| Can two small interventions do something neither can do alone? | `python examples/geometry/chord.py smollm2` |
| Can I constrain training drift? | `python examples/geometry/training.py` |

The first and last examples use invented data. Transfer needs cached SmolLM2 and Qwen2.5 checkpoints. The chord experiment accepts any [supported decoder](PORTABLE.md). Every example runs locally. Hidden states, codebooks and learned maps may reveal prompt information. Keep them private.

## Measure what the receiver can use

`session.states(texts, layer=..., pooled=False)` returns a copied matrix of final-position block outputs. The default is the middle measured layer. Pooled mode averages token-wise unit vectors. One prefill per distinct text, up to 256 texts and 16,384 tokens. Pass the same texts in the same order to both models. Different tokenizations and widths are allowed.

~~~python
import origami

with origami.from_pretrained("smollm2") as model:
    h = model.states(["The boat is red.", "The boat is blue."])
    print(h.shape)
~~~

**Two views and a scalar outcome.** Use [xray](../src/origami/xray.py) on aligned matrices `x`, `z` and a 1D target `y`. Group related rows by subject or source document. Supply a string group per row and explicit split labels. Use up to 2,048 fit rows and 8,192 total. This dense solve targets small experiments.

~~~python
report = origami.xray(x, z, y, groups=subjects, split=folds, rank=2)
print(report["selected"], report["gain"])
~~~

Use `fit`, `tune`, `test`. Each view is centered and scaled on fit rows. Compare additive ridge regression with a full product kernel and a projected interaction. Both joint models retain the main effects. The projected model uses the leading singular directions of the fit cross-moment weighted by the additive residual. Tuning selects the ridge penalties and model. Gain is the additive test MSE minus the selected test MSE. Negative values are possible. Keep a test set untouched through model selection. This diagnostic measures predictive usefulness in this family of models.

**Two models with a common reference.** [fit_bridge](../src/origami/bridge.py) maps source activations to a native model's space. Use aligned rows with split labels `fit`, `tune`, `confirm`. The optional fixed receiver is a matrix shaped `[native width, outputs]`. Omit it to score all native coordinates. A fourth evaluation set should stay outside this call.

~~~python
bridge = origami.fit_bridge(source, native, groups=subjects, split=folds,
                            receiver=readout)
estimate = bridge.transform(new_source)  # None means preserve or abstain
print(bridge.method, bridge.report)
~~~

Fit a scaled orthogonal alignment on the observed subspace and three ridge maps. Compare both absolute and group-centered response MSE against the native fit mean and, for equal widths, identity. Tuning minimizes the worse error ratio. Confirm only that choice. Both errors must improve by at least 5% by default on both panels. With singleton groups, contrasts are centered within the panel. Use repeated groups for within-subject changes.

An additional fit-only check compares normalized inner products of the two centered Gram matrices with 63 fixed-seed shuffles within groups. At most two shuffles can match or beat the pairing. This heuristic assumes exchangeable pairs under the null and can reject valid small panels. Acceptance is local to the supplied loss and data. The map produces vectors without injecting them into a model. [Worked transfer example](../examples/geometry/transfer.py)

## A chord inside one frozen model

[Session.chord](../src/origami/portable/chord.py) learns two directions from lists of paired texts. Pass probe and confirmation rows as triples of prompt, preferred token and rival token. Each continuation must add exactly one token. Keep all four sets of prompts separate. A tokenized duplicate crossing from learning into evaluation or between evaluation groups is rejected.

~~~python
plan = model.chord(pairs_a, pairs_b, checks, confirm=fresh_checks,
                   protected=keep_unchanged, step=0.2)
answer = model.generate(question, plan=plan, max_new_tokens=1)
print(plan.action, plan.reason, plan.reads, plan.trials)
~~~

The eight edits test both signs of each direction and all four combinations. For target margin M the mixed response is

~~~text
[M(+,+) - M(+,-) - M(-,+) + M(-,-)] / 4
~~~

This is a measured contrast at the supplied step. Joint vectors can have different lengths, so compare the actual strengths before attributing effects to interaction. The default goal requires every probe's preferred token to win, a new win and no lost wins. Both goals require nonnegative individual margin gains and mean gain of at least 0.1 by default. The optional margin goal permits the top token to stay wrong. Protected prompts must keep the same winner and stay within the Jensen–Shannon limit (default 0.02 bits).

The smallest eligible change wins, with ties resolved by worst gain and then coefficient order. Confirm that one action without retry. Exact clean-logit replay is required. The plan bypasses the edit for protected token sequences. Costs include learning, ten reads per probe and protected prompt, plus three per confirmation and protected prompt if a candidate qualifies. Future prompts have no general guarantee. [Try the deliberate wrong-answer control](../examples/geometry/chord.py)

## During dense training

[Training example](../examples/geometry/training.py) · [Source](../src/origami/anchoring.py)

Use a separate, caller-owned PyTorch model and clear its gradients first. These operations **change weights**. Keep your own checkpoint. They are independent of the frozen session and the existing LoRA trainer.

~~~python
plan = origami.auto_plan(net, top_k=1, max_anchor_bytes=256_000_000)
print(plan.names, plan.skipped, plan.anchor_bytes)
with plan.training(rate=0.05625, every=5, max_loss=1.25) as anchor:
    optimizer = torch.optim.AdamW(anchor.parameters, lr=2e-5)
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = net(**batch).loss
        loss.backward()
        optimizer.step()
        anchor.after_step(loss.item())
    print(anchor.measure())
~~~

The plan selects plain, unshared dense linear weights in the requested final blocks of one decoder stack. Supply `names=["block.proj.weight"]` instead for custom modules. Shared vocabulary weights, adapter paths and embeddings are excluded. The scope restores trainability and clears gradients on exit. The byte estimate covers only the snapshot, excluding activations, temporaries and optimizer state. The plan neither changes dtype nor guesses an optimal learning rate. Keep trainables in float32 where practical.

The anchor stores the original values in their exact storage dtype. Set `offload=True` for CPU snapshots. On each eligible step, W moves a fraction r toward the snapshot, leaving Adam moments intact. Call after the optimizer once per update, using the unscaled mean training loss. Pass `updated=False` for a skipped optimizer step. With `max_loss=None` only the period matters. Reuse one anchor across stages to preserve the initial reference. Recreate it to rebase. A loss threshold is a heuristic specific to the task. Norm measurement streams CPU double reductions and can be costly.

`origami.selectivity_loss(clean, distractor, changed)` takes matching batch-by-feature tensors. The auxiliary loss pulls the distractor toward a detached reference and penalizes a relevant change whose cosine distance fails to exceed the detached nuisance distance by a margin. Choose the three examples and matched positions explicitly. Add supervised loss and evaluate answer quality separately.

## Compressed keys and cache checks

[Runnable NumPy example](../examples/geometry/diagnostics.py) · [Codebook implementation](../src/origami/quantize.py)

~~~python
codec = origami.SalienceQuantizer(bits=3, n_subspaces=2).fit(keys, past_attention)
packet = codec.pack(keys)
scores = codec.scores(later_queries, packet)
report = codec.evaluate_functional_vs_geometric(later_queries, keys, values=values)
~~~

`past_attention` is one nonnegative weight per key, obtained without future queries. Supply raw post-rotation queries and keys. Scores are unscaled dot products computed by centroid lookup. Three bits per subspace means six bits per row here, plus padding, float32 codebooks and metadata. Reuse the same fitted codec. Refit invalidates packets when the books change. The optional cell-mass target is best effort. Repeated vectors can make it impossible.

The report measures agreement with full-key argmax, shares credit for compressed ties, breaks out non-first-key cases, and optionally measures relative error in attention outputs with unchanged values. It assumes one shared visible key set and scaling by the square root of key width. It excludes masking, positional biases and the rest of the network. The codec is an offline experiment, with no automatic replacement of a live KV cache.

For an eval-mode HF causal model, call `check = origami.check_cache(net, ids)` with one unpadded torch.long sequence. Pass `use_cache=check.use_cache` explicitly to generation. The check compares winner and logits for a prefix and four incremental positions by default. A mismatch or unsupported incremental call advises uncached decoding. A match only covers the supplied probe. The cache check and the codec are independent.

[Evidence, counterexamples and reproduction commands](GEOMETRY_RESULTS.md)
