# Evolve 7.0 · Latent Skill Composition

[Travel desk example](../examples/latent70/README.md) · [What the two models solved](EVOLVE70_RESULTS.md) · [Previous two-symbol interface](EVOLVE69.md)

**Who handles a missing bag on a flight?** One person handles missing bags on trains. Another handles airline payments. Neither is right. To answer, the receiver needs both the kind of problem and the service.

Teach each skill from separate pairs of related utterances. Then give the model new records describing handlers. Neither skill needs to learn a handler's name or see the fields together. Changing the records changes the assignment without training again.

## Try it

Install from this checkout with `python -m pip install '.[apple]'` or `python -m pip install '.[hf]'`. The small demo provides its own curated pairs, scores all four assignments and tests save, removal and reload.

~~~sh
D=$(mktemp -d)
python examples/latent70/demo.py /path/to/model --backend mlx --save "$D"
~~~

For a custom application use independent evidence of equivalence. Pass two texts per pair. A help desk might verify each pair against a private service registry. A human can also approve a list of examples. Neither text needs a class name in it.

~~~python
from origami import LatentComposer

request = {"problem": "My suitcase never arrived.", "service": "My flight"}
team = {
    " Alice": {"problem": "Missing luggage", "service": "Air travel"},
    " Bob":   {"problem": "Missing luggage", "service": "Rail travel"},
    " Tom":   {"problem": "Card declined", "service": "Air travel"},
    " Lucy":  {"problem": "Card declined", "service": "Rail travel"},
}

with LatentComposer(model_path, backend="mlx") as m:
    for field in request:
        m.fit(field, pairs[field], verify=verifiers[field])

    # Fast external comparison, no decoder intervention.
    print(m.match(request, team))

    # Let the actual model choose its own next token.
    report = m.calibrate()
    if report["action"] == "ready":
        result = m.compose(request, team)
        print(result["action"], result["answer"], result["trace"]["sites"])
~~~

Supply `model_path`, `pairs` and `verifiers`. Each `verifiers[field](text_a, text_b)` must independently return Python `True` for a related pair. The fictional roster is replaceable. Leading spaces in its names are intentional. Use output strings that round-trip as distinct single tokens in your model.

### Which path should I choose?

| Goal | Method |
| --- | --- |
| Inspect a skill alone | `encode(name, texts)` returns unit vectors, one per text. |
| Fast matching or multi-token identifiers | `match(request, records)` computes average cosine similarity over the two learned fields. |
| Study how the frozen model uses both skills | `calibrate()`, then `compose(request, records)`. Inspect native output tokens, margins, selected layers and maximum write norms. |
| Change the skill set | `remove(name)`, `save_skill(name, path)`, `load_skill(name, path)`. Save each map separately before removing it. |

The external and internal routes are both ORIGAMI. For straightforward routing we recommend the cheaper external method. For studying interactions, the internal path lets you apply the vectors directly inside the decoder. The two methods can disagree. Neither proves that the selected person is qualified.

## What the framework learns

**Fit.** The frozen backbone encodes each text separately, pooling unit-normalized token states at embedding, midpoint and penultimate depth. The three pooled vectors are concatenated and centered using only that skill's teaching set. No final answer token, topic identifier or pair of skills is an input to this fit.

Let $X$ be the centered rows, $P$ the permutation that exchanges the members of each verified pair, and $X=UDV^T$ a thin singular value decomposition on the supported span. The fit seeks directions where paired projections co-vary, controlling total projected magnitude.

~~~math
\max_w\frac{w^T X^T P X w}{w^T (X^T X+\lambda I) w}.
~~~

The implementation diagonalizes the smaller whitened pair matrix with factors $D(D^2+\lambda I)^{-1/2}$ on each side of $U^T P U$. It keeps up to the requested number of positive directions and zero-pads unsupported coordinates. It rejects fewer than two supported directions. Each new text becomes a normalized vector in that learned space. The two fields can have unrelated coordinate systems. Within a field, requests and candidate records must share a map.

**Combine.** Two field vectors are concatenated with equal weight. On the tested models each field has 31 coordinates. The runtime reserves space for a constant scaffold preference, and compensates for rotary position before writing query and key coordinates. It does not threshold, classify, look up an intermediate code or calculate a candidate ranking in `compose`.

**Read.** Calibration measures the ability of actual decoder layers to route synthetic continuous queries to visible name tokens. It tests up to nine layer ranges with 24 cases each. A range must score at least 18/24. Ties favor greater mean candidate margin and then fewer layers. Retain the selected range for this session. This only tests copy behavior.

At the selected layers, the runtime temporarily replaces the final position's projected query and each name position's projected key, across all heads. It leaves the value and output projections, rotary operation, attention kernel, downstream layers and language head intact. The only visible second-pass text is a repeated name prefix, the candidate names and a final prefix. The final position is therefore being intervened on at the query projection. The decoder computes the match through its ordinary attention, then emits a full-vocabulary token. There is no logit bias, output mask or external winner fed back to the model.

For a packed query $q$ and candidate $k$, the nominal post-rotation attention logit before finite-precision error is

~~~math
\frac{160\,q^Tk+100}{\sqrt{d}},\qquad
q^Tk=\tfrac12\left(q_1^Tk_1+q_2^Tk_2\right).
~~~

Here $d$ is the head width. The constant favors the name positions over other tokens. This is an engineered similarity rule implemented through native attention. It explains why direct cosine matching is such a strong alternative. The operation is a substantial intervention, even though it leaves weights frozen. Magnitudes are bounded and checked at runtime. This is not evidence that the model independently discovered the rule.

## Boundaries and failure handling

- Supports dense, full-attention Llama and Qwen2 decoder configurations with standard unscaled, split-half rotary coordinates. Tested on Qwen2.5-0.5B and SmolLM2-360M base snapshots. Other architectures and quantizations remain unverified.
- Each skill requires 8–256 verified pairs. Normalized duplicates within the skill are rejected. Text length is capped at 192 tokens or the smaller context limit. Use independent source checks and reserve untouched audit prompts. Supervision quality matters.
- Fit up to eight named skills and use two at a time. A request and its 2–8 records must share exactly two fitted fields. The developer supplies those fields and candidate descriptions. The model does not invent them. Use one caller per live model and a context manager. No persistent KV cache or shared base-weight changes.
- `compose` abstains before successful calibration, on out-of-list or tied native predictions, or when the top candidate gap does not exceed `min_gap`. Its gap is in logits. `match` supports longer names, uses a cosine gap and also abstains on ties. Neither gap is a probability. An unrelated record can still win when no candidate fits.
- The live route needs two batches of source encodings and one decoder pass. The study amortizes repeated source reads. Caching projections can expose private information. Keep fitted maps, source data and traces private.
- Save one skill per new local safetensors file. Use trusted files only. Reload with the same model fingerprint, backend and rank. The file contains a mean and projection, plus metadata and an integrity digest. It contains no teaching strings. Integrity checks do not provide authenticity. Recalibrate after reopening. Rejecting a fit leaves existing maps untouched.
