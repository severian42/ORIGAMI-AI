# Can the next layer use this signal?

Start with **Receiver lab** in `origami ui`. Both recordings ship in the base wheel. Compare two actual frozen models. In the grammar example changing “The cats” to “The cat” changes the correct verb. Putting the singular representation into the plural prompt is an intentional counterfactual. A successful change would make the original sentence ungrammatical. This is a test of influence.

## Try a local language model

Use Python 3.11 or 3.12. Install `python -m pip install "origami-local[hf]"` for Transformers, or `"origami-local[apple]"` for MLX. From source use `python -m pip install ".[hf]"`. Bring a cached checkpoint or a trusted directory. The [setup guide](START.md) covers offline weights. No model downloads happen in Receiver lab.

~~~python
from origami import from_pretrained

with from_pretrained("smollm2", backend="hf", device="cpu") as m:
    report = m.sensitivity("The cats", "The cat",
                           choices=(" are", " is"), target=" is")
    print(report.action, report.reason)
    for site in report.sites:
        print(site["layer"], site["donor"]["gain"], site["donor"]["winner"])
~~~

Use a supported local MLX decoder with `from_pretrained(folder, backend="mlx")`. The same call works on an autonomous runtime. It uses isolated prefills, leaving chat and cached context outside the test. Both completions must add exactly one token with unchanged prefix and identical token IDs across all cases. Scores compare only those two tokens. The vocabulary winner is separately reported as top_id.

## Test an edit without shipping it

Use this inside the session above. The relation learns a plural-to-singular direction. Its sign, strength, goal and drift limit are fixed before testing.

~~~python
relation = m.learn([("The dogs", "The dog"), ("The houses", "The house"),
                    ("The books", "The book")])
test = m.sensitivity("The cats", "The cat", choices=(" are", " is"),
                     target=" is", relation=relation, strength=.25,
                     verify_on="The cars", protect=["The bird"],
                     min_gain=.05, max_interference=.1)
print(test.action, test.reason, test.controls)
print(test.diagnostics)
~~~

Choose verification and protective examples independently of the fit. The library checks token distinctness within the test. Stored transforms intentionally omit prompts, so it cannot detect reuse from training. Workbench checks both groups. Preserve the leading spaces. In live mode enable **Direction & safeguards** to try this test. Use separate JSON entries for each example and a two-string array for a classifier text pair. View Python produces a corresponding local call. Export includes private examples.

## Try an encoder instead

Use `python -m pip install "origami-local[classifier]"` or `python -m pip install ".[classifier]"` from this checkout. This optional stack targets Torch 2.8–2.9 and Transformers 4.57.x. The classifier loader accepts local directories or an existing cached Hugging Face ID. Use a trusted, complete single-file model.safetensors with a trained single-label classification head. Supported architectures are BERT, RoBERTa, XLM-R and DeBERTa v2/v3 with at least four blocks. Regression, multi-label classification, adapters, remote code, pickle, sharded weights and arbitrary pooling are outside this interface. Verify the intended use of the checkpoint if its metadata omits the task type.

~~~python
from origami import from_classifier

a = ("The meeting is cancelled.", "The meeting will take place.")
b = (a[0], "The meeting is cancelled.")
with from_classifier("cross-encoder/nli-deberta-v3-base", layers=(8, 10, 12)) as m:
    print(m.labels, m.classify(a))
    r = m.sensitivity(a, b, target="entailment")
    print(r.action, r.reason, r.sites)
    direction = m.learn([(a, b)])
    print(m.classify(a, direction, strength=.25, layer=10))
~~~

The final call is a same-pair mechanics check. For sentiment or topic models pass a single string. Launch `origami ui --classifier /path/to/local/folder`, select Receiver lab → Live · Local classifier, use an exact class name and leave the optional second texts empty for single-text inputs. The server accepts only the folder selected at launch. The Workbench uses the default quarter, half and three-quarter depths, plus the final block as a reference. The classifier API supports three other increasing one-based depths. Use `measure`, `states`, `learn`, `reconstruct` and `match` on the same inputs. The first token is CLS. The shared measurement key `last` denotes that selected token on this interface. A direct `classify` edit is an explicit trial and has no automatic safety selection.

## Read a report

For target t the margin is its score minus the highest other receiver score. Gain is the new margin minus the original margin. Each site is tested independently. A donor experiment literally substitutes the donor vector at one position. It can change the norm. The learned edit instead adds a signed fraction of the original norm along a unit direction and restores the norm. The donor is privileged evidence. It supplies neither an accuracy estimate nor an upper bound on all possible edits.

* **responsive** means an intermediate donor placement gained at least min_gain. A positive gain can leave the winner unchanged.
* **preserve** means no such intermediate site, or no direction passed the requested panel.
* **inconclusive** means the donor fails to favor the target sufficiently, or its final placement fails to reproduce its scores exactly.
* **local_control** requires a responsive site and a learned direction that wins for the target, gains at least min_gain and beats its reverse on both source and verification. Each guard must keep its receiver winner and overall top ID, and its absolute target margin drift must stay within max_interference. When the final layer is explicitly included in the three learned depths, it can qualify as an explicitly tested site. Check the layer. This is a local test, with no guarantee for other inputs. No setting is deployed.

Identity writes and subsequent clean passes require exact output equality. Failure closes the session. The report separates donor response from learned control. Up to four guards, one verification input, one strength in (0, 0.8], three learned depths and at most four donor sites. With four donor sites a probe alone costs 15 prefills. One guard plus direction testing costs 41 total before fitting. Workbench total_work includes learning. The report's work excludes fitting. It contains label scores, local diagnostics and work counts. No full vocabulary distribution or activations are exported.

## Diagnose inverse reconstruction

The inverse intersects a forward ray with the unit sphere. Its signed distance is −2 times the dot product of the starting unit state and the direction. Zero, tangent and outward steps cannot vote. Each layer must have support within the disagreement limit. The accepted target or a caught `origami.ReconstructionError` exposes `.diagnostics` with per-layer support, unique constraints, path distances, weights and first failure. A failed inverse does not preclude an independently tested forward edit. Cross-checkpoint, mismatched depth and width fail before vector use. The low-level solver checks supplied metadata. Plain arrays carry no proof of origin. Use a session to bind the profile automatically.

[Runnable example](../examples/portable/receiver_lab.py) · [Engine evidence](ENGINES.md) · [Guided calibration](CALIBRATION.md)
