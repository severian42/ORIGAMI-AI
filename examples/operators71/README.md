# Learn how one field changes another

[Developer guide](../../docs/EVOLVE71.md) · [Study](../../docs/EVOLVE71_RESULTS.md)

A customer chooses home delivery or store pickup. The same delivery can be correct for one order and wrong for the next. Use a small shipping fixture to fit three text maps and one conditional operator. The fixture's checker is only consulted for training and scoring.

~~~sh
python -m pip install '.[apple]'
python examples/operators71/demo.py /path/to/model --backend mlx --save ./shipping-example
~~~

Choose a new directory. For PyTorch use `.[hf]` and `--backend hf`. The example reports answers from direct similarity and the model's full vocabulary. It closes the model and reopens all saved components in reverse map order. The example tests mechanics and can make mistakes. Use deterministic rules for fully specified shipping policies.

## Reproduce the study

Use Python 3.12 on Apple Silicon, with separate environments for MLX (`.[apple]`), PyTorch (`.[hf]`) and Parquet input preparation (`.[benchmark]`). Each needs this version installed. Run from the checkout. Keep outputs private. Use unmodified local base models, original class IDs, row ordering and splits. No external APIs are called.

- Use [the BANKING77 and CLINC150 inputs](../memory67/README.md) and generate the earlier text exclusion lists as below.
- Place SuperGLUE WiC train and validation files at `$W/wic-train.parquet` and `$W/wic-validation.parquet`. Input columns include word, sentence1, sentence2, start1, start2, end1, end2, idx and label.
- The benchmark scripts expect the full corpora and the exact two model widths used in the report. They read and write raw utterances and hidden states. They are separate from the library API.

~~~sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
A=/path/to/apple/bin/python
H=/path/to/hf/bin/python
P=/path/to/benchmark/bin/python
D=$(mktemp -d)
E=examples/operators71
B=/path/to/banking
C=/path/to/clinc
W=/path/to/wic
Q=/path/to/Qwen2.5-0.5B
S=/path/to/SmolLM2-360M
"$P" examples/consolidate68/data.py "$B" "$C" "$D/old"
"$P" examples/transport69/data.py "$B" "$C" "$D/old" "$D/prior"
"$P" examples/latent70/data.py "$B" "$C" "$D/old" "$D/prior" "$D/last"
"$P" "$E/data.py" "$B" "$C" "$W" "$D/old" "$D/prior" "$D/last" "$D/panels"
"$H" "$E/design.py" "$D/panels"
"$A" "$E/capture.py" develop mlx "$D/panels" "$D/mlx" "$Q" "$S"
"$H" "$E/compare.py" develop "$D/panels" "$D/mlx" "$D/results"
~~~

Freeze `development.json` for each model before continuing. Selection uses aggregated development accuracy within each method and then the highest development accuracy among the conventional methods. PyTorch is used for training the MLP and factor comparators on CPU even when the language model backend is MLX.

~~~sh
"$A" "$E/capture.py" test mlx "$D/panels" "$D/mlx" "$Q" "$S"
"$H" "$E/compare.py" test "$D/panels" "$D/mlx" "$D/results"
"$A" "$E/route.py" "$D/results" mlx "$Q" "$S"
"$H" "$E/recount.py" "$D/panels" "$D/results" > "$D/score-mlx.json"
~~~

To replicate with a second backend, keep the MLX choices fixed. The second backend runs the two primary decoder interventions plus all external alternatives.

~~~sh
for m in qwen smol; do
    mkdir -p "$D/pytorch/$m"
    cp "$D/results/$m/development.json" "$D/pytorch/$m/"
done
"$H" "$E/capture.py" develop hf "$D/panels" "$D/hf" "$Q" "$S"
"$H" "$E/capture.py" test hf "$D/panels" "$D/hf" "$Q" "$S"
"$H" "$E/compare.py" test "$D/panels" "$D/hf" "$D/pytorch"
"$H" "$E/route.py" "$D/pytorch" hf "$Q" "$S"
"$H" "$E/recount.py" "$D/panels" "$D/pytorch" > "$D/score-hf.json"
~~~

The script folders must be new. The captured data use internal APIs to reuse exactly the same source inputs. Compare `arms.native_operator` against `arms.native_selected` and `arms.operator` against `arms.selected`. The score file counts both assignments of the endpoint names, duplicating direct decisions, which are name-independent. Divide direct counts by two. For the policy switch metric, `changed` counts directed changes and `both_policies` removes duplicate directions while retaining both aliases. `rows` and `columns` count four decisions all correct. Never treat remappings or overlapping cases as independent observations. Numerical variation is possible across devices.

## What the shipping fixture tests

The first edition returned Alice on every request across both models and both backends. It paired boilerplate sentences, then used new synonyms for both the teaching outcomes and the final roster. The revised example adds varied equivalent phrases, uses the two approved outcome descriptions consistently, and withholds matching phrase indices from joint training. It prints two scores for each route.

1. For familiar wording the individual texts have appeared in the training material, while the **combinations** were withheld.
2. For unfamiliar wording both texts are new. These four cases informed debugging of the demonstration. They are no longer an independent benchmark.

A successful reload means identical decisions, including any mistakes. The separate study above was frozen before the demo was revised and uses different data and split logic.
