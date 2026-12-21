# Can a small language model learn to follow the answer when the options move?

**Looking for the larger run?** [One 360M model, seven public tasks and an offline replay](PANEL.md). This page covers the original 135M experiment.

[Train and evaluate notebook](../examples/benchmark/Train_and_evaluate.ipynb) · [Aggregate results and costs](../benchmarks/superglue-39.json) · [Independent score checker](../examples/benchmark/verify.py) · [Implementation](../src/origami/benchmark)

**We saw substantial improvement over the raw checkpoint on one task. A simple trained readout on frozen features matched it. We found no reliable advantage over conventional training across tasks and backends.** This comparison is useful for deciding which part of a system is worth paying for.

We used the public [SuperGLUE](https://arxiv.org/abs/1905.00537) validation splits of [CommitmentBank and Choice of Plausible Alternatives](https://huggingface.co/datasets/aps/super_glue) and [SmolLM2-135M base](https://huggingface.co/HuggingFaceTB/SmolLM2-135M). CB asks whether a passage supports a claim, contradicts it or leaves it open. COPA asks which event is a plausible cause or effect. We scored the next answer letter among the supplied choices. These are local validation results for a custom protocol. No hidden test submission or leaderboard rank. No evidence about open-ended coding, roleplay or broad intelligence.

## Run it

Open the [examples folder](START.md#scripts-and-notebooks) in a fresh Python 3.12 environment. Start at the directory containing `pyproject.toml`. Choose one install command.

| Backend | Installation |
|---|---|
| PyTorch on CPU, MPS or CUDA | `python -m pip install 'origami-local[hf,benchmark]' jupyterlab` |
| MLX on Apple Silicon | `python -m pip install 'origami-local[apple,benchmark]' jupyterlab` |

~~~sh
jupyter lab examples/benchmark/Train_and_evaluate.ipynb
~~~

Set BACKEND to `"torch"` or `"mlx"`. On an Apple Silicon Mac with only the PyTorch extra, explicitly choose `"torch"`. Run all cells. The first download uses the Hugging Face Hub. Subsequent runs can read the verified files offline. Check the upstream model and dataset terms before distributing derived artifacts. The repository includes aggregate measurements only.

- **train** runs all arms from identical base weights, saves private copies, compiles a receiver, scores every validation item and runs the supplementary live controller. All **134,515,008** parameters are trainable for each fine-tuned copy. No adapters. No in-place change to the input files.
- **smoke** checks the wiring with 24 fit, six development and eight other training rows per task. It skips public validation and the live panel.
- **review** reloads an existing run and exercises new questions and a live checkpoint. Use a fresh output directory to train again. Interrupted training has no resume support. Keep partial results separate.

Allow at least 5 GB of disk per backend for model copies, cache and intermediates. The reference machine had 64 GB unified memory. The MLX process reported about 12.6 GiB peak GPU allocation. This excludes other processes. Lower the batch before starting if necessary. The cap on recyclable MLX buffers is 384 MiB. It does not cap total memory. The reference timings below are local observations.

## Primary result

Each number counts correct answers on the same 56 CB or 100 COPA validation questions. Each backend trained its own checkpoints. The two runs share questions and seed, so they do not double the sample size.

| Task and backend | Frozen first | Frozen + ridge | Selected conventional | Selected ORIGAMI | ORIGAMI macro F1 |
|---|---:|---:|---:|---:|---:|
| CB · MLX | 6 | 39 | 40 | 39 | .486 |
| CB · PyTorch | 6 | 39 | 40 | 39 | .486 |
| COPA · MLX | 50 | 46 | 59 | 63 | .629 |
| COPA · PyTorch | 50 | 46 | 61 | 54 | .441 |

**Why is 6/56 so low?** The raw checkpoint picked “Unclear” on 55 questions. Only five labels were neutral. It is a weak prompt-specific reference. Learning a linear readout from training examples already reached 39/56 with no change to the transformer. On both backends the trained ORIGAMI system fixed four mistakes and introduced four different ones relative to that readout.

**What counts as a large improvement?** Before opening validation scores, we required at least 10 percentage points over both the development-selected conventional system and the best development-selected frozen-backbone system on both tasks, with each paired interval above zero. Neither backend met this criterion.

| ORIGAMI minus selected conventional | Fixes | New errors | Difference in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| CB · both backends individually | 0 | 1 | −1.8 | [−5.4, 0.0] |
| COPA · MLX | 15 | 11 | +4 | [−6, +14] |
| COPA · PyTorch | 19 | 26 | −7 | [−20, +6] |

Intervals use 5,000 paired bootstrap resamples over questions, seed 394. They describe item uncertainty conditional on each run. One training seed cannot estimate training variability. The project had used COPA before, so interpret these small panels as exploratory. CB was the primary task. No selection used public validation accuracy.

## What did each step contribute?

**Train.** Keep the readout fixed at the average over orders. Compare ordinary cross-entropy (CE), CE plus consistency of answer scores and CE plus ORIGAMI's activation alignment. This isolates the objective while retaining the same selection procedure. A different selected epoch can still contribute.

| Task | CE | Consistency | ORIGAMI | ORIGAMI vs CE, fixes / new errors |
|---|---:|---:|---:|---:|
| CB · each backend | 40 | 39 | 39 | 0 / 1 |
| COPA · MLX | 57 | 60 | 63 | 8 / 2 |
| COPA · PyTorch | 57 | 58 | 61 | 7 / 3 |

**Compiler and inference.** A receiver trained on differences between answer orders produces a requested vector of score contrasts. We also score that vector directly with ridge regression. A bounded inverse maps the requested contrasts back into the first final hidden state. The model’s original answer rows read the result. This calculation happens after the transformer, outside live generation.

| ORIGAMI checkpoint | First | Order mean | Direct ridge | Inverse | Shuffled inverse | Chosen on development |
|---|---:|---:|---:|---:|---:|---|
| CB · each backend | 37 | 39 | 39 | 39 | 24 | Mean |
| COPA · MLX | 53 | 63 | 56 | 56 | 53 | Mean |
| COPA · PyTorch | 54 | 61 | 60 | 60 | 51 | First |

No validation edit hit the norm cap. Direct ridge and inverse gave identical predictions for every arm. This is expected from the algebra. None of the selected policies used the inverse. The controller vetoed it after losing 1 correct first choice on CB development, 12 on MLX COPA and 11 on PyTorch COPA. For PyTorch COPA, first beat mean by just one development question. Preserving first then lost seven net validation answers compared with averaging. The controller merits particular scrutiny.

## A separate test of real internal interventions

After the primary MLX scores were known, we specified a second, descriptive test. We ran the standard [reflect controller](../src/origami/portable/agent.py) with review on all validation questions using each saved ORIGAMI checkpoint, now frozen. The question wrapper and runtime precision can differ from the primary test. Compare columns within a row. This test cannot change the primary selection or score.

| Task | First | Mean | Calibrated | Edit alone | Proposal | Final | Prompt reads |
|---|---:|---:|---:|---:|---:|---:|---:|
| CB · MLX | 35 | 35 | 35 | 35 | 35 | 36 | 462 |
| CB · PyTorch | 35 | 35 | 35 | 35 | 35 | 36 | 462 |
| COPA · MLX | 55 | 63 | 65 | 55 | 64 | 60 | 674 |
| COPA · PyTorch | 53 | 60 | 59 | 57 | 58 | 57 | 694 |

All 312 temporary interventions passed an exact clean-logit restoration check. There were only 156 distinct questions. The edit alone changed the winning option on 2 CB questions per backend and on 4 MLX and 8 PyTorch COPA questions. The final reviewed result gained one net answer on CB and lost three on COPA versus averaging on each backend. Mechanical control is repeatable here. The full controller sometimes overrules a better answer.

## Reproduction details

1. [Pinned inputs and checksums](../src/origami/benchmark/data.py) select the model revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` and dataset revision `3de24cf8022e94f4ee4b9d55a6f539891524d646`. Split each public training set with NumPy seed 39. Reserve its first shuffled fifth for selection. Fit on the other 200 CB or 320 COPA rows. Validation premises must be disjoint. Present all cyclic rotations, three for CB and two for COPA. Rotate the label accordingly. No truncation.
2. [Full training](../src/origami/benchmark/engines.py) uses float32 AdamW, learning rate 0.00001, weight decay 0.01, norm clipping at 1 and batches of eight questions with all their views. Align scores to the original choice order. The consistency loss adds 0.05 times the mean squared deviation of centered scores from their per-item mean. The ORIGAMI loss adds 0.25 times one minus the mean cosine between each centered state and its centered correct-token embedding. Both terms are supervised. All arms have access to the same labels.
3. Select minimum development loss averaged equally over first and mean scores, earliest tie. Stop after two non-improving epochs with a five-epoch reference cap. All CB arms selected epoch five. Convergence remains open. COPA selected epoch three except PyTorch ORIGAMI, which selected epoch two and stopped after four. Increase the cap before a new study if desired. The implementation permits up to 100 epochs.
4. [Compile](../src/origami/benchmark/receiver.py) on fit states only. Subtract the item mean over rotations. Fit ridge to centered one-hot labels using 0.03 times the mean diagonal of the Gram matrix as penalty. Shuffle fit labels before constructing a separate negative control. For a column state h, answer rows W, centering operator C and requested scores z, the shortest change is `delta = pinv(CW) C(z − Wh)` when the centered rows span the contrasts. Clip its length at 5% of the state norm. An unclipped result therefore preserves all requested score differences.
5. Freeze the highest development accuracy, breaking ties in order mean, first, inverse. Reject inverse if it loses any correct first pick. Conventional selection maximizes development accuracy across CE then consistency, and first, mean then direct ridge within each. Frozen selection uses those same three readouts on the untrained backbone. The selected conventional path was CE + mean on CB, CE + ridge on MLX COPA and consistency + ridge on PyTorch COPA. Every frozen selection chose ridge.
6. Reload the chosen weights and verify development loss. [Score](../src/origami/benchmark/evaluate.py) every validation row after freezing decisions. Save score paths, predictions, paired effects, weights, receiver hashes, tokens, timings and epoch histories locally. The [live replay](../src/origami/benchmark/live.py) uses the standard controller and saves a separate file.

### Work and provenance

| Run | Training and state capture, all arms | Validation, all arms | Update steps per trained copy | Actual training tokens per copy |
|---|---:|---:|---:|---:|
| CB · MLX | 266.5 s | 7.1 s | 125 | 305,970 |
| CB · PyTorch | 328.5 s | 8.8 s | 125 | 305,970 |
| COPA · MLX | 143.5 s | 2.2 s | 200 | 115,450 |
| COPA · PyTorch | 121.9 s | 3.6 s | 200 / 160¹ | 115,450 / 92,360¹ |

¹ Early stopping shortened the ORIGAMI run. Budgets were capped equally. Actual cost differed. Times exclude initial download, separate receiver fitting and the supplemental controller. Each validation arm reads 168 CB or 200 COPA prompts for all primary comparisons combined. A first-only deployment need not pay for all rotations. [Machine-readable records](../benchmarks/superglue-39.json) separate setup, padding, checkpoint selection, compilation, scoring and supplementary reads.

Runs used Apple Silicon, Python 3.12, MLX 0.32.5 with MLX-LM 0.32.2 or PyTorch 2.8.0 with Transformers 4.57.3 on MPS. We used the same working source for the benchmark methods. The first MLX manifest reported the wrong installed package version from a previous preview. The imported working tree was the 1.0.1 development tree. Current manifests read the imported version. An earlier MLX run was interrupted before scoring due to memory pressure. All MLX arms restarted with the cache limit and the initial three development losses reproduced. The abandoned run contributes no scores or timings.

To check a local run independently, substitute your inputs and task folders. The checker rereads the original Parquet rows, validates the partition and choices and recomputes all 24 primary accuracy and macro F1 scores per run plus paired comparisons. It does not regenerate logits. The notebook is the route to an independent model run.

~~~sh
python examples/benchmark/verify.py INPUTS OUTPUTS/mlx-cb OUTPUTS/mlx-copa
python examples/benchmark/verify.py INPUTS OUTPUTS/torch-cb OUTPUTS/torch-copa
~~~

**Practical decision.** Start with a trained readout on frozen features for CB-like cases. Compare order averaging on your own questions before adding the controller. A useful next test would freeze the selection rule on independent tasks and repeat across training seeds, keeping the simple readout and averaging controls.
