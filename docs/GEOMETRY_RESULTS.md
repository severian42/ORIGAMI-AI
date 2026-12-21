# Geometry tools · local engineering evidence

[API and examples](GEOMETRY.md) · [Existing evidence](EVIDENCE.md)

These small, exploratory checks use invented prompts and local checkpoints. No checkpoint was exported or altered on disk. Reported work counts exclude setup unless indicated. Comparisons share inputs and optimizer steps or representation budgets, without a matched wall-clock claim.

## What survives key compression?

First we measured one query head at each of two SmolLM2 layers on 12 artificial logs. Three seeds. Attention-weighted product quantization preserved the top key 95.8% of the time, compared with 34.8% for unweighted quantization. A minimum-cell repair target of 4% reduced weighted agreement to 85.7% and never met the requested floor across all cells. **This apparent win needed a simpler control.**

The follow-up used eight different synthetic contexts, four templates, three layers, every query head and one shared codebook per key group. CPU float32, PyTorch 2.8.0, Transformers 4.57.3, seed 17. Queries 64–127 estimated salience from causal attention. Queries 128–191 evaluated the same 128 historical keys with no suffix keys visible. Direct attention and reconstructed post-rotation scores agreed to within 0.000002 in normalized probability. These are restricted-prefix attention decisions. Each result averages dependent queries from a small number of templates.

| Model and weighting | Top key, first tie | Top key, fractional ties | Fractional when first key loses | Relative output error ↓ |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 uniform | 65.8% | 63.6% | 4.6% | 1.240 |
| SmolLM2 first key ×128 | 93.7% | 93.8% | 2.1% | 0.504 |
| SmolLM2 salience | 93.7% | 93.8% | 3.3% | 0.443 |
| SmolLM2 shuffled weights | 37.4% | 34.0% | 7.4% | 1.503 |
| Qwen2.5 uniform | 23.8% | 19.6% | 7.6% | 1.090 |
| Qwen2.5 first key ×128 | 82.7% | 80.2% | 0.8% | 0.617 |
| Qwen2.5 salience | 80.6% | 79.8% | 1.5% | 0.574 |
| Qwen2.5 shuffled weights | 19.1% | 14.5% | 6.6% | 1.093 |

Always selecting key zero would score **93.6% and 84.8%**. The most salient calibration key was also key zero. Salience reduced relative attention-output error versus first-key emphasis by 0.061 and 0.043. Approximate 95% paired template bootstrap intervals for the reductions were [0.053, 0.072] and [0.011, 0.076]. Only four resampling units make these descriptive. Uniform quantization was better on non-first winners in both models. A downstream task that uses rare evidence could suffer even when average error falls.

Two 3-bit indices per key require 96 packed bytes for 128 keys. Each 64-dimensional codebook set costs another 2,048 bytes at float32. The reference keys occupy 32,768 bytes at float32. Values remain unchanged. This excludes headers, queries, salience collection, workspace and generation. The NumPy lookup agrees with scoring unpacked keys. The experiment establishes neither a full KV-cache compression ratio nor a decoding speedup.

## Can two models use the same change?

A small bridge mapped 960-wide SmolLM2 block 24 states to 896-wide Qwen2.5-0.5B block 18 states. Each object appeared in four colors. Within each panel we fit 16 objects, tuned on four, confirmed on four and evaluated eight others. Each model read 128 prompts per panel. The receiver was a four-way nearest-centroid readout fitted on native fit states. It saw the color in the text. This tests feature transfer, with no generated answers.

| Panel | Selected map | Transferred | Native | Shuffled fits accepted |
| --- | --- | ---: | ---: | ---: |
| Original, development | Scaled Procrustes | 18/32 | 17/32 | 0/32 |
| Fresh, development | Scaled Procrustes | 19/32 | 19/32 | 0/32 |
| Check, held until final design | Ridge 0.03 | 16/32 | 15/32 | 0/32 |

An earlier average-error gate accepted a shuffled fit scoring 8/32. Adding group-centered checks still let 7 of 64 shuffled fits through on the two development panels. Adding the fit-only pairing control rejected all the shuffled fits above. The shuffles share observations. Zero observed passes gives no universal bound. The final one-answer difference does not establish superiority.

## What happens inside a frozen decoder?

The signed two-direction experiment independently read 40 prompts per checkpoint before generating a clean, planned and clean response. SmolLM2, Qwen2.5, Qwen3, SmolLM3 and LFM3 all preserved the original response. All five showed changes in target margins, but no candidate passed both usefulness and interference criteria. Confirmation therefore did not run on those real probes. A synthetic planted interaction required both directions, passed confirmation and switched the answer. Inverting only the confirmation effect vetoed that same proposal. Tests also check interference, prompt reuse and restoration failure. The example deliberately asks for an incorrect color. No gain in model reasoning is claimed.

## Can we prevent forgetting?

Three sequential synthetic classification tasks, 12 paired seeds, 60 AdamW updates per stage, batch 32, identical draws and shared initialization. Each stage had 320 training rows and 512 held-out rows. Backward transfer is final accuracy minus own-stage accuracy averaged over the first two tasks. Less negative is better.

| Policy | Final mean | Backward transfer | Distance to initialization |
| --- | ---: | ---: | ---: |
| Frozen | 58.18% | 0.00 pp | 0.00 |
| AdamW | 60.78% | −28.03 pp | 2.87 |
| Initial anchor, every fifth step | 60.14% | −31.39 pp | 1.85 |
| Initial anchor, loss gate | 60.14% | −31.35 pp | 1.85 |
| Previous stage anchor, loss gate | 62.27% | −22.84 pp | 2.22 |

At threshold 1.25 the initial anchor activated on 35.6 of 36 eligible updates on average. Its paired mean accuracy change versus AdamW was −0.64 points, with a 95% seed bootstrap interval of [−0.93, −0.35]. The previous-stage change was +1.49 points [1.26, 1.75], below the two-point practical threshold. This panel does not identify a winning policy for LLM fine-tuning. Weight distance alone was a poor surrogate for retention.

An independent CPU smoke run updated seven final-block SmolLM2 matrices using answer and selectivity losses. A 39,321,600-byte snapshot and 5.625% contraction left 94.369% of the measured displacement. The test restored the original matrices exactly. The explicit cache probe agreed on five prefixes. These checks verify mechanics only.

## Reproduce locally

Use the HF extra with Transformers 4.57.3 for the attention benchmarks. Have both model aliases cached first. The scripts print JSON to standard output. Choose unused paths.

~~~sh
python benchmarks/geometry_anchor.py > anchor.json
python benchmarks/geometry_keys.py > keys.json
python benchmarks/geometry_transfer.py smollm2 > smol_keys.json
python benchmarks/geometry_transfer.py qwen2.5 > qwen_keys.json
python benchmarks/geometry_summary.py smol_keys.json
python benchmarks/geometry_summary.py qwen_keys.json
python examples/geometry/transfer.py original
python examples/geometry/transfer.py fresh
python examples/geometry/transfer.py check
python examples/geometry/chord.py smollm2
~~~

The chord example also takes `qwen2.5`, `qwen3`, `smol` and `lfm`. The last two require MLX. The cross-model and chord checks used the mixed Apple environment with Transformers 5.27.1. Repetitions can vary by snapshot, backend and precision.
