# Send two learned decisions through a frozen decoder

[API and mechanism](../../docs/EVOLVE69.md) · [Results](../../docs/EVOLVE69_RESULTS.md)

Run from the repository root using a local dense Qwen2.5-0.5B or SmolLM2-360M base snapshot. Keep the final spaces in the templates.

~~~sh
python -m pip install '.[apple]'
D=$(mktemp -d)
python examples/transport69/demo.py /path/to/model --backend mlx --save "$D/tickets.safetensors"
~~~

For Hugging Face PyTorch install the `hf` extra and use `--backend hf`. The demo teaches three paired lessons, asks two questions about the same tickets and checks all possible inputs before using a format. Expect 4 for the sum and 3 for the product when the tickets are classified correctly. The demo checks rollback and repeats the inference after loading a fresh reader. A failed check may produce an abstention.

## Rebuild the study

Use Python 3.12, Apple MLX and the same local [BANKING77 and CLINC150 inputs](../memory67/README.md) with original row order. Use an empty private directory. The first step creates the 6.7 and 6.8 exclusion lists. The second creates new pair assignments. Do not commit those files, trained receivers or outputs.

~~~sh
python -m pip install '.[apple]' pyarrow
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
Q=/path/to/Qwen2.5-0.5B
L=/path/to/SmolLM2-360M
B=/path/to/banking
C=/path/to/clinc
D=$(mktemp -d)
S=examples/transport69
python examples/consolidate68/data.py "$B" "$C" "$D/old"
python "$S/data.py" "$B" "$C" "$D/old" "$D/panels"
python "$S/study.py" dev "$D/panels" "$D/dev" "$Q" "$L"
python "$S/recount.py" "$D/dev" > "$D/development.json"
python "$S/study.py" test "$D/panels" "$D/held" "$Q" "$L"
python "$S/recount.py" "$D/held" > "$D/summary.json"
~~~

Run normally with assertions enabled. The study includes a positive control, blank-read restoration, overlap checks, the shared source, nine decoder arms, and simple classifier and execution controls. Model weights, tokenizers, device and packing can affect results. Keep tuning on group zero only. The main experiment bypasses template selection to measure failures. The tiny demo uses checked routes.

For each method `results[method].totals` contains complete switched pairs, single correct tokens, full matches with the exact executor on the recovered inputs and complete four-assignment groups. The respective denominators per model on the test split are 1,536, 3,072, 1,536 and 384. A win or loss compares the internal route against that row. Recount is a consistency check of saved outputs, not proof of their origin.
