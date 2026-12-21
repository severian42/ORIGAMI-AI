# Installation and terminal recipes

Use Python 3.11 or 3.12. Package metadata permits 3.10 and newer. Our portable CI matrix uses Python 3.12 with Transformers 4.57.3 and 5.27.1. We exercised both locally with PyTorch 2.8.0. The Apple path uses MLX 0.32.5 and mlx-lm 0.32.2. The optional full-test and adapter suites use Transformers 4.x for PEFT compatibility. Use separate environments for the two major versions.

Start with `origami ui` after a base install. For a real checkpoint, `origami model info ./model --backend hf` reads the files and loads the weights even when its prompt count is zero. `origami model generate` runs the portable LLM. See `origami --help` for the Studio and compiler commands.

From the extracted repository, create a virtual environment and choose one install command.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[hf]'
origami model list
~~~

| Goal | Install from this directory |
|---|---|
| CPU demos and small compiler, no LLM | `python -m pip install .` |
| Transformers on CPU, NVIDIA CUDA or Apple MPS | `python -m pip install '.[hf]'` |
| Apple Silicon with supported SmolLM2, SmolLM3 or LFM3 | `python -m pip install '.[apple]'` |
| Both portable backends on Apple Silicon | `python -m pip install '.[hf,apple]'` |
| Fit the assignment compiler | `python -m pip install '.[compiler]'` |
| Local PyTorch adapter training | `python -m pip install '.[llm]'` |
| [Multitask benchmark](PANEL.md) | `python -m pip install '.[hf,benchmark]' jupyterlab` or `python -m pip install '.[apple,benchmark]' jupyterlab` |

From the repository root, `python examples/benchmark/scale.py demo --out panel.html` creates a local [seven-task comparison](PANEL.md) with just the base install. Open the HTML file in your browser.

Use a separate environment for the legacy llm and full-test extras. They require Transformers 4, while MLX-LM needs Transformers 5.

On Windows use `.venv\Scripts\Activate.ps1` and double quotes. For a prebuilt wheel, replace the dot in the install command with its path, keeping the extra in brackets. All installs provide `origami intrinsic demo` and `origami demo --explain`. The first recovers a hidden coordinate from simulated joint decisions without a checkpoint. The second tracks exchanged items.

Run `origami accept init suite.json` for [task acceptance tests](ACCEPTANCE.md). Run `origami evidence --help` for the [audit API and offline replay](AUDITING.md). Old 2.x research previews have higher numerical versions. Use a new environment for the public series.

## Already have weights?

Open a terminal in the repository. In a fresh, activated Python environment, install the relevant extra above. Use a folder with config.json, a compatible tokenizer and complete safetensors weights. Run the [model-independent example](../examples/portable/first_run.py) from the extracted repository. Use a trusted local path. Do not copy checkpoints into the checkout.

~~~sh
export MODEL="/path/to/checkpoint"
export BACKEND=hf  # or mlx
origami model info "$MODEL" --backend "$BACKEND"
python examples/portable/first_run.py "$MODEL" --backend "$BACKEND"
origami ui --model "$MODEL"
~~~

In PowerShell use `$env:MODEL = "C:\models\checkpoint"` and replace each `"$MODEL"` with `"$env:MODEL"`. In Python use `os.environ["MODEL"]`. The generated Python in the workbench uses a placeholder to keep your folder name private. For an already loaded model see [attach a PyTorch model](AUTONOMOUS.md).

## Installing offline

The replay needs no model weights. Installing from source can still require internet access for setuptools and NumPy. To prepare an offline install, download dependencies on a connected machine with the same Python, platform and architecture. Use a copy of the released wheel and an empty wheelhouse. For a live Transformers install, see the extra below.

~~~sh
python -m pip download --only-binary=:all: -d wheelhouse ./origami_local-1.1.1-py3-none-any.whl
# Move the directory to the target machine, then run
python -m pip install --no-index --find-links=wheelhouse origami-local==1.1.1
~~~

For the base wheel, the example above installs only the replay dependencies. For the HF option use `'./origami_local-1.1.1-py3-none-any.whl[hf]'` when downloading and `'origami-local[hf]==1.1.1'` when installing. The wheel does not include repository example scripts. Confirm backend packages with `origami model list`, then check the actual weights with `origami model info` followed by a folder or cached alias.

## PyTorch and MLX

The [field recipes](USE_CASES.md) run on both backends with the same SmolLM2 checkpoint. Choose `--backend hf` or `--backend mlx` for the scripts and the model CLI. For the Workbench, select the backend with an explicit local folder, for example `origami ui --model "$MODEL" --backend mlx`. A full-parameter [training and inference notebook](BENCHMARKS.md) uses the additional benchmark extra. It calls the PyTorch training backend `torch`.

## Use a pretrained model

This example explicitly allows a first download of SmolLM2-360M. With a local folder or cached checkpoint, omit `download=True`. The library never needs a hosted inference API.

~~~python
import origami

backend = "hf"  # or "mlx" on Apple Silicon
with origami.from_pretrained("smollm2", backend=backend, download=True) as model:
    print(model.generate("The capital of France is", max_new_tokens=8))
    print(model.measure("A train arrived.", "A train pulled in."))
    change = model.learn([
        ("The lamp is red.", "The lamp is blue."),
        ("The bench is red.", "The bench is blue."),
    ])
    print(model.rank("The boat is red.", ["The boat is green.", "The boat is blue."],
                     relation=change))
    print(model.audit("The boat is red.", change))
    print(model.work)
~~~

Use `"qwen2.5"`, `"qwen3"`, a compatible model ID or a local directory to change models. On MLX use `origami.from_pretrained("smol")` or `origami.from_pretrained("lfm")` with existing local weights. A direction belongs to one checkpoint and runtime. Fit it again when switching. This is raw causal completion. Supply a formatted prompt yourself for chat.

**Start with ranking.** An answer of `None` means the measurement did not separate the choices. Auditing tests the logits with and without a write. A logit change alone says nothing about correctness. To construct an endpoint before seeing the choices, inspect receiver effects, or decide whether to preserve the original answer, follow the [portable guide](PORTABLE.md).

## Use the terminal

~~~sh
origami model info smollm2
origami model learn smollm2 examples/portable/pairs.json color.origami
origami model audit smollm2 "The boat is painted red. The color of the boat is" --relation color.origami
origami model generate smollm2 "The capital of France is" --max-new-tokens 8
~~~

The command line defaults to local weights. Add `--download` on an HF command to fetch explicitly. Choose a new file for each saved transform. Use `origami model --help` for commands.

[Notebook](../examples/portable/First_steps.ipynb) · [Live checks](../examples/portable/live.py) · [Receiver test](../examples/portable/routes.py) · [Engine status](ENGINES.md) · [Testing and other workflows](RELEASE.md) · [Migration](../CHANGELOG.md) · [Notices](../NOTICE.md) · [Safety](../SECURITY.md)

The original two-checkpoint comparison research API is available for existing local installations with calibration files. New users can use the portable API without them. There is no demonstrated general reasoning or speed advantage.
