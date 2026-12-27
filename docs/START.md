# Get started with ORIGAMI

**New project?** Follow the [local runtime quickstart](../README.md#train-your-first-adapter) or use `origami runtime init course.json` after installing `origami-local>=9.0.0`. [Course guide](RUNTIME.md) · [Forge](../examples/forge/README.md).

**[Evolve 6 · Continual jobs](EVOLVE60.md)** · Local alpha. Start with `origami job init lesson.json --continual` or `EvolveJob.continual`. Try scenario review, private adapter inheritance and per-request validation. [Measurements and limits](EVOLVE60_RESULTS.md).

[Developer guide](DEVELOPER_GUIDE.md) · [API reference](API.md) · [Python signatures](SYMBOLS.md)

**[Run an Evolve 5.0 job](UNIFIED50.md)** · For a local model and several skills, install `origami-local[hf]` for PyTorch or `origami-local[apple]` for MLX. Run `origami job init lesson.json`, then `origami job inspect lesson.json`. Follow the guide to try the live Workbench, [map your own records](UNIFIED50.md#try-your-own-data-without-a-model) or deploy a verified skill.

**[Train your first skill](LESSONS.md)** · Install `python -m pip install -U "origami-local[evolve]"` for local adapter training, Hugging Face datasets and offline reports. No checkout needed. For a recording only, start below.

[PyPI package](https://pypi.org/project/origami-local/) · [Live model](#use-a-pretrained-model) · [Local weights](#already-have-weights) · [Examples](#scripts-and-notebooks) · [Troubleshooting](#troubleshooting)

For the single-adapter workflow, [train the bundled alert example](../COOKBOOK.md#train-your-first-adapter) and then [compare the adapter with the frozen model](INTEGRATION.md). The Python session needs `[evolve]` or `[apple]`. The recording below needs only the base install.

## Install and open the Workbench

Use Python **3.11 or 3.12**. If you have an active virtual environment, skip to the two install and launch commands below. The package name is `origami-local`. The command and Python import are both `origami`.

**macOS or Linux**

~~~sh
python3 -m venv .venv
source .venv/bin/activate
~~~

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

**In the activated environment, on any platform**

~~~sh
python -m pip install --upgrade origami-local
origami --version
origami ui
~~~

Open **Training → Evolve** to compare a passing and blocked adapter. For a reversible activation edit, open **Direction lab → Recorded → SmolLM3 → Color shift**. Try strength **0.5** at layers **27** and **9**. The same prompt gets two different top words. The recording includes the original scores and a clean replay. No model weights or API key needed. Press **Ctrl+C** in the terminal to stop the server.

| I want to… | Run |
|---|---|
| Replay two training decisions | `origami evolve demo` |
| Write an editable starter | `origami evolve init lesson.json` |
| Confirm the installed version | `origami --version` |
| Check that Python sees the same package | `python -c "import origami; print(origami.__version__)"` |
| Try the synthetic recovery test | `origami intrinsic demo` · expect band 7 and 48/48 decisions |
| See a compiler decision | `origami demo --explain` |
| Share the bundled replay | `origami ui --export demo.html` · choose a new filename |
| Find local checkpoint candidates without loading weights | `origami model discover` |
| See which model backends are installed | `origami model list` |

The recorded Workbench and base demos run offline once installed. See the [Workbench tour](WORKBENCH.md) for the refund and missing-evidence exercises.

## Use a pretrained model

Choose one of the two blocks. Each installs the base tools as well. These commands explicitly allow a first download of [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) from Hugging Face. Omit `--download` to require a cached copy. For files already on disk, [use their folder](#already-have-weights).

### PyTorch and Hugging Face

~~~sh
python -m pip install "origami-local[hf]"
origami model measure smollm2 "The server is online." "The server is offline." --backend hf --download
~~~

PyTorch selects an available device. Add `--device cpu` to force CPU. After the download, run `origami ui`, choose **Live → SmolLM2**, and press **Run locally**.

### MLX on Apple Silicon

[Train on the original LFM3-Omni folder, serve a verified adapter and run the batch agent](APPLE.md). Use `[apple]` alone for the native path or `[apple,data]` for Hugging Face datasets.

~~~sh
python -m pip install "origami-local[apple]"
origami model measure smollm2 "The server is online." "The server is offline." --backend mlx --download
~~~

Use `apple` when installing and `mlx` when selecting the backend. SmolLM2 defaults to PyTorch if you omit the backend. To run this model in the live Workbench with MLX, use a [custom checkpoint folder](#already-have-weights).

### Inspect the result

The CLI prints JSON. For SmolLM2-360M, look for layers `8, 16, 24`. The `last` scores compare final-token vectors. The `pooled` scores compare representations averaged over tokens. High cosine similarity can coexist with opposite meanings.

In Python, try the following after running the matching command above. Set the backend to match your installation.

~~~python
import origami

backend = "hf"  # "mlx" on Apple Silicon with the apple extra
with origami.from_pretrained("smollm2", backend=backend) as model:
    change = model.learn([
        ("The lamp is red.", "The lamp is blue."),
        ("The bench is red.", "The bench is blue."),
    ])
    result = model.rank(
        "The boat is red.",
        ["The boat is green.", "The boat is blue."],
        relation=change,
    )
    print(result.answer, result.reason)
    print(model.work)
~~~

An answer of `None` means the model did not separate the choices. A winner is a proposal. Use a [task check](PORTABLE.md#check-a-proposal) before acting on it. Try a [reversible edit](FIELD_GUIDE.md#try-a-reversible-edit-in-python) next.

## Already have weights?

Install the appropriate extra above and replace the example path with a [supported checkpoint](PORTABLE.md#choose-a-model) containing the config, tokenizer and complete safetensors weights. Use a trusted local folder. These commands never request a model download.

**PyTorch**

~~~sh
origami model info "./my-model" --backend hf
origami ui --model "./my-model" --backend hf
~~~

**MLX**

~~~sh
origami model info "./my-model" --backend mlx
origami ui --model "./my-model" --backend mlx
~~~

Choose **Live → Custom checkpoint** and press **Run locally**. `--model` for the Workbench takes a folder, even if you used an alias with the CLI. The info command checks files and loads the weights. Larger models can take time before the first output. Already have a model in memory? [Attach an existing PyTorch model](AUTONOMOUS.md).

## Scripts and notebooks

The installed wheel includes the Python API, CLI and Workbench. To use the paths starting with `examples/`, [download the repository ZIP](https://github.com/severian42/ORIGAMI-AI/archive/refs/heads/main.zip), extract it and open a terminal in the folder containing `examples` and `pyproject.toml`. Keep your environment active. There is no second package install. For a prior stable snapshot, [get the v1.3.0 source](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v1.3.0.zip).

**No model needed**

~~~sh
python examples/benchmark/verify_panel.py --archive
python examples/benchmark/scale.py demo --out panel.html
~~~

Open `panel.html` to explore the [seven-task results](PANEL.md). The archive check validates published aggregates. Recomputing per-example outcomes requires your own run.

**With the model cached above**

~~~sh
python examples/field/coding.py smollm2 --backend hf
python examples/field/shipments.py smollm2 --backend hf
~~~

For MLX, change both occurrences of `hf` to `mlx`. Each example includes a case where the right answer is absent. [More recipes](USE_CASES.md)

**First notebook**

~~~sh
python -m pip install jupyterlab
jupyter lab examples/portable/First_steps.ipynb
~~~

To use only this notebook, [download First_steps.ipynb](https://github.com/severian42/ORIGAMI-AI/raw/main/examples/portable/First_steps.ipynb) and open it in Jupyter. The first exercise uses only the base package.

## More install options

| Goal | Command |
|---|---|
| Upgrade the base package | `python -m pip install --upgrade origami-local` |
| Pin the 1.3 release | `python -m pip install "origami-local==1.3.0"` |
| Use both backends on Apple Silicon | `python -m pip install "origami-local[hf,apple]"` |
| Fit the assignment compiler | `python -m pip install "origami-local[compiler]"` or use `[apple]` with `backend="mlx"` |
| PyTorch adapter training | `python -m pip install "origami-local[llm]"` |
| [Training notebook](PANEL.md) with PyTorch | `python -m pip install "origami-local[hf,benchmark]" jupyterlab` |
| [Training notebook](PANEL.md) with MLX | `python -m pip install "origami-local[apple,benchmark]" jupyterlab` |

The live inference CLI calls the PyTorch backend `hf`. The training runner calls it `torch`. Use a separate environment for `llm` or `full-test`, which require Transformers 4.x. The combined Apple stack uses Transformers 5.x.

**Contributing?** Install your working tree from its root with `python -m pip install -e ".[test]"` in a separate environment. See [contributor checks](RELEASE.md).

## Installing offline

On a connected machine with matching OS, architecture and Python version, download the wheel and its dependencies. Copy the resulting `wheelhouse` to the offline machine.

~~~sh
python -m pip download --only-binary=:all: -d wheelhouse "origami-local==1.3.0"
~~~

On the offline machine, run this from the directory containing `wheelhouse`.

~~~sh
python -m pip install --no-index --find-links=wheelhouse "origami-local==1.3.0"
origami intrinsic demo
~~~

For a Transformers install, use `"origami-local[hf]==1.3.0"` in **both** commands. Model weights are separate. Bring a compatible local folder for live inference.

## Troubleshooting

| Symptom | What to check |
|---|---|
| `origami` command missing | Activate the environment where you installed it. Check `python -m pip show origami-local`. On Windows you can invoke `.\.venv\Scripts\origami.exe ui` directly. |
| Wrong import or an older research preview | Check `python -c "import origami; print(origami.__file__)"`. Start a clean environment if another distribution or a local `origami.py` shadows the package. |
| Terminal says `no matches found` | Quote the entire package name including any brackets, as in `"origami-local[hf]"`. |
| Browser did not open | Run `origami ui --no-browser` and visit the printed local URL. |
| No checkpoint found | Use a supported folder or run the matching model command once with `--download`. Installing the package alone never downloads weights. |
| Missing Torch on a Mac with MLX | Use `--backend mlx` or `backend="mlx"` for SmolLM2. |
| Missing parameters | Get a complete checkpoint before retrying. A partial model can invalidate saved transformations. |

[Supported models](PORTABLE.md) · [Acceptance tests](ACCEPTANCE.md) · [Auditing](AUDITING.md) · [Engine status](ENGINES.md) · [Safety](../SECURITY.md)
