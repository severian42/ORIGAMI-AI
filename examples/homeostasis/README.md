# Reproduce the NEXUS 1.1 longitudinal study

[User guide](../../docs/HOMEOSTASIS.md) · [Two-skill offline demo](demo.py)

Use a local Apple Silicon Mac with sufficient free memory and disk. The study used a 64 GB M4 Max, Python 3.12, MLX 0.32.5 and mlx-lm 0.32.2. Use a new private directory. The named inputs below are actual model directories. The scripts never upload records or publish models.

- `SMOL` points to the original HuggingFaceTB/SmolLM3-3B revision `a07cc9a0`.
- `NEXUS` points to the prior, rejected [NEXUS research copy](../nexus/README.md) of that model. This checkpoint carries the previous native matrix update. A new base cannot replicate its initial condition.
- `QWEN` points to Qwen/Qwen3-1.7B revision `70d244cc`.
- `ROOT` is a private folder with the pinned data files under `data/`. The optional download command fetches only public data. Check dataset rights before using them.

~~~sh
python -m pip install '.[apple,benchmark]'
ROOT="$HOME/nexus-long"
RUN="$ROOT/trajectories"
python examples/nexus/data.py "$ROOT" --download
python examples/homeostasis/panel.py "$ROOT/data"
~~~

The following commands run the entire schedule, including two additional always-advance controls. Allow substantial runtime. They write the selected fold and decision for every visit. Reusing the same command resumes a compatible interrupted run.

~~~sh
D=examples/homeostasis
python "$D/train.py" "$NEXUS" continuation "$RUN" "$ROOT/data"
python "$D/train.py" "$SMOL" original "$RUN" "$ROOT/data"
python "$D/train.py" "$QWEN" qwen "$RUN" "$ROOT/data"
python "$D/train.py" "$NEXUS" reverse "$RUN" "$ROOT/data"
python "$D/train.py" "$NEXUS" unconditional "$RUN" "$ROOT/data"
~~~

Run the independent evaluation only once all histories are frozen. Raw answers, task curves and late regressions stay in the private folder. `report.py` needs only the base package. The sibling NEXUS examples provide panel loaders and the previous benchmark.

~~~sh
python "$D/evaluate.py" "$NEXUS" continuation "$RUN" "$ROOT/data"
python "$D/evaluate.py" "$NEXUS" unconditional "$RUN" "$ROOT/data"
python "$D/evaluate.py" "$SMOL" original "$RUN" "$ROOT/data"
python "$D/evaluate.py" "$QWEN" qwen "$RUN" "$ROOT/data"
python "$D/evaluate.py" "$NEXUS" reverse "$RUN" "$ROOT/data"
python "$D/report.py" "$RUN"
~~~

The main comparison scores raw greedy responses on 192 held-out pairs across eight domains or task formats and 96 auxiliary copy and sum prompts. Four synthetic operational lessons and two inventory tasks accompany SST-2 and MRPC slices. The natural-language pairs are balanced by opposite label. They do not constitute minimal causal changes. Restricted ARC and COPA controls and the original NEXUS prompts are separate. The template tasks share vocabulary, and the models may already know public benchmark examples.

The sweep repeats an identical finite teaching set. A repeated exposure never counts as a new observation. The extra two trajectories were specified after observing many development rejections and before final scoring. They test whether continuous updates and retaining selected snapshots lead to different outcomes. No model is automatically selected for serving.
