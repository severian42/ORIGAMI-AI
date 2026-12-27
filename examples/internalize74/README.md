# Learn a preference from evidence, then unplug the evidence

Three stores of data may disagree about a customer's usual delivery method. The model needs to check past events before it can learn. This example uses fictional people, six file exports from four origins, two outcome checks and a small rank-one Evolve skill. No network or private account access is needed.

Install from this checkout with `python -m pip install '.[apple]'` on Apple Silicon or `python -m pip install '.[hf]'` for PyTorch. Use a dense local Qwen2.5-0.5B or SmolLM2-360M base. Run from the repository root in a private working environment.

~~~sh
umask 077
export HF_HUB_OFFLINE=1
MODEL=/path/to/local/checkpoint
BE=mlx    # or hf
RUN=$(mktemp -d)
python examples/internalize74/demo.py "$MODEL" --backend "$BE" --save "$RUN/preference.safetensors"
~~~

The trace shows the historical question, file references, opposing order outcomes and the validation decision. A rejected update leaves no new skill file. The short demo reloads the skill in the same process. For a **fresh process** use these two commands.

~~~sh
E=examples/internalize74
python "$E/confirm.py" "$MODEL" "$BE" "$RUN/new"
python -I "$E/dispatch.py" "$MODEL" "$BE" "$RUN/new/room/manifest.json" > "$RUN/new/answers.json"
~~~

`confirm.py` creates two independent courses of 16 new customers. It closes the investigator and deletes the temporary sources. The room contains an ordered customer list, identifiers, digests and any retained numeric skills. The expected answers and validation audit stay outside. `dispatch.py` imports no teacher, resolver or course. It exercises authorized default requests and refuses the three disallowed operation types. In production, protect your manifest separately from the skill file. Use trusted service permissions, freshness and account IDs. This example supplies these fields to test handling. It does not infer user intent from free text.

### Bring your own sources

Read the [file formats, verification contract and mathematics](../../docs/EVOLVE74.md). Replace the archive in `course.py`, the mapping from an off-target probe to a source question in `demo.py` and the external event and validation checkers. Replace the renderer and task authorization for your use case. Do not train on raw retrieved instructions.

### Reproduce the full stress test

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$E/sources.py" > "$RUN/source-control.json"
python "$E/questions.py" "$RUN/panel"
python "$E/study.py" "$RUN/study" "$BE" "$MODEL"
cp "$RUN"/panel/prompts*.json "$RUN/study/cold/"
python -I "$E/cold.py" "$RUN/study/cold" "$BE" "$MODEL"
python "$E/score.py" "$RUN/study" "$RUN/panel" > "$RUN/score.json"
~~~

Use a fresh directory for each run. Optionally give `questions.py` a second argument, a prior local Evolve 6.7 `external.json` panel with BANKING77 and CLINC150 pairs, to include the 128 extra unrelated prompts. They are omitted without that file. The eight customer phrasings, opposite questions, overrides and protected prompts are included either way. Batching and numerical precision can affect results.

The study-only scripts use private feature capture to match the engineering controls. They retain raw experimental vectors in local NPZ files, including rejected trials. Never deploy or redistribute them. The cold process scores the base and checked skill before it opens any comparator. Use the public `fit`, `save`, `load` and `recall` methods for applications. [Measured outcomes and limitations](../../docs/EVOLVE74_RESULTS.md).
