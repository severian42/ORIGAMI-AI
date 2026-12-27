# NEXUS examples

[API and limitations](../../docs/NEXUS.md) · [Measured results](../../docs/NEXUS_RESULTS.md)

Run from the source checkout with Python 3.12 and an existing, original BF16 SmolLM3-3B directory. The benchmark used HuggingFaceTB/SmolLM3-3B revision `a07cc9a04f16550a088caea529712d1d335b0ac1`. Set `MODEL` to its local directory. Use separate private directories for experiments.

~~~sh
python -m pip install '.[apple,benchmark]'
python examples/nexus/demo.py "$MODEL" "$HOME/nexus-demo"
~~~

The full experiment needs seven pinned Parquet files. The download flag fetches only public GLUE, SuperGLUE and ARC data from Hugging Face. Omit it to verify an existing directory offline. Check the dataset licenses before use.

~~~sh
ROOT="$HOME/nexus-study"
RUN="$ROOT/run"
python examples/nexus/data.py "$ROOT" --download
python examples/nexus/study.py "$MODEL" "$ROOT/data" "$RUN"
python examples/nexus/live.py "$MODEL" "$RUN"
python examples/nexus/report.py "$RUN"
~~~

The study refuses to overwrite an existing run. Allow at least 12 GB of available disk space for histories, model export and temporary working files. `live.py` resumes completed generation files. Run `report.py` to recompute outcomes from the raw histories. Optional explanatory diagnostics use the same run and never select a checkpoint.

~~~sh
python examples/nexus/distinction.py "$MODEL" "$RUN"
python examples/nexus/recovery.py "$MODEL" "$RUN"
~~~

To reproduce the final audit and ordinary export check, run the following from the same shell. `examples()` supplies small free-generation guards. A blocked audit is a valid result. A directory marked `research_only` is never a promoted model.

~~~sh
PYTHONPATH=examples/nexus python - "$MODEL" "$RUN" <<'PY'
import sys, json
from pathlib import Path
from live import examples
from origami import ContinualLearner
run = Path(sys.argv[2])
tests = json.loads((run / "audit.json").read_text())["heldout"]
with ContinualLearner(sys.argv[1], run / "0-nexus") as model:
    result = model.audit(tests, protected=examples())
    print(result)
    model.export(run / "experimental", research=True)
PY
python examples/nexus/live.py "$RUN/experimental" "$RUN" --exported
python examples/nexus/report.py "$RUN"
~~~

Keep all runs local. The history stores prompts, answers, model projections and raw failures. SHA-256 checks catch accidental modifications. They are not signatures against a malicious writer. See `study.py` for the candidate grid and `report.py` for paired resampling.
