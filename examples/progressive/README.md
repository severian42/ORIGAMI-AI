# A seven-lesson local assistant

Can yesterday's accepted revision make tomorrow's lesson easier? Compare three strategies from one checkpoint. [Frozen plan](PLAN.md) · [Results and limits](../../docs/PROGRESSIVE.md) · [API](../../docs/UNIFIED.md).

Use Python 3.12 in a new environment. Install the checkout with `python -m pip install '.[apple,benchmark]'`. For PyTorch substitute `hf` for `apple` and add `--backend hf` to train and evaluate. Results on a different backend need a separate directory. The flagship used Apple MLX and a dense, local Qwen3-4B model. Use an unused private directory outside the repository.

Supply a local [CLINC150 data_full.json](https://github.com/clinc/oos-eval) and [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue) train and validation parquet files. The builder uses the original row order, a seeded shuffle, and exact normalized prompt uniqueness. Record your model and data revisions. Public data here cover two narrow decisions. These results are not official leaderboard scores.

```bash
export MODEL=/path/to/Qwen3-4B
export STUDY=/path/to/new/private/study
cd examples/progressive
python build.py /path/to/data_full.json /path/to/train.parquet /path/to/validation.parquet "$STUDY"
python train.py "$MODEL" "$STUDY" pilot
for arm in evolve reset supervised
do
    python train.py "$MODEL" "$STUDY" "$arm" || exit 1
done
python evaluate.py "$MODEL" "$STUDY"
python score.py "$STUDY" > "$STUDY/results.json"
```

Use the same trusted files throughout. The pilot is a separate implementation check. The course file contains prompt pairs disjoint from the outside file. The run directory stores labels, raw generations, learned artifacts and per-lesson evidence. Never commit it. The evaluator checks the input digests and waits for all three completed selections. It reuses the frozen predictions across arms. Preserve the evaluation file for a single protocol. A changed protocol needs a fresh outside set.

```python
import os
from pathlib import Path
from course import bind

model, job, _ = bind(Path(os.environ["MODEL"]), Path(os.environ["STUDY"]), "evolve")
run = model.open_run(job)
print(run.report()["readiness"])
print(run.verify(replay=True))
run.workbench.write("progress.html")
```

Inspect the report before choosing deployment requirements. The experiment calls named skills directly. A caller that invokes the wrong reader can damage unrelated behavior. The separate fallback metric uses frozen answers for missing routes. The cross-skill check forces later approved native adapters onto earlier qualification queries before restoring the original skill. Never infer shared mastery from replay alone.

## SVG as an independently checkable output

The SVG lesson generates one short circle or rectangle element. The checker permits only bounded integer dimensions and compares the parsed geometry. No code, image fetches, scripts or rendering. This is also a small example of how to verify another generator's outputs without committing them.

```python
from origami.api import Verify
from origami.unified.visual import shape

def same_geometry(expected, actual):
    try:
        return shape(expected) == shape(actual)
    except ValueError:
        return False

circle = '<circle r="7"/>'
box = '<rect width="4" height="3"/>'
rows = [
    dict(id="radius", role="target", skill="circles", expected=circle,
         before='<circle r="5"/>', after=circle),
    dict(id="side", role="protected", skill="boxes", expected=box,
         before=box, after='<rect height="3" width="4"/>'),
]
print(Verify.artifacts(rows, check=same_geometry))
```

A literal boolean from an independent checker is required. Every target group needs a gain, every protected group needs an old success and neither can lose a previous success. This example only checks the supplied pairs.

## Exploratory checks after the main comparison

```bash
python fixed.py "$MODEL" "$STUDY"
python transfer_check.py "$MODEL" "$STUDY" /path/to/data_full.json
```

These use the last retained native SVG revision for every prompt. They stop if that is no longer the final approved native lesson. The first reuses the original panel. The second uses the remaining shopping utterances and fresh procedural prompts. These were designed after the first comparison and do not change its success criteria.
