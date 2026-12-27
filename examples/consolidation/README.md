# Reproduce the NEXUS 1.2 study

See the [developer guide](../../docs/CONSOLIDATION.md) for the input format, a CPU-only example, retention criteria and limitations. Use a trusted local checkout, an Apple Silicon Mac with ample memory and disk, and a fresh private output folder. No network service is required during training.

## Small example

~~~sh
python -m pip install '.[apple]'
python examples/consolidation/demo.py "$MODEL" "$HOME/demo-nexus12"
~~~

The demo uses 16 teaching families over two short rounds. It checks score replay, restoration and reloading. It can preserve the original model after both rounds. This is a wiring test.

## Full study

Use `SMOL` for the **prior merged NEXUS 1.1 research copy** of SmolLM3-3B and `QWEN` for Qwen3-1.7B, revision `70d244cc`. Both must be dense tied models. The original public SmolLM3 checkpoint starts from different weights. The study's earlier research copy is private. You can reproduce the workflow with your own models. Model files, datasets and training outputs are excluded from this package.

The optional prior-task regression checks in this study use the same pinned public inputs as [NEXUS 1.1](../homeostasis/README.md). Use the earlier download instructions if you do not already have them. The model-independent teaching examples are generated locally. The benchmark reads only the local dataset folder.

~~~sh
python -m pip install '.[apple,benchmark]'
D=examples/consolidation
RUN="$HOME/nexus12/study"
DATA="$HOME/nexus-long/data"
python "$D/train_study.py" smol "$SMOL" "$RUN"
python "$D/train_study.py" qwen "$QWEN" "$RUN"

python "$D/audit_study.py" smol "$SMOL" "$RUN" "$DATA"
python "$D/audit_study.py" qwen "$QWEN" "$RUN" "$DATA"
python "$D/recount.py" "$RUN"

# Separate in-sample diagnostic on the training set
python "$D/fit_check.py" smol "$SMOL" "$RUN"
python "$D/fit_check.py" qwen "$QWEN" "$RUN"
~~~

The two training commands together cover 14 paths. Run them serially. Each path has 256 proposed optimizer steps and four opportunities to retain changes. The full protocol shares a frozen prefix within a seed. The matched batches contain 36 labelled rows, including rehearsal and extra practice. A rejection still costs training compute. The standard control uses plain cross entropy, uniform extra practice, and accuracy-based selection with identical live protection. The four diagnostic controls change the extra practice, the family penalty, the acceptance gate or the grouping inside the penalty. One-round development calibration at seed 73 compared learning rates 0.00024 and 0.00048 for both systems. The chosen rates are in `train_study.py`.

The primary endpoint counts cases correct under all 14 prompts. There are 24 pickup scenarios each with two matched sets of identifiers. The 16 room-booking scenarios in each condition are a changed setting with the same syntax. Each scenario has opposite answers, two ways to phrase a request, a role swap, an irrelevant cue, a transfer, competing queries and a clarification check. Reused previous prompts, small SST-2 and MRPC slices and restricted QA assess regression. Synthetic prompts, correlated templates and repeated training examples severely limit extrapolation.

The scorer verifies every training history and recomputes the live outcomes. It writes `report.json`. Task and control flags stay available for paired analyses. The bootstrap resamples the 24 pickup cases, retaining their names and seeds together. No checkpoint should be selected using these test outcomes. `fit_check.py` separately scores exact canonical token sequences on training rows. Never count those as generalization.
