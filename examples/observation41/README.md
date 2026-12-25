# Five lights and a hidden buffer

From a matching 4.1 source checkout in a virtual environment, run the following.

~~~sh
python -m pip install .
python examples/observation41/buffer_demo.py
~~~

A three-slot Python queue has eight possible states. You may push low, push high or reverse. Of five lights, two share a fresh random offset on every read. Look at either alone and you see a fair bit. Compare them at the same instant and their difference reveals the oldest entry.

The learner receives the button names, a price list and callbacks. It finds the relevant lights, learns the transitions and runs two tasks. The second asks whether at least two entries are high. Watch how the chosen experiments change even though the table of states stays the same. The demonstration checks each starting buffer and 243 compositions per task.

[Use your own measurements](../../docs/OBSERVATION41.md) · [Results, alternative explanations and failures](../../docs/OBSERVATION41_RESULTS.md)

## Reproduce the research runs

Use the installed package and run from the repository root. No downloads are needed after installation. The scripts write local raw observations and refuse to replace existing results. Allow roughly 100 MB.

~~~sh
D="$PWD/examples/observation41"
RUN="$(mktemp -d)"
echo "$RUN"
cd "$RUN"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$D/challenge.py" blind
python "$D/score.py" blind results.json
python "$D/check.py" .
python "$D/structure.py" blind structure.json
python "$D/conformance.py" . audit.json
~~~

- `challenge.py` runs the worker in a separate process with a metered interface. `blind/{index}-{noise}-{policy}.json` records individual runs. For development use `--dev` with a fresh folder. Do not treat the development systems as unseen.
- `score.py` checks the batch hashes and scores programs and diagnostic choices. `check.py` replays the receipts and verifies equivalence with a separate graph algorithm. Run with Python assertions enabled.
- `structure.py` repeats discovery without trusted labels and exhaustively compares the clean observable relationship and its dynamics, allowing a renaming of signatures.
- `conformance.py` is a separate, expensive post-study audit. It uses additional target queries. Its results do not affect any fit or primary score.

These simulators are safe to replay. Replace them with a controlled test fixture when investigating your own system. Never point experiments at irreversible live actions.
