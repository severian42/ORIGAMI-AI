# Learn a matcher from its answers

Can you replace a legacy filter when you can only try inputs and see whether they match? Run this from the 4.0 source checkout in a virtual environment. The base install with NumPy is sufficient.

~~~sh
python -m pip install .
python examples/identification40/local.py
python examples/identification40/commands.py
~~~

The first program treats Python's wildcard matcher as an observation service. It supplies no pattern to the learner. On our run the learner used 402 calls, inferred six states and accepted `uwv` while rejecting `uvw`. Try replacing `matches` with a resettable local simulator. A rejection is a valid result. Keep the original service if the program abstains.

The second program learns a kiosk and a level control, then asks the simulators what new phrases do. Compare the new mixed programs with previously working ones after each update. The samples are intentionally small enough to inspect.

## Reproduce the studies

Run the commands below from the same checkout with the installed package. The worker subprocess must be able to import `origami`. Use an empty output directory. No downloads or model weights are needed after installation.

~~~sh
D="$PWD/examples/identification40"
RUN="$(mktemp -d)"
echo "$RUN"
cd "$RUN"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$D/challenge.py" blind
python "$D/score.py" blind results.json
python "$D/check.py" .
python "$D/curves.py" waves curves.json
python "$D/commands.py" --save phrases.json
~~~

- `challenge.py` controls the simulators. `observer.py` runs separately, requesting sequences and receiving scalar replies. Check the individual JSON receipts in `blind`, indexed by system, noise condition and policy. They include the measured responses.
- `score.py` verifies the file hashes, draws disjoint evaluation sequences and scores every policy. `check.py` checks costs and outcomes, replays the integrated predictions with a second interpreter and checks finite equivalence separately. Run with Python assertions enabled.
- `curves.py` tests scalar functions missing from the default equations. `commands.py` covers cumulative vocabulary extension. The scripts refuse to overwrite study files.

See the [developer guide](../../docs/IDENTIFICATION40.md) and [results and limits](../../docs/IDENTIFICATION40_RESULTS.md). These are deterministic research fixtures. Build separate held-out cases before making decisions about your own system.
