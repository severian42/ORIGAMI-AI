# Contributor checks

From a clean checkout, build and validate both archives. The normalization step replaces local ownership and permissions on the generated source archive before distribution. Use a fresh environment and run the wheel from outside the repository. Run only local model commands with trusted weights.

~~~sh
python -m pip install build
python -m build
python tools/normalize_sdist.py dist/*.tar.gz
python tools/check_release.py dist
python -m pip install '.[full-test]'
HF_HUB_OFFLINE=1 python -m pytest -q tests
~~~

The full suite constructs four tiny random causal models locally. Five RC1 compatibility cases require the previous local calibration files and skip in a clean checkout. For the minimal tier install the wheel and pytest and run tests/test_portable.py, tests/test_intrinsic.py, tests/test_continuous.py and tests/test_release_engines.py. The simulated demo should recover coordinate 7 and all 48 test decisions. No checkpoint download or training data are required.

## Local acceptance

~~~sh
origami intrinsic demo
origami demo --explain
origami model list
python examples/portable/live.py smollm2
python examples/portable/routes.py smollm2
~~~

The final two commands need a local model. Use another supported alias to repeat. Compare actual text independently of the acceptance decision. Record unsuccessful edits and all calibration reads. An identity reconstructed from its own example is an algebra check. The separate boat example tests transfer.

## Compiler, inference and training

Install the compiler extra for the update. Use a fresh output directory.

~~~sh
origami learn examples/v04/teach.jsonl --update --out skill
origami ask examples/v04/request.json --attach skill --max-calls 0
origami train --help
origami legacy fit --help
~~~

The example answer should be cup. The compiler changes a separate capability. Use the studio training command for the existing local workflow. Legacy PyTorch LoRA experiments use the llm extra. The portable sessions do not alter weights.

## Provenance

Rebuild the bundled synthetic defaults with `python tools/build_defaults.py new.json` after installing full-test. The local reference used Python 3.12, torch 2.8.0, NumPy 2.3.5 and scikit-learn 1.8.0. Numerical libraries can change exact bytes. No research fit files are needed.

Before public distribution confirm license scope, attribution, intended package identity and a clean installation on another physical machine. The manual [release workflow](MAINTAINERS.md) defaults to build-only. Run the release checker again after every artifact change.

## Workbench acceptance

Include tests/test_workbench.py in the minimal suite. It opens a temporary loopback socket. From outside the checkout, export a new HTML file and open it offline. Verify SmolLM3 layer 27 at strength 0.5, switch to layer 9, follow Check the source to Boat color and return, move the slider, inspect Python, export JSON, check Missing evidence and resize to mobile. Then test **origami ui** with a cached model. Change a probe, run locally, check that editing invalidates stale results, run the reader and unload. See [the tour](WORKBENCH.md). Regenerate bundled demos only from the fixed artificial presets. Review diffs before accepting new measurements.
