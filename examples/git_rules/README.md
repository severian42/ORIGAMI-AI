# Teach a model to write .gitignore rules

“Hide build directories everywhere” and “hide only the top-level build directory” need different rules. Git can distinguish `build/` from `/build/` by checking `src/build/output`. A filename called `src/build` should stay visible in both cases. The model proposes text. You supply the desired behavior. Git evaluates it in a disposable repository.

## Try the verifier without a model

Install the base package and Git, then run this in Python.

~~~python
from origami.evolve import GitVerifier

q = "Ignore build directories at any depth."
paths = {"build/app": True, "src/build/app": True, "lib/build": False,
         "README.md": False, "old.tmp": True}
with GitVerifier({q: paths}, existing="*.tmp") as check:
    assert check(q, "build/")
    assert check(q, "**/build/")
    assert not check(q, "/build/")
    assert not check(q, "*")
~~~

Use `verify=check` in `RSI.run` inside the context. Map the exact prompts for the teaching and practice splits. No test paths belong there. `probe(q, text)` returns the ignored paths, or `None` on malformed output. A process error or depleted budget stops the run. One instance handles one serial job.

## Run the complete comparison

Use this checkout with `python -m pip install '.[apple]'` on Apple Silicon. Set `MODEL` to a local LFM3-Omni text checkpoint. Each command needs a new output directory.

~~~sh
python examples/git_rules/train.py "$MODEL" runs/git --varied
python examples/git_rules/train.py "$MODEL" runs/exact --varied --method exact
python examples/git_rules/train.py "$MODEL" runs/teacher --varied --method supervised
~~~

Omit `--varied` for the smaller lesson. Use `--seed 73` for a second initialization. To port the exercise, change `omni_prompt`, backend and stop convention together. Validate the frozen stem skill before training.

- The varied exercise teaches 36 contrasting pairs and proposes answers for 12 new pairs over four rounds. Git judges the seed answers and practice attempts. Only verified, finished candidates passing Evolve's quality checks can enter rehearsal. The exact control uses the answer key. The teacher control skips discovery. All use 96 optimizer steps. Search and Git cost extra.
- The validation and release gates still require the canonical answers, including EOS, and protect an unrelated filename task. The Git comparison runs separately on withheld names and wording. No Git calls guide final decoding.
- Read `decision.json` for training cost, `manifest.json` for consistency checks, and `git.json` for behavior. The historical field `deployed` means the branch **tested for deployment**, even if refused. A failed audit exports no skill. `eligible` additionally requires improved Git answers and pairs, no newly lost requests and no invalid output. It is an invitation to review, never automatic approval. `git.json` is a separate application evaluation outside the RSI manifest.
- `false_ignores` and `missed` count path errors on parseable proposals. `invalid` includes unfinished output. A complete pair needs both scopes right. A good total can hide failures on exceptions.

Git supplies the matching semantics, not the user's intent. An incomplete set of paths can reward the wrong rule. For example, `/cache` and `/cache/` can both hide `cache/file`. This lesson probes a **file** named `cache` as a separate possible checkout to distinguish them. `git check-ignore` accepts hypothetical paths. When testing real files, put the file and directory in separate repositories. Use both positive and negative probes, protected prior behavior and independent projects before considering an edit.

Only short printable ASCII rule additions (up to 512 characters and 12 lines) and ordinary relative file probes are supported. The verifier fixes case sensitivity, ignores the user index and global excludes, and never executes proposed text. It models one root ignore file. Tracked files, nested ignore files, symlinks and platform-specific behavior need separate tests. This synthetic benchmark does not establish general language understanding. A deterministic template is a strong choice when requests already follow these formats.

## How to read the results

The model gets no Git feedback when answering final requests. We score those answers afterward with Git. Evolve separately checks the reference strings and protected skills before it can export an adapter.

For the larger exercise, repeat all three commands with `--seed 73` and fresh output paths. Compare `scores.original` and `scores.deployed` in `git.json`, then check `status` and `reasons` in `decision.json`. The supplied script runs the model arms. A separate handwritten parser in the evaluation used the known request templates to extract the name, scope and exception. It solved all 30 requests.

| Larger exercise | Seed 42 | Seed 73 |
|---|---:|---:|
| Frozen model | 2/30 | 2/30 |
| Supervised | 21/30 | 22/30 |
| Exact search | 21/30 | 24/30 |
| Git search | 25/30 | 20/30 |
| Git search, both variants correct | 10/15 | 5/15 |

All six candidates kept the 10 filename questions the original answered correctly out of 12. That is one narrow preservation test. None met the complete release criteria. On the smaller exercise Git search scored 10/30 and 8/30, behind supervised training at 13/30 and 14/30. The larger exercise changed several things together, including wording, data volume, rehearsal and training length.

**Follow the practice data.** In the larger Git run with seed 42, first-try successes on the same 24 prompts grew from 5 to 14 to 16 to 20. The archive held 7, 16, 22 and 22 verified examples. Evolve actually drew 0, 8, 24 and 24 archive rows. The first round trained entirely on the supplied teaching examples. The later rounds used the model's answers. Those counts alone cannot tell us whether self-generated examples beat more supervised training.

**One missing test changed the verdict on a rule.** The original probes accepted `/downloads` for “ignore the top-level downloads directory.” It also hides a regular file called `downloads`. A second possible checkout with that file distinguished the candidate from `/downloads/`. We added this case, reran the Git arms and rescored all methods. The best score fell from 26 to 25. The numbers above include the correction. We reused the panel for the fix, so treat it as a regression test. The prompts are synthetic and two seeds cannot establish a general advantage.
