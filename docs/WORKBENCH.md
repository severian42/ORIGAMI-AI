# A tour of the workbench

## Live jobs in 5.0

`origami job ui lesson.json --model /path/to/local/model --out private-run` opens a live, loopback-only job window. It can start training. Use the [job guide](UNIFIED50.md) to prepare the file, verify decisions and export approved routes. The rest of this tour covers `origami ui`, including its recorded Evolve viewer.

## Training

**Evolve** opens a recorded 135M incident policy. Switch between the passed alert run and blocked inventory run. **Candidate validation** shows what the proposed update could do. **Kept validation** shows the retained model after the decision. Changing rounds only affects those two views and the attempt counts. **Final audit** uses separate prompts. **Force adapter on** asks what the same weights would have done without the switch. Lost counts previously correct responses that broke, even when the total rose.

Use **Open report** with [your own Evolve report](EVOLVE.md). The page reads aggregates locally. It cannot validate the provenance of an imported file, train a decoder or load an adapter. The Python loader checks the recorded decision and binds the weights to their report.

**Before an update** replays one [preservation run](PRESERVATION.md). Each button represents a proposed weight update. Coral marks a threat. Select a step and a watched row. Each bar shows the smallest lead of a required token over its strongest competitor along the answer. Left of zero means at least one token lost. Check the audit below for regressions beyond the watched prompts. The viewer reads local files and never runs training.

**Free generation** shows a selected 135M training run. The model wrote commands with no answer choices. Compare the independent audit with the training monitors. **Both prompts right** counts pairs where switching the active person or requested quantity changed the answer correctly in both directions. **Old answers lost** counts gross regressions. Use **Open report** for your own aggregate JSON. See [the training guide](GENERATION.md). Switch back with **Two choices**.

Open **Training** to follow four lessons on SmolLM2. Compare **Training monitors** with **Held-out audit**. In the final lesson, all six proposals failed the earlier-skill guard. Move the loss slider to see which recorded candidates could have passed. The slider leaves every weight and recorded score unchanged. **Open report** reads a local `save_report` file in this tab. **Replay SmolLM2** resets the view. [Train your own model](LEARNING.md).

[Receiver lab](SENSITIVITY.md) compares an exact donor swap with an optional learned edit. Use recorded examples or bring a local model. Run `origami ui --classifier /path/to/folder` to add a sequence classifier.

**New in 1.2** · [Find your model, inspect candidate scores and test a reversible edit](CALIBRATION.md).

**Interpreting evidence.** Live Direction lab requires distinct before/after pairs and a probe different from every example, including after tokenization. The reader action “preserve” keeps the draft. Always check that the quoted passage supports the requested subject and event. The Missing evidence preset contains a lesson specific to that passage.

Install with `python -m pip install origami-local` in a [fresh environment](START.md), then run `origami ui`. A browser opens on a randomly chosen loopback port. Use **origami ui --no-browser --port 8765** to open the printed address yourself. Stop the server with Ctrl+C. Export a shareable replay with **origami ui --export demo.html**. Choose a new filename. It embeds only the bundled demos, never the live session. Open it directly in a modern browser.

**Recorded** lets you try all five checkpoints offline. **Live** runs a checkpoint on your machine. Switch between the night and paper themes with the sun or moon button. Decorative motion respects reduced motion preferences. The sweep only plays when you start it.

## Start with a support ticket

The Workbench opens in **Direction lab**. Select **Refund test** for a recorded comparison. Both models got half of their first decisions right. Click **Swap order**. SmolLM2 follows the second position. Now choose **Refund sent**. Qwen2.5 still picks Pending. Open **Two tickets in one note** with Sent listed first and expand the decision details. SmolLM2 gets the answer right after review. The mean over both orders already picked Sent.

These are 16 recorded decisions from two checkpoints. They remain a replay even with a local checkpoint loaded. To run the cases on another model or view the full audit, follow [the support bot recipe](USE_CASES.md#1-debug-a-support-bot). Direction lab and Passage reader support Live mode.

## Follow one change

![SmolLM3 in Direction lab. Layer 27 changes the leading next token from red to blue at strength 0.5.](workbench.svg)

1. In Direction lab choose Recorded, SmolLM3 and Color shift. The pairs vary the color while keeping each object fixed. The probe has a different object.
2. On layer 27, move strength from 0.2 to 0.3. Press **Play sweep** to step through all nine measurements and return to your starting point. Click the chart or use the slider’s arrow keys to stop and inspect a step. Circles track the original winner. Squares track the strongest alternative across the sweep. The cards always show the actual winners, even if a third token takes the lead. Open **Inspect exact tokens** to see whitespace, IDs and probabilities. Try layer 9 at 0.5. The same examples give a different direction at each layer.
3. Click **Check the source** to open Boat color. This starts a separate unedited check. In Live, press Run locally again. The first edit never enters this prompt. On the recorded SmolLM3 run, the draft and all four readers answer red. Click **Try the direction** to return.
4. Compare with SmolLM2. Even a space can win. JSON contains token IDs, exact decoded strings, full-precision probabilities, input text and model work. View Python reproduces the procedure on your local checkpoint. Exact values can depend on the snapshot, numerical precision and backend.
5. Switch to Passage reader. Train schedule has a real answer in the passage. Missing evidence has none. Select a reader in the table to highlight its quote and inspect its offsets. The protected reader is selected first. An abstention leaves the passage unmarked. Preserve means the reader retained the answer. Agreement across all four readers can reflect a shared mistake. Check that the quote belongs to the subject of your question. The model draft is included even when a reader changes it. Each ranker sees the same draft. View Python shows the shared compare_readers call. [How source spans are chosen](READOUT.md)

## Bring a checkpoint

Use a trusted, compatible local folder with the appropriate [backend](PORTABLE.md). For example, install the HF extra and run **origami ui --model /path/to/checkpoint --backend hf** for PyTorch. With the apple extra use **origami ui --model /path/to/checkpoint --backend mlx**. Live opens with Custom checkpoint selected. Press Run locally. The model details below the buttons show the detected backend, device, depth and layers. Alternatively, the following explicitly fetches a small public model once. Check its license and available space first.

~~~sh
python -m pip install 'origami-local[hf]'
origami model info smollm2 --download
origami ui
~~~

Select SmolLM2 in Live. The built-in SmolLM2 choice uses PyTorch. For MLX, launch with the local model folder and `--backend mlx` as shown above. Paste one to six distinct pairs and a separate probe. Try the smallest change you can express. Keep a second set of probes where the answer must stay put. Change one thing at a time. Use [select and a plan](PORTABLE.md) to evaluate an intervention on independent calibration examples before generating with it.

Only Run locally invokes the checkpoint. The browser controls explore already measured results. Switching tabs keeps the current example and results in page memory. Editing a preset labels the working copy Custom inputs. A preset change resets the chosen example. Export before changing models or presets. Reload to clear the page. A live JSON export includes the checkpoint profile, never its folder path. One model is held at a time until unload, replacement or shutdown. No download fallback, checkpoint upload, hosted inference or session database. Keep the server on your own machine. See [data handling](../SECURITY.md).

## Under the hood

For each measured block, take the final prompt position from each pair. Let U normalize a vector to length one. The standard direction and intervention are

~~~text
d = U(mean over pairs of U(U(after) - U(before)))
edited = norm(h) * U(h + strength * norm(h) * d)
~~~

Here h is the original activation at the last prompt position of the new example. The library also supports projecting the average away from protected changes before its final normalization. Near-zero directions are rejected. Learn builds one vector for each sampled depth. In a single sweep only one depth is edited. Normalization preserves length up to floating-point error. The same strength across layers doesn't imply an identical angle or output effect.

[Direction](../src/origami/portable/direction.py) · [Backend write](../src/origami/portable/backend.py) · [Sweep](../src/origami/portable/session.py) · [Workbench recipe](../src/origami/workbench/recipes.py)

The sweep returns the top token at every strength from 0 to 0.8 in increments of 0.1. The chart tracks the initial winner and the other token with the highest peak across the sweep. Probabilities use the whole vocabulary. The lines can sum to less than one, and another token can win. A clean final read tests exact equality of the returned logit values against strength zero using NumPy array equality. A mismatch warrants investigation, including backend nondeterminism. A match cannot prove that unrelated capabilities are safe.

For the recorded three-pair examples, learning takes six prompt reads. Each sweep adds eight edited and two unedited reads. The UI measures three layers for 36 total reads. The reader uses one instrumented generation with extra span calculations and a previously fitted ranking profile. The counters exclude model loading, file hashing, CPU scoring, memory footprint and elapsed time. They are work counts, not latency estimates.

## If something looks odd

- **Live opens setup instructions** · A standalone export is replay-only. Run the installed server.
- **Missing weights** · Install the matching extra in the same environment as the CLI. Confirm local resolution with **origami model info smollm2** or use a local path. Do not use gated or untrusted files.
- **No movement** · Check the exact token IDs and the two probability curves in the export. Try a held-out phrasing and compare with a direct prompt change. A flat response is a result.
- **Input too long** · The UI caps each side at 256 characters, the probe at 512, the passage at 5,000 and the question at 400. Backend token limits also apply.
