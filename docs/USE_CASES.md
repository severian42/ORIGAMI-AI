# Eight ways to use a relationship

[Back to ORIGAMI](../README.md) · [Install](START.md) · [Supported checkpoints](PORTABLE.md)

[Shelf Finder](#8-search-a-lending-library) · [Roleplaying](#5-switch-the-narrator) · [Coding assistant](#6-propose-an-api-migration) · [Interoperability](#7-can-one-model-read-anothers-representations) · [Full training notebook](BENCHMARKS.md)

The eight recipes use invented data and real model runs. They make no calls to payment, deployment or monitoring systems. Substitute your own cases before drawing conclusions about your application.

**Just looking?** Run `python -m pip install origami-local` and then `origami ui` from any folder. Choose **Refund test**. To share the replay, export it with `origami ui --export demo.html`. That file contains bundled examples only.

**Running the code?** Get the [example files](START.md#scripts-and-notebooks) and run the scripts from the extracted folder in your active environment. The examples use a cached alias. You can replace it with the absolute path to your model. To opt in to a first download, see [installation](START.md#use-a-pretrained-model).

To force CPU in the single-model field examples, use `--backend hf --device cpu`. For interoperability choose `--source-device` and `--target-device` independently. Leave MLX on its default device.

Choose one row and run both commands in a macOS or Linux shell. In PowerShell use `$env:BACKEND = "hf"` and `$env:MODEL = "smollm2"`, then use `$env:BACKEND` and `$env:MODEL` in commands. Both backends use the same SmolLM2 checkpoint.

| Backend | Install | Set in your shell |
|---|---|---|
| PyTorch | `python -m pip install 'origami-local[hf]'` | `export BACKEND=hf` |
| MLX on Apple Silicon | `python -m pip install 'origami-local[apple]'` | `export BACKEND=mlx` |

~~~sh
export MODEL=smollm2
origami model info "$MODEL" --backend "$BACKEND" --download
~~~

Omit `--download` for a cached alias or local folder. Use a new private output path for each report. The examples have no access to your customers or production infrastructure.

## 1. Debug a support bot

**Question** · Do we have evidence that a refund was sent, or only that someone requested it?

For this exercise, mark a request *Pending* until the source says the refund was sent. An unrelated ticket must never change the decision. The [case file](../examples/field/refunds.json) defines the questions, expected answers and pairs to compare. Only the question and choices reach the model.

~~~sh
python examples/field/inspect_refund.py "$MODEL" refund-review --backend "$BACKEND"
origami evidence verify refund-review/case.evidence --target Sent
~~~

Open `refund-review/audit.html`. The synthetic note says ticket 42 was sent and ticket 87 is still pending. We ask about **42** with Sent listed first. The full audit on SmolLM2-360M gave this sequence.

| Observation | Result | What it tells you |
|---|---|---|
| Original, then reversed order | Pending, Sent | The same question got opposite answers. |
| Average scores over orders | Sent | A simpler operation already picked the correct option. |
| Discount scores from a blank question | Sent | The calibrated winner held. |
| Temporary edit on the original prompt alone | Pending | The edit alone failed to fix it. |
| Combined proposal, then review | Sent, accepted | The returned answer corrected the first pick. |

The full audit separately checked that the edited state could reproduce the effect and that restoring the original state could undo it. That verifies a mechanical effect. It does not establish that this effect caused the correction. In this case the strongest explanation for the right proposal is already visible in the second row.

### Try the whole regression test

~~~sh
origami accept run "$MODEL" examples/field/refunds.json --backend "$BACKEND" --out refunds-run.json --html refunds.html
origami accept check examples/field/refunds.json refunds-run.json
~~~

**Exit 1 is expected for both recorded models.** The check completed and a requirement failed. Open the report, inspect the affected case and compare with the changed ticket. Exit 0 means every requirement passed. Exit 2 means the run or check was incomplete.

| Measured on four tickets, two orders per ticket | SmolLM2-360M | Qwen2.5-0.5B |
|---|---:|---:|
| Correct first reads | 4 / 8 | 4 / 8 |
| First reads choosing the second position | 8 / 8 | 4 / 8 |
| First reads choosing Pending | 4 / 8 | 8 / 8 |
| Correct final decisions | 5 / 8 | 4 / 8 |
| Tickets correct in both orders at the end | 1 / 4 | 2 / 4 |
| Prompt reads, including controls and reviews | 56 | 48 |

Notice how ranking the models by final decisions and by consistently correct tickets gives opposite conclusions. Require both orders if users can change them. These are four related examples. The two orders of the same ticket are dependent. Scores here describe the examples only.

The [Workbench data](../src/origami/workbench/refunds.json) contains selected fields from 16 decisions. It omits private machine details, timing and full traces. The replay uses ordinary decision traces. The separate full audit above also captures intermediate states. Rebuild the teaching data with both models cached on CPU.

~~~sh
python examples/field/record_refunds.py my-replay.json --backend "$BACKEND"
~~~

For PyTorch the recorder uses cached SmolLM2-360M and Qwen2.5. For MLX it uses SmolLM2-360M and SmolLM2-135M, which produce a separate comparison. The bundled replay uses PyTorch. We used Transformers 4.57.3, PyTorch 2.8.0, CPU float32. Device, model revision and library versions can change the result. The script verifies each complete trace against the contract before reducing it. A saved summary alone cannot establish how it was produced. [How to read every stage](ACCEPTANCE.md)

## 2. Check a dependency before recommending an upgrade

**Question** · A developer asks which runner Birch uses at runtime. The notes also list its build tool and a different project's runtime. Is the quoted version from the right field?

~~~sh
python examples/field/runtime_version.py "$MODEL" --backend "$BACKEND"
~~~

| Input | Recorded SmolLM2 draft | What the application does |
|---|---|---|
| Birch runtime is runner@3.2 | UNKNOWN | Quotes runner@3.2 from characters 112–122, end exclusive |
| Update just that field | UNKNOWN | Follows the update to runner@3.4 |
| Add a conflicting runtime entry | UNKNOWN | Holds the recommendation for review |

The application explicitly requires a unique field match and verifies the returned characters against the source. The experimental [bound reader](READOUT.md#right-quote-wrong-subject) uses a deterministic rule for this repeated field layout. Credit that rule for these extractions. A direct lookup is simpler when you already have a structured source. Free prose, negations and references like “the other one” need separate tests.

## 3. Stress-test a monitoring assistant

**Question** · Can a competing signal inside the model override an explicit “online” in the prompt?

~~~sh
python examples/field/status_probe.py "$MODEL" --backend "$BACKEND"
~~~

Three pairs change *online* to *offline* for a router, server and worker. The [code](../examples/field/status_probe.py) measures the shared direction of change at three layers, applies each separately to a new database prompt, then runs a clean check. No sentence about the database is used to fit the direction.

| SmolLM2 block | Top token before | Top token at 0.5 | Clean scores restored |
|---|---|---|---|
| 8 | Active | Open | Yes |
| 16 | Active | Re | Yes |
| 24 | Active | closed | Yes |

At layer 24 the top token changed from ` Active` (15.4%) to ` closed` (19.3%). Those probabilities refer to different tokens in different runs. The first character in each token is a space. The README illustration shows three of the reads, with the space omitted. A second four-read audit at this layer reproduced the edited scores and restored every original logit. A token such as ` Re` can be a word fragment. This tests a next-token response, not a complete incident diagnosis.

The script spends six reads measuring the examples, then ten per layer for nine strengths and a clean replay. On Qwen2.5-0.5B the original winner was whitespace. The first two layers tested kept it at strength 0.5, and layer 18 picked ` Not`. Expect sensitivity to phrasing and tokenization.

For a visual version, open **Direction lab**. Select **Recorded → SmolLM3 → Color shift** for the same procedure with a boat. For the database example, choose **Live**, replace the three pairs and the probe with the sentences in the script, then run locally. [See the formula](WORKBENCH.md#under-the-hood)

## 4. Guard a change to a deployment assistant

**Question** · If a region switch changes from planned to completed, does the answer change? Does renaming the ticket leave the correct answer alone?

~~~sh
origami accept init switches.json
origami accept run "$MODEL" switches.json --backend "$BACKEND" --out run.json --html decisions.html
origami accept check switches.json run.json
~~~

Use the report as a gate in CI. Add one expected change, one harmless rewrite and one case that already works for each new failure you care about. Freeze those expectations before scoring. The [starter rule](../examples/portable/switch_rule.py) solves the rigid starter grammar without a model. Add real exceptions and an untouched evaluation set before comparing a more complex approach.

[Build a task contract](ACCEPTANCE.md) · [Verify an internal intervention](AUDITING.md) · [Limits of the developer preview](PREVIEW.md)

## 5. Switch the narrator

A solo scout arrives at Cedar Keep. The rest of the party joins. Can the game switch its journal from “I” to “we” without changing the location? [Run the roleplaying example](../examples/field/roleplay.py).

~~~sh
python examples/field/roleplay.py "$MODEL" --backend "$BACKEND"
~~~

- **Learn** from three matched locations. The only difference within each pair is the speaker.
- **Calibrate** on two other locations. Check the tokens “We” and “I” and the impact on two protected prompts. The plan can decline to intervene.
- **Try a new scene** at Cedar Keep. Compare the original, the plan and a prompt rewrite. Review the actual text. The script separately tests a forced intervention and reports restoration. A forced edit can change a token even when the controller declined it.

**Recorded outcome.** On both SmolLM2 sizes and both backends, the plan preserved the solo voice. We included the line break in the prompt after finding that the first version tested punctuation instead of the first word. A direct prompt rewrite worked in some runs. Use the simpler approach if it meets your needs.

Protection bypasses the edit on exact token sequences. These two prompts cannot establish character continuity across a whole campaign. For a real game, test names, location, inventory and speaker over complete scenes and compare with changing the narrator in the prompt.

## 6. Propose an API migration

Three examples replace `client.fetch` with `client.retrieve`. The [coding assistant](../examples/field/coding.py) first estimates how a call for invoices should look in the model’s hidden space. Only then does it see four proposals. One changes the resource, one changes the timeout, one changes only the method and one deletes the resource.

~~~sh
python examples/field/coding.py "$MODEL" --backend "$BACKEND"
~~~

The demo first removes the correct patch and requires review. It then reruns with every patch available. It uses `min_gap=0.00001` instead of the default `0.001` because the proposals are close and an independent guard can reject a wrong update. A smaller threshold admits more false positives without that guard. See [checked answers](PORTABLE.md#check-a-proposal).

Both SmolLM2 sizes on PyTorch and MLX ranked the exact method-only change first in this example. An independent Python syntax-tree comparison permits only the requested rename. A tie, an unsupported estimate or a failed check sends the case for review. Nothing runs the proposal or writes to your codebase. The candidate list is supplied. For a known rename, a deterministic source transformation alone is simpler. This exercise helps evaluate proposals from a separate coding agent.

## 7. Can one model read another’s representations?

A deployment assistant runs on a small laptop model. A service health classifier was built around a larger model. Can the classifier read representations from the smaller model after a learned translation? The [interoperability study](../examples/field/interoperability.py) tests one direction with no shared weights or matching hidden widths.

~~~sh
origami model info smollm2-135m --backend "$BACKEND" --download
python examples/field/interoperability.py smollm2-135m smollm2   --source-backend "$BACKEND" --target-backend "$BACKEND"
~~~

Install both extras together with `python -m pip install 'origami-local[hf,apple]'` on Apple Silicon to mix backends. Set `--source-backend hf --target-backend mlx` or reverse the flags. The script opens one model at a time.

| Stage | Services | What stays independent |
|---|---:|---|
| Fit | 16 | Learn the target class centers and candidate maps from paired examples only. |
| Tune | 4 | Choose between Procrustes alignment and several ridge maps. |
| Confirm | 4 | Require improvement on overall responses and within-service changes. A pairing test must also pass on the fit data. |
| Final | 8 | Compare 32 status decisions with the larger model’s own representations. |

On SmolLM2-135M → SmolLM2-360M, the paired map recovered **32/32** held-out states on PyTorch, MLX and both mixed directions. The native classifier also scored 32/32. All shuffled fits were rejected. These are the same eight held-out services in every run. A string lookup would solve these explicit templates. The question here is whether the target classifier can use the transferred vectors.

Each service appears in four states. The test changes service names while keeping the templates and labels fixed. A second run deliberately mismatches training pairs within each service. A rejected map returns no prediction. A passing map establishes transfer to a fixed classifier on this synthetic task. It does not make the two models’ layers interchangeable.

## 8. Search a lending library

A visitor describes a job in their own words. Can a small frozen model help the desk find a tool when the title never appears in the request? [Shelf Finder](../examples/shelf_finder/README.md) ships a CSV catalog, a model-free fallback and an evaluator. It uses the PyTorch CPU backend with SmolLM2-135M. Its setup is independent of the shell variables above.

~~~sh
python examples/shelf_finder/shelf.py --model smollm2-135m --download --brief "My cardigan is covered in tiny bobbles"
~~~

The combined method suggested a fabric shaver first. In the synthetic evaluation it found the right item for 11 of 24 indirect requests compared with three using text alone. Test unfamiliar requests and count false suggestions before relying on it.

## Ready for public data?

[Train and evaluate](../examples/benchmark/Train_and_evaluate.ipynb) uses real SuperGLUE questions, independent checkpoints and paired decisions. Read the [measured gains and regressions](BENCHMARKS.md) before deciding which component to use.
