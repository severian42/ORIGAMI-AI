# Teach a build bot with your own data

[Quickstart](../README.md#train-your-first-adapter) · [Prepare a file](LESSONS.md) · [Train in Python](DEVELOPER_GUIDE.md#train-from-python)

Install `python -m pip install -U "origami-local[evolve]"` in a fresh Python 3.11 or 3.12 environment. Use `origami evolve run --model smollm2-135m --download --check` to cache the model first, or use the same local model folder throughout.

**Try a second skill with no dataset download.** A CI bot should send a failed build for investigation even if the last build passed. Save this as `make_builds.py`. The source contains 64 builds with two possible outcomes each.

~~~python
from origami.evolve import prepare, save_lesson, validate

rows = []
for build in range(64):
    previous = "PASS" if build % 2 else "FAIL"
    for current, queue in [("PASS", " ready"), ("FAIL", " investigate")]:
        rows.append({
            "build": build,
            "log": f"Build {build}\nPrevious: {previous}\nCurrent: {current}\nQueue:",
            "queue": queue,
        })

lesson = prepare(rows, prompt="log", answer="queue", pair="build")
lesson["settings"].update(rehearsal="adaptive", step_projection=True)
print(validate(lesson))
save_lesson(lesson, "builds.json")
~~~

The importer uses **eight teaching rows** by default. Try `teaching_rows=32` in `prepare` or `--teaching-rows 32` in `origami evolve prepare`. This trades discovery for direct instruction and keeps the held-out panels unchanged.

~~~sh
python make_builds.py
origami evolve run --model smollm2-135m --lesson builds.json --check
origami evolve run --model smollm2-135m --lesson builds.json --out origami-runs/builds
~~~

After a pass, try a build outside the training set.

~~~sh
origami evolve compare origami-runs/builds --model smollm2-135m --text "Build 94\nPrevious: PASS\nCurrent: FAIL\nQueue:"
~~~

On one SmolLM2-135M run, the deployed answer was `investigate`. The adapter got **10/10 complete test pairs**. With routing it preserved 114/114 previously correct answers. Forced on everywhere, it lost 16. This is a synthetic wiring check. A real CI system should use the build status directly.

<details>
<summary><strong>Use a CSV or JSONL file instead</strong></summary>

Supply at least 48 distinct prompts. This example assumes `question`, `response` and `case_id` columns. Each ID joins exactly two prompts with different correct answers.

~~~sh
origami evolve prepare support.jsonl --prompt question --answer response --pair case_id --out support.json
origami evolve run --model smollm2-135m --lesson support.json --rehearsal adaptive --check
origami evolve run --model smollm2-135m --lesson support.json --rehearsal adaptive --out origami-runs/support
~~~

For independent rows, omit both `--pair case_id` and `--rehearsal adaptive`. Keep the [official evaluation split and your own protected skills](DEVELOPER_GUIDE.md#design-the-lesson) separate.

</details>

<details>
<summary><strong>Use a Hugging Face dataset</strong></summary>

This streams from the SST-2 training split and selects 128 examples. Each label is an integer. Supply label names in ID order. These independent reviews use individual scoring.

~~~sh
origami evolve prepare hf://stanfordnlp/sst2 --download --split train --prompt sentence --answer label --labels negative positive --template "Review: {text}\nSentiment:" --out reviews.json
origami evolve run --model smollm2-135m --lesson reviews.json --check
origami evolve run --model smollm2-135m --lesson reviews.json --out origami-runs/reviews
~~~

[How to score the official validation split](LESSONS.md#check-the-official-validation-split)

</details>

**Before using real data**, replace the bundled protection examples with behavior your users rely on. The [developer guide](DEVELOPER_GUIDE.md) shows how to do that, add a custom verifier and [send unsupported requests to review](DEVELOPER_GUIDE.md#serve-or-request-review).
