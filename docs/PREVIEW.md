# Developer guide · 5.0.0

**A good first issue to investigate** is a change that helps one input and breaks another. Bring two or three paired examples, a separate probe and a case where you need the current behavior preserved. Compare ordinary generation, a simpler prompt change and the intervention. Record failures as well as successes.

| Need | Start here |
|---|---|
| See an activation edit without downloading a model | [Offline workbench](WORKBENCH.md) |
| Bring a checkpoint or attach a loaded model | [Setup](START.md) · [PyTorch attachment](AUTONOMOUS.md) |
| Test a guided intervention on a binary decision | [Practice, protect and confirm](CALIBRATION.md) |
| Diagnose label flips or veto a harmful change | [Sweep and selection](PORTABLE.md) · [Receiver checks](RECEIVER.md) · [Predictive control](PREDICTIVE.md) |
| Compare an answer with its source | [One generation, four readers](READOUT.md) |
| Fit a reader on a frozen model or fine-tune a separate copy | [Frozen compiler](PANEL.md#skip-the-fine-tunes) · [Seven-task notebook](../examples/benchmark/Multitask.ipynb) |
| Learn from verified attempts and compare a routed model with forced activation | [Evolve](EVOLVE.md) |
| Constrain a receiver repair across related prompts | [Invariant preservation](INVARIANTS.md) |
| Test a proposed training update before applying it | [Predictive preservation](PRESERVATION.md) |
| Review release checks or optional workflows | [Contributor checks](RELEASE.md) · [Engine status](ENGINES.md) |

The inference tools leave model weights frozen. The optional training notebook updates separate copies of the model. Your program supplies prompts, examples, source passages and task-specific validation. Direction learning uses paired examples. The reader includes prefit coefficients. The chat runtime can retain state across turns. Use independent sessions or raw session generation for isolated jobs. The portable generator uses greedy decoding, a maximum of 256 new tokens and a total context cap of 4,096 tokens or the checkpoint limit if smaller. Supply the model's intended prompt format for raw completions.

This is experimental software for local development. Keep generated outputs away from automatically executed actions. A restored distribution applies only to the checked prompt. Unsupported claims, citations to irrelevant text and wrong answers remain possible. The [evidence](EVIDENCE.md) does not establish a general intelligence or speed gain.

## Independent requests

For a plain baseline over separate tasks, supply fully formatted **completion prompts** to a portable session. Each call begins with that prompt alone. Keep one model loaded and close it after the batch. Start with a small checkpoint. The runtime estimates a default 24 GB weight limit, separate from activations, caches and temporary loading costs. Running a three-pair lab sweep adds 36 prompt reads. A reader comparison adds one generation plus local span scoring.

~~~python
import os
import origami

prompts = ["The capital of Italy is", "The capital of Japan is"]
with origami.from_pretrained(os.environ["MODEL"]) as m:
    for i, prompt in enumerate(prompts):
        before = m.work
        text = m.generate(prompt, max_new_tokens=32)
        used = m.work["generated_tokens"] - before["generated_tokens"]
        print(i, repr(text), used, "check completeness" if used == 32 else "")
~~~

A token count equal to the limit warrants a check for truncation. Validate every output independently, even if the model stopped earlier. For an instruction checkpoint, use its own chat template or the [chat API](AUTONOMOUS.md). A conversation can carry memory across turns. Call **bot.clear()** before an unrelated conversation. The name **autonomous** refers to the runtime’s local memory and control decisions. It does not verify generated code, run tools or complete a task on its own.

## Feedback that helps

Tell us the decision you were trying to make, which entry point you used, where you got stuck, what the plain model did and what changed with ORIGAMI. Include the version, Python and backend versions, device, model family, prompt budget and a minimal artificial reproducer. In a public report omit file paths, private text, exported traces, weights, credentials and server tokens. See [security guidance](../SECURITY.md) before sharing.
