# Self-auditing a frozen model

This experimental agent runs a short question through a local checkpoint, varies the answer order, makes one bounded activation edit and asks the same checkpoint to review disagreements. It leaves model weights alone. It is useful for testing a specific failure, such as an answer that follows the option letter when the options move.

[Reproduce an activation edit](ACTIVATION_AUDIT.md) with raw tensors, an independent NumPy calculation, and two next-block causal checks.

## Start here

Install from PyPI with `python -m pip install "origami-local[hf]"` for this Qwen example. See [installation](START.md) for Apple Silicon options. No checkpoint downloads occur. Replace qwen3 with your supported local folder or cached alias. Use the normal portable install instructions for Python and dependency versions.

~~~sh
origami-agent qwen3 "Jules finished before Ana. Ana finished before Sam. Who was last?" --choice Jules --choice Ana --choice Sam
origami-agent qwen3 "How many hours are in two days? Give only the number." --json
~~~

~~~python
import origami

with origami.autonomous("qwen3") as bot:
    r = bot.reflect(
        "Jules finished before Ana. Ana finished before Sam. Who was last?",
        ["Jules", "Ana", "Sam"],
    )
    print(r.draft, r.answer, r.action)
    print(r.trace.get("review"), r.work)
~~~

Each reflection starts fresh, even when the runtime has chat history. For an unattended batch, run origami-agent qwen3 --batch with one JSON object per line on standard input. Each line needs a question and may contain an id and a choices array. Each response includes a trace. Treat output as sensitive. The agent cannot execute text, access files from a prompt or call external tools.

## What actually makes the decision?

1. **Draft.** Supply two to four distinct single-line choices. Scores are restricted to the next-token logits for the available letters. With no choices, the checkpoint drafts two short answers using different prompts. The first line of each greedy continuation is retained, up to 12 tokens per generation. Agreement skips the intervention. An empty or oversized draft causes abstention.
2. **Inspect.** Present every cyclic rotation of the candidate list. Map the logits back to their original answer identities. Repeat with the question replaced by an ellipsis. A generic preference for a particular candidate can survive even without the question. The controller subtracts 35% of that prior from the order-averaged scores.
3. **Construct.** At three depths compare the last prompt state of the first ordering with the average normalized state across rotations. Project that contrast onto the tangent plane at the first state. Reduce the component explained by the question-free rotations using a regularized Gram solve. Choose a depth by residual size, retained fraction and a preference for later layers. These are heuristic settings.
4. **Intervene.** Add the recovered direction to the last prompt state at one block with relative strength capped at 0.16. Preserve the old norm up to floating-point rounding. Observe the change at the final block and the effect on the label logits. The effect contributes at most 0.4 logit units of pairwise difference to the controller. A clean replay must reproduce the unedited full logits exactly. Failure raises an error. This checks the same prompt immediately after intervention.
5. **Review.** When the candidate changes, the same frozen checkpoint receives the question, disputed options, layer number, measured final-state movement and which candidate the temporary edit relatively favored. It compares them in both orders. It must favor the revision on average or the draft stands. This decision uses a brief report of the measured state. The model never has unrestricted access to its tensors. There is no correctness oracle.

Review is enabled in Runtime.reflect. Pass review=False or --no-review to use only the first-stage controller. Session.reflect always runs just that first stage. An edit may be skipped for a negligible contrast. A controller margin below 1e-7 abstains. The initial label read breaks ties by first position. The agent can confidently get both drafts wrong. Free-form answers may be clipped. Use short tasks and independent verification.

## Reading the trace

- **scores, null_scores** contain centered label logits aligned to candidate identity. **balanced** averages across orderings. **calibrated** subtracts the partial prior.
- **profile, retained, layer, strength** describe the choice of a hidden-state edit. **drift** contains distances between unit states at the three measured sites and the final block. The observation at the intervention site is taken before the edit.
- **edited_choice** is the native restricted winner on the edited prompt. **winner** is the controller’s proposal before model review. **answer** is the returned text. They can differ. **review** appears only on disputed decisions.
- **work** includes actual prefills, tokens, edits and time. For k supplied choices expect 2k + 2 prompt evaluations for the controller, two more on review. A free draft pair adds two generations. A supplied-choice decision does not decode a continuation. Zero generated tokens does not mean zero work.
- **compare=True** or **--compare** adds two alternative interventions, a clean replay and two reordered retries on the intervention path. These extra checks never select the answer. Compare a simple prompt, order averaging and no change before using this in a real workflow.

## Compatibility

The standard [portable paths](PORTABLE.md) support the local HF and MLX backends. Two additional opt-in CLI paths cover selected local text towers for this experiment. Pass an actual checkpoint directory. Only text input is supported.

| CLI backend | Scope |
|---|---|
| text-mlx | Selected single-file MLX 8-bit LFM2, LFM2-VL and LFM3-Omni layouts |
| text-hf | Apple MPS, dense Idefics3, Gemma4, LFM3 and SmolLM3 layouts with a compatible Transformers version |

These paths are for this agent only. A successful intervention does not establish generation quality, long-context behavior, image or audio support. Arbitrary remote model code, GGUF and custom diffusion decoders are outside the packaged agent.
