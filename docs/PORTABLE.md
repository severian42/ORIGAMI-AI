# Portable session guide

**New in 1.2** · [Find your model, inspect candidate scores and test a reversible edit](CALIBRATION.md).

Install [`origami-local` from PyPI](START.md) and choose your backend. The PyTorch examples below use the `hf` extra. For SmolLM2 on Apple Silicon with the `apple` extra, pass `backend="mlx"` explicitly. [Cache the model once](START.md#use-a-pretrained-model) before running offline.

## Choose a model

| Name | Weight format and implementation | Local evidence |
|---|---|---|
| smollm2-135m | HuggingFaceTB/SmolLM2-135M, Llama | PyTorch and MLX, including [full training](BENCHMARKS.md) |
| smollm2 | HuggingFaceTB/SmolLM2-360M, Llama | Transformers CPU and MPS, MLX |
| qwen2.5 | Qwen/Qwen2.5-0.5B | Transformers CPU and MPS |
| qwen3 | Qwen/Qwen3-1.7B | Transformers CPU and MPS |
| smol | HuggingFaceTB/SmolLM3-3B dense BF16 | MLX |
| lfm | LiquidAI/LFM3-1.7B-MLX-8bit | MLX |

The portable tests cover Transformers 4.57.3 and 5.27.1 with PyTorch 2.8.0. The combined Apple install uses the newer branch. Use Python 3.12 on Apple Silicon for that combination.

HF accepts dense Llama, Qwen2, Qwen3 and Mistral causal decoders with standard safetensors and tokenizers. Mistral has a tiny generated model test only. CUDA is implemented and untested on hardware. No GGUF, multimodal, arbitrary remote code, quantized HF or adapter-only directories. MLX also supports the [Omni text tower and compatible dense checkpoints](APPLE.md). For SmolLM2 use an explicit `backend="mlx"` on Apple Silicon. Auto selects PyTorch for that family. The [application examples](USE_CASES.md) accept either backend. Use the actual local folder when alias lookup is ambiguous. Auto-detection reads its config. Use one MLX session per process.

`origami.from_pretrained(name, backend="auto", device="auto", download=False, revision=None, max_weight_gb=24)` returns a context manager. With both backends installed, SmolLM2 aliases default to HF. With only the Apple extra, compatible local SmolLM2 folders and aliases use MLX automatically. Explicit backend requests take precedence. HF prefers CUDA then MPS then CPU. Force `device="cpu"` for compatibility. Use a pinned revision for an explicitly downloaded HF ID. Loading hashes local files. Budget for this full read on each open. Choose a smaller checkpoint if it fails the weight check. The limit is an estimate and excludes transient memory. The session caps total length at the smaller of the configured context and 4096 tokens, with up to 256 generated tokens.

## Read representations from a batch

Inspect `session.layers` for the available depths and `session.width` for the row size. Calling `session.states(texts)` returns the final token at the middle measured depth for each input. See [the runnable batch example](DEVELOPER_GUIDE.md#read-a-batch-of-hidden-states), [pooling details](API.md#choosing-a-layer-and-pooling) and [Shelf Finder](../examples/shelf_finder/README.md) for a searchable inventory.

## Reconstruct before choosing

~~~python
from origami import from_pretrained, Transform

def prompt(item, color):
    return f"The {item} is painted {color}. The color of the {item} is"

with from_pretrained("smollm2") as m:
    pairs = [(prompt(x, "red"), prompt(x, "blue")) for x in ("door", "box", "bench")]
    change = m.learn(pairs, protect=[(prompt("truck", "green"), prompt("truck", "yellow"))])
    q = prompt("boat", "red")
    try:
        target = m.reconstruct(q, change)
    except ValueError as exc:
        print("No reliable endpoint", exc)
    else:
        choices = [prompt("boat", c) for c in ("green", "blue", "white")]
        print(m.match(target, choices))
        print(m.generate(q, target=target, strength=.2, max_new_tokens=4))
    print(m.audit(q, change))
    checks = [(prompt(item, "red"), " blue", " red") for item in ("car", "house")]
    plan = m.select(change, checks, protected=["The capital of France is",
                                              "Two plus two equals"])
    print(plan.action, plan.reason, plan.reads, plan.trials)
    print(m.generate(q, plan=plan, max_new_tokens=4))
    print(m.work)
~~~

Use `change.save("color.origami")` once, then `Transform.load("color.origami")`. The file is installed atomically on filesystems with hard links. It holds three float32 directions and metadata. The vectors are read-only. For multiple steps, pass an ordered list to `reconstruct`. For independent evidence, add `also=[(other_prompt, other_change)]`. Invert a directed example with `change.reverse()`. A reversed mean direction need not undo a generated answer.

## What is being computed

At quarter, middle and three-quarter block outputs, record the normalized final-token state and the mean of unit token states. `measure` compares like with like. `rank` without a change compares pooled similarity. With a change it scores the alignment between the requested direction and each candidate's normalized displacement, weighted by coherence. Ties and insufficient separation abstain. Coherence describes agreement of examples after projection. It is not a probability.

For each layer, average the unit differences between normalized after and before states. Remove the span of protected differences using SVD and normalize the residual. A collapsed residual rejects the fit. This protects measured directions only. Each group accepts up to 64 pairs. Match punctuation and suffixes closely to reduce formatting shortcuts.

For normalized source x and unit direction d, the nonzero intersection of the ray x + t d with the unit sphere has t = −2〈x,d〉. A nonpositive t cannot identify a forward endpoint. Apply this in order for up to eight changes and up to eight reference paths. At each layer take the normalized mean of valid endpoints weighted by the weakest coherence along each path. This minimizes weighted squared chord error on the sphere. Reject if a layer lacks support or one minus the mean vector length exceeds the disagreement limit. Inspect `target.support` and `target.disagreement`. A geometrically consistent endpoint can still have the wrong meaning.

## Cost and failure policy

- One ordinary `generate` uses one prefill, followed by greedy cached decoding. A manual direction changes only the final prefill position at one selected block. Add the signed strength times the original norm, then restore that norm before casting. Absolute strength is capped at 0.8. The cap applies before renormalization. A target uses an additional unedited measurement to compute the bounded displacement. Caches are per call.
- `audit` uses four prefills and reports exact restoration and repeatability, Jensen–Shannon divergence in bits and the top token. `select` takes 1–8 disjoint calibration checks and 1–8 protected prompts. Each alternative must append one token without retokenizing the prefix. Reserve a separate transfer set. Default strengths are .15 and .30 at the middle layer. With `layer="auto"`, try middle, late, early at each increasing strength. At most four strengths. Total prefills equal (2 + trials) times the number of prompts. Include calibration when reporting cost.
- Default acceptance needs at least one newly correct target, the desired token first on all checks, no falling desired-versus-rival margins, average improvement of at least .1 logit, no protected first-token changes and at most .02 bits of drift on any protected prompt. The first passing trial wins. `goal="margin"` is a weaker diagnostic setting. A rejected plan preserves. Restoration failure closes the session and raises. The exact token sequences for protected prompts bypass edits under that plan. Paraphrases and later tokens have no such guarantee.
- `m.info` reports setup and profile. `m.work` reports prefills, prompt tokens, generated tokens and edit attempts. These are operation counts, not wall-clock or quality estimates. Serialize calls through the session. Close it after use.

## Check a proposal

A score gap tells you how far apart the top candidates are. It cannot tell you whether the right option was in the list. Use a local rule you trust, for example a schema check on a proposed data migration.

~~~python
ranked = model.rank(source, candidates, relation=change)
result = ranked.checked(lambda proposal: permitted(source, proposal))
print(result.proposal, result.disposition, result.reason)
if result.answer is not None:
    print("Passed the task check", result.answer)
~~~

The [complete shipment example](../examples/field/shipments.py) defines `permitted` and includes invalid pools. Run `python examples/field/shipments.py "$MODEL" --backend "$BACKEND"`. For a known schema change, a deterministic update alone can solve the task. This example tests how to constrain a learned proposal when a model is part of a larger workflow.

`rank` and `match` return proposals. Call `.checked(validate)` on either result. It checks only the proposed winner, never a runner-up. A refusal stays an abstention. A failed validation retains the proposed text for inspection and returns no answer. The validator must return a Python boolean. Exceptions propagate. These checks use no extra model calls unless your callback makes them. Keep unattended actions disabled until the rule covers your failure cases.

For a passage readout, `readout.checked(passage, validate_span)` first checks the exact offsets. Your `validate_span(passage, start, end)` must independently verify the requested subject and event. A name in the article may belong to a different prize. For a structured feed, match the span against the requested field in the correct record. For open text without a reliable verifier, keep the case for review. The Workbench's missing-evidence lesson uses a known example.

**Distinct evidence.** `change.examples` and `change.protected` count supplied rows. `unique_examples` and `unique_protected` count distinct tokenized pairs. Older files report `None` for unknown counts. `target.unique_support` counts distinct tokenized source and direction paths contributing at each depth. `support` includes repeats. Repeated constraints reweight a fit. Distinct strings can still be correlated. A single path gives nearly zero disagreement by construction.

**Checkpoint identity.** The HF loader checks tensor coverage before opening a session. A warning about missing parameters from an earlier session is reason to obtain a complete checkpoint and relearn the transform. Exact restoration compares clean runs on the current instance. Keep the runtime versions in `model.info` alongside a saved transform for cross-machine reproduction.
