# Autonomous Runtime

For independent completion requests, use **reply(prompt, chat=False, max_new_tokens=...)** with your own formatted prompt and **clear()** between unrelated jobs. The limit is 256 new tokens per call. [Plain batch example](PREVIEW.md#independent-requests). The action **preserve** means the runtime left generation alone. It says nothing about correctness or completeness.

~~~python
import origami

with origami.autonomous("qwen3", cache_bytes=0) as bot:
    for prompt in ("Two plus two is", "Three plus three is"):
        bot.clear()
        reply = bot.reply(prompt, chat=False, max_new_tokens=16)
        print(reply.text, reply.action, reply.control["stop_reason"])
        if reply.control["stop_reason"] != "eos":
            print("Hold this result for review")
~~~

For **reply**, stop_reason reports **eos** on an end token, **limit** on budget exhaustion, **clarify** for a conflict with no decoding, or **other** for another early stop. **token_ids** is the final attempt’s exact sequence including any end token. Treat it like the generated text. Work counts also include discarded retries. The shorter **chat** and **generate** calls return text. Use **bot.last** to see the trace. A clean stop does not validate an answer.

This is an opt-in, local conversation runtime for the five [portable checkpoints](PORTABLE.md). It infers links, records user revisions, observes the receiver and chooses how to use evidence. It cannot guarantee a correct answer. Start with one private session per conversation.

~~~python
import origami

with origami.autonomous("qwen3") as bot:
    bot.chat("The project lead is Nia. Nia lives in Oslo.")
    print(bot.chat("Where does the project lead live?"))
    bot.chat("Correction: Nia lives in Turin.")
    print(bot.chat("Where does the project lead live?"))
    print(bot.last.evidence, bot.last.action, bot.last.work)
    print(bot.last.observations)
    bot.clear()
~~~

The shortcut `origami.from_pretrained("smol", autonomous=True)` creates the same default runtime. Use `origami.autonomous("lfm", cache_bytes=0)` to disable cross-request reuse. Ordinary portable sessions retain their original behavior. Supply a trusted local model or cached HF ID. See the [installation matrix](START.md). Run `origami model chat smollm2 --trace` for JSON per line. Use /reset for a new conversation and /quit to end. CLI flags include --no-cache, --rerank, --steer and --max-new-tokens.

## Integrate an existing model

~~~python
# model is an already loaded Hugging Face PyTorch decoder in evaluation mode.
with origami.from_torch(model, tokenizer) as bot:
    result = bot.reply(user_message)
    print(result.text, result.control)
~~~

Supported PyTorch families are listed in the portable guide. Use a single device and exclusive access. Do not train, swap weights, change the tokenizer, install concurrent hooks or call the borrowed model elsewhere while attached. The runtime leaves model parameters, mode and ownership with the caller. Its transforms are session-bound. For MLX, load a supported directory through `autonomous` or wrap a portable session using `origami.Runtime(session)`. The wrapper borrows that session. This is a text API. It does not implement the full Transformers tensor generation signature or attach to an external server's cache.

## Live corrections and candidate ranking

~~~python
with origami.autonomous("smollm2") as bot:
    bot.remember("The export feature is planned.")
    bot.remember("Update: The export feature is available.")
    bot.remember("The search feature is planned.")
    bot.remember("Correction: The search feature is available.")
    answer = bot.choose("The backup feature is planned.",
                        ["The backup feature is delayed.",
                         "The backup feature is available."])
    print(answer.answer, answer.order, answer.reason)
~~~

- The application can pass live strings from users, tools or a trusted record feed. Only submit observations the user has approved. `remember` skips generating an assistant reply. `chat` recognizes leading assertions and separates a trailing question. `generate` uses a plain completion prompt, without automatically recording it. `reply` returns the response and trace. Raw completions use `chat=False`.
- The engine infers relations through overlapping terms, bridges, repeated wording and optional native query alignment. Sentence splitting and revision cues are English heuristics. A stated correction with one recognizable field replaces the previous field. Near-duplicate wording can also link a revision. Ambiguous active values for a recognized field trigger clarification. Check `records()` and use `correct(text, record=id)` when the intended link is ambiguous. Neither recognition nor conflict detection is exhaustive.
- Each record stores a native profile at three depths. Online learning uses observed before and after states. The default ranking averages those normalized-state differences, scores new displacements at three depths and abstains on insufficient separation or support. Candidate text is supplied by the application. The optional `policy="guarded"` uses coherence weighting and checks a reconstructed endpoint when feasible. An outward ray falls back to direction-only ranking. Inspect the reason. The caller decides how to use a ranking. It does not certify an event happened.
- Chat uses a graph of the active observations and selects up to two supporting records by default. Set top_k from 1 to 12 when additional references are necessary. `geometry=True` additionally scores centered hidden states against the question. Keep this experimental. `steer=True` allows a narrow causal trial only for a completion ending in the corrected field. A supported one-token correction, a stale baseline and an unrelated observation are required. The runtime tests bounded edits, a reversed edit, protected top-token stability, divergence and restoration. It verifies the resulting first token again. No free-form factual guarantee follows. The default never writes activations.
- `last.action` distinguishes preserve, recall, clarify and intervene. Three native layer traces summarize prompt-end norm, final cosine and maximum adjacent drift across executed generation positions. They do not interpret reasoning. Summaries include the prompt position and the inputs predicting subsequent tokens. They do not include a new pass over the last generated token. Memory stores user evidence. The last completed turn can inform pronoun follow-ups. Assistant output is never used as a correction label.

## Cost, scope and controls

Every new observation requires a prefill. Native reranking may add one query read. Cached snapshot reuse requires identical prefix tokens, including positions. Selected evidence forms the prefix. Revision or eviction clears stale snapshots. CPU/CUDA/MPS use cloned Transformers caches and MLX also preserves convolutional state. There is no arbitrary token deletion or position surgery. Bounded LRU storage defaults to 64 MiB for cache payloads, excluding working copies and weights. Splitting prefill may alter floating-point decisions. If any generated logit gap is at most 0.125, the runtime replays without splitting. This heuristic cannot guarantee exact parity. Disable caching when parity matters.

`last.work` includes prompt and generated token counts, edits, cache hits, extra prefix builds, replays and elapsed time. Prefills count logical requests. Add prefix builds to count split prefill calls. Processed tokens subtract reused prefix tokens. Read `work` before and after ingestion to account for setup. `work` covers session counters and can include other uses of a borrowed session. The last 96 observations are retained in memory by default. Dropped observations cannot support later recovery. Keep input and output within the portable context cap. Excess context raises an error. Sensitive data and trace content stay in process unless the caller logs them. Do not mix users, trust memory as authentication, or rely on clearing for secure erasure.

## Reproduce

Run `python examples/portable/runtime_checks.py smollm2` and `python examples/portable/transfer_checks.py smollm2` with local weights. Repeat with qwen2.5, qwen3, smol and lfm. The former compares graph, native reranking and all records. The latter compares matched seven-input readouts. Test cases are small, synthetic and shared across models. They support integration and identify failure modes. They do not establish improved intelligence, better long-context accuracy or faster inference.
