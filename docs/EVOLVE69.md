# Evolve 6.9 · Relational Transport

[Run the example](../examples/transport69/README.md) · [Measurements](EVOLVE69_RESULTS.md) · [Teach an input skill](EVOLVE68.md)

**What can the frozen model do with two things it has learned?** Suppose you have two incoming support tickets. An earlier reader classifies each independently. Starting a service earns one point and ending a service earns three. One policy needs the sum, another the product.

In the internal route the second pass sees two zero tokens. ORIGAMI changes their hidden states inside the transformer. It never changes the operator or the answer position. The model produces its own next token from its entire vocabulary. Use the text control to compare the result with showing it the two scores. Use an exact calculator if all you need is arithmetic.

## Quick start

Install from this checkout with `python -m pip install '.[apple]'` or `python -m pip install '.[hf]'`. Use a supported dense full-attention local decoder. The complete example teaches three miniature skills from independent checks, compares two policies, rolls back, saves the small reader and reopens it. It uses no network calls.

~~~sh
python examples/transport69/demo.py /path/to/model --backend mlx
~~~

For your own task, begin with a retained [InvariantConsolidator](EVOLVE68.md) or load its trusted local weights. Fit the transport once per model session. `fit` needs no ticket labels. Here is the checked route with a deterministic verifier.

~~~python
from origami import InvariantConsolidator, RelationalTransport

def sum_check(labels, token):
    return token == str(sum(1 if label == "A" else 3 for label in labels))

with InvariantConsolidator(model_path, backend="mlx", anchor="pin") as reader:
    reader.load_receiver(source_checkpoint)
    bridge = RelationalTransport(reader)
    bridge.fit()
    route = bridge.select(
        ["Math: {} + {} = ", "The two numbers are {} and {}. Their sum is "],
        verify=sum_check,
    )
    if route["action"] == "abstain":
        print("No checked format", route["attempts"])
    else:
        result = bridge.compose(route["template"], tickets, require_check=True)
        print(result["action"], result["answer"])
~~~

Supply two raw request strings as `tickets`. A positive margin means the first source label. Each ticket is read on its own, in the same batch. They are never concatenated into the second prompt. `compose` performs a source pass followed by a separate decoder pass. It does not modify base weights or store a new skill in them. To separate the two stages, call `bridge.read([("Math: {} + {} = ", ("A", "B"))])` with already known symbols.

### What gets learned?

1. **Source.** The 6.8 adapter reads hidden features and makes a bounded pre-final intervention to teach a two-choice distinction. Its checks, history, versions, rollback and checkpoint binding are unchanged.
2. **Interface.** The developer assigns two distinct single-token codes in source-label order, plus a distinct blank. Defaults are `("1","3")` and `"0"`. The adapter observes each code and blank after six neutral prefixes. It can use other tokens such as colors, subject to tokenizer and behavioral checks.
3. **Transport.** At each site, let $u(x)=x/\|x\|_2$. For code $c$, estimate a mean displacement across calibration contexts $i$ between the reference state $t$ and the blank state $s$, including any earlier writes. With cap $b$,

   ```math
   d_{j,c}=\frac{1}{n}\sum_i\left[u(t_{i,j,c})-u(s_{i,j,c})\right],\quad
   v_{j,c}=d_{j,c}\min\left(1,\frac{0.97 b}{\max(\|d_{j,c}\|_2,10^{-12})}\right).
   ```

   At inference the only write is $h\leftarrow h+\|h\|_2 v_{j,c}$ at the requested slot. The vectors do not depend on the operation, its output or the other source. The current norm can depend on preceding context. The second vector corrects the remaining average discrepancy after the first block has processed the first write. This is a fitted translation, with no distance-preservation guarantee.
4. **Read.** The model runs the remaining attention and feed-forward blocks and ordinary language head. `answers`, `ids`, top-token log probabilities, per-site measured relative changes and padded position counts are available. There is no answer mask, arithmetic library or output-logit correction in this pass.

The defaults write before blocks 1 and 2, counting from zero. Each write is capped separately at half the current slot norm. This is a substantial local edit. There is no bound on total downstream motion. The actual rounded writes are checked, and out-of-budget or non-finite computation raises an error. The default two offsets per site require four vectors, 14,336 bytes for Qwen and 15,360 for SmolLM at float32. Only the source checkpoint needs saving. Refit the bridge and repeat checks after reloading.

### Choose a route

| API | Behavior |
| --- | --- |
| `fit(contexts)` | Use 2–8 distinct prefixes of at most 64 tokens. Defaults work with the two tested tokenizers. Refitting clears checked routes. |
| `read(rows, mode=...)` | 1–32 rows of the same arity. Each row is a template and a list or tuple of 1–4 source labels. Exact `{}` marks a slot. Include a suffix. Each chunk is separately tokenized without special tokens, then slot IDs are spliced in. Limit 256 assembled tokens or the smaller model budget. Spaces matter. |
| `internal` / `text` | Hidden writes with blank input IDs, or explicit code IDs with zero writes. |
| `blank` / `reverse` | Diagnostic controls. No signal, or swap both codes. |
| `check(template, verify=...)` | Test every symbol tuple in single-row serving layout. The predicate must return Python `True` for every tuple. A failed recheck revokes that route. Keep at most 64 successful template and mode combinations. |
| `select(templates, verify=...)` | Try up to four equivalent formats in order. Return the first passing template, otherwise abstain. Up to 64 forward passes. Never automatically expose explicit values. |
| `compose(template, sources, ...)` | Set `require_check=True` to abstain on unchecked routes. The default allows experiments without a check. Also abstains if there is no learned receiver or a source margin is at or below `min_margin`. Margins are raw logit gaps. Use independent calibration for any threshold. |

A successful check applies only to that exact template, code mapping, model, route and execution layout. It cannot verify the original ticket interpretation. The verifier knows the desired finite behavior. If an exact function already implements the application, use it directly unless the purpose is to inspect or manipulate the receiver. Passing checks does not imply generalization to novel instructions.

Keep one caller per model at a time. PyTorch uses transient pre-hooks removed even on failure. MLX uses functional slot updates. Neither implementation modifies a persistent KV cache. Use `reader.rollback()` for the latest source lesson. Closing the reader ends the transport session. Keep source weights and traces private. This preview emits **one token** and has no claim to arbitrary generation or cross-model equivalence.
