# NEXUS · one learner across lessons

**Research preview for the original BF16 SmolLM3-3B on Apple Silicon.** Can one local model learn a second skill without losing its first? NEXUS edits one existing weight matrix, checks what breaks and saves a resumable history. A materialized model answers a plain prompt in stock MLX-LM. It needs no lesson name, router, retrieval step or ORIGAMI code at serving time.

**The first model failed retention.** Five of six lessons passed development checks. Actual generation rose from 28 to 72 correct answers on 192 short prompts. Four examples per question got the base model to 140. One later lesson wiped out 13 previously correct pickup decisions. [See the evidence and limits](NEXUS_RESULTS.md).

For stable, separate skills with removable adapters, use [EvolveJob](UNIFIED50.md). NEXUS deliberately tests the harder case of shared weights. The original model directory always stays untouched.

## Try it locally

Use a checkout that includes `ContinualLearner`. The released 5.0.0 wheel predates this API. Run these commands from the repository root with an existing, indexed Hugging Face BF16 model. Use a fresh private directory outside the checkout.

~~~sh
python -m pip install '.[apple]'
python examples/nexus/demo.py "$MODEL" "$HOME/nexus-demo"
~~~

The [two-lesson example](../examples/nexus/demo.py) builds pairs, trains, reopens and runs a live audit. The miniature protection set illustrates the API and cannot establish preservation. A result of `None` means generation did not terminate within the token limit.

## Bring a capability

Pair two prompts whose correct answers differ. Change one meaningful detail where possible. Include the confusing cases, interchangeable wording, different identities, output ordering and realistic unrelated tasks. Keep fresh test formats out of every training decision.

~~~python
from origami import ContinualLearner

def pair(action, a, b):
    return [
        {"prompt": f"{action} {a} instead of {b}.\nReply:", "answer": a},
        {"prompt": f"{action} {b} instead of {a}.\nReply:", "answer": b},
    ]

with ContinualLearner("smol", "private-run") as learner:
    event = learner.learn(
        "recipient",
        teach=pair("Use", "A", "B") + pair("Choose", "C", "D"),
        dev=pair("Pick", "H", "K"),
        protect=[{"prompt": "Which is even?\nA. 3\nB. 4\nAnswer:",
                  "options": "AB", "answer": "B"}],
    )
    print(event["accepted"], event["selection"])
    print(learner.generate("Choose Y instead of M.\nReply:"))
    print(learner.generate("Choose Y instead of M.\nReply:", stage=0))
~~~

Reopen with the original checkpoint, directory, mode and seed. Add new lessons with unique names and omit `protect`. Inspect `history` before resuming an interrupted curriculum. Rejected lessons keep the previous weights and still enter later practice. `stage=0` temporarily answers with the base. Other stage numbers count every decision, including rejections. The last state is restored even after an exception.

For the single lesson above, an independent check looks like this.

~~~python
with ContinualLearner("smol", "private-run") as learner:
    result = learner.audit(
        [{"name": "recipient", "test": pair("Select", "F", "G")}],
        protected=[{"prompt": "2 + 3 =", "answer": "5"},
                   {"prompt": "5 + 3 =", "answer": "8"}],
    )
    print(result)
    if result["passed"]:
        learner.export("new-model-directory")
~~~

Provide all lessons in chronological order and a separate set of free-generation protection pairs. Each audit runs greedy generation on the base and every stage. It checks net improvement, row-level losses, intermediate regressions on earlier lessons and protected answers. Every lesson must add at least one complete pair over the base or already be perfect at the end. That is a minimum safeguard, not proof of mastery. The history permits one recorded audit per length. New lessons need fresh tests. Keep provenance and prevent close paraphrase overlap yourself. The API checks normalized exact prompts within the supplied splits. It cannot detect source-level leakage, previous audits in other histories, manual tuning or deliberate rewriting of local files.

**Export is opt-in.** Ordinary export requires a bound passing audit. `research=True` explicitly bypasses that check for local investigation and marks the model's `nexus.json` accordingly. Other model loaders can ignore this marker. Never serve an unverified directory as a replacement for the original.

## Seven working parts

| Part | What happens |
| --- | --- |
| Persistent learner | A checksummed journal binds mode, seed, model fingerprint and decisions. Each accepted matrix is saved and read back before committing. |
| Relational inheritance | For the last five accepted changes, estimate how each one would move current token representations and disrupt anchors. Fit bounded coefficients. Zero inheritance competes directly. |
| Diagnostics | Measure the full-vocabulary logit gap to the strongest rival, both-correct pairs, old-answer losses, relative update norms and protected choice performance. |
| Curriculum | Refresh hard pairs after each round. Rehearse fragile and random examples across prior lessons. |
| Consolidation | Compare receiver-directed ridge fits and projected AdamW on a shared projection. Commit one candidate or keep the incumbent. |
| Preservation | Constrain protected positions and project harmful changes away from previously correct calibration activations. A separate live audit can veto deployment. |
| Strategy controller | Update a small ranking of candidate recipes using previous development outcomes and an exploration bonus. This ranks fixed strategies. It does not synthesize optimizers or certify compounding improvement. |

## What changes inside the transformer

Let `x` be the final feed-forward activation after SwiGLU, `h` the skip connection and `W` the last down projection. The pre-normalization residual is `h + x Wᵀ`. In real arithmetic a write `D` therefore changes it by exactly `x Dᵀ`. The final RMS normalization and tied vocabulary projection still decide which text wins. The rest of the network is fixed, so these inputs can be cached for each causal prefix. Compact BF16 evaluation can round differently from full generation.

For a needed token, estimate a residual displacement using its embedding, final RMS weights, current scale and the gap to the best alternative. This direction is a heuristic. The gap estimate ignores changes in the rival and normalization. Normalize the input and displacement together. Fit historical coefficients by ridge regression on these responses and corresponding zero-change anchors, then clip them. Given that displacement `P`, a design `A` and desired responses `B`, the residual fit is

~~~text
D = P + [Aᵀ (A Aᵀ + λ I)⁻¹ (B − A Pᵀ)]ᵀ
~~~

The implementation solves the small system without forming an inverse. Rows include current activations, rehearsal, protection and differences at the first token where paired targets diverge. A separate projected optimizer minimizes teacher-forced cross entropy. Neither fit guarantees preserved outputs. Calibration can veto losses and try two repairs before rejecting a proposal. The relative Frobenius cap is 18% of the original projection. Historical scores update after a lesson. No transformer block is run recurrently inside a token.

## Limits and inspection

- MLX only, one learner per process, local indexed dense tied SmolLM3-3B. Tested on a 64 GB Mac. Allow room for a full independent model copy, about 6.2 GB, and roughly 45 MB per accepted stage. The training journal contains plaintext examples. Keep it private.
- Up to 24 lessons, 1–128 complete pairs per split, at most 4,096 teach plus development rows and 8,192 target positions per bank. Up to 256 separate calibration choices with 2–4 single-token letters. Up to 2,048 total live audit prompts. Plain completions up to 496 prompt tokens and 16 response tokens including a line stop. No chat template is added.
- `seconds` is a soft per-lesson limit checked between rounds. A failed write never advances the journal. An orphan checkpoint may be reused only after comparing its loaded tensor with the recalculated state. Preserve a failed history if they differ.
- Trusted labels are required. The learner chooses which examples and updates to use. It does not create its own verifier. A small audit has no power to rule out general forgetting.
- [Study commands](../examples/nexus/README.md) · [Policy](../src/origami/evolve/nexus.py) · [MLX math](../src/origami/evolve/nexus_mlx.py) · [Native export](../src/origami/evolve/nexus_export.py)
