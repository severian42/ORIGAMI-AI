# Predictive Relational Preservation

A fine-tune is about to teach a decoder how to page the on-call engineer. Will this very update break its Python cube function? Can we keep the useful part of the update?

Open **Training → Before an update** in the Workbench. Pick a coral step. The model's old answer is winning before the step. A short preview lets us forecast how far it might fall behind. Compare the forecast with the actual full proposal and the result we chose. Use **Held-out audit** to see what happened elsewhere. The included run saved the watched answers and still broke an arithmetic answer elsewhere.

## Try it

Use a local dense Hugging Face checkpoint and the checkout containing this feature. The training engine uses PyTorch. Existing inference and training defaults are unchanged.

~~~sh
python -m pip install ".[art]"
python examples/generative/train.py /path/to/SmolLM2-135M trial --preserve predictive
origami ui
~~~

Open `trial/run.json` under **Training → Open report**. The example intentionally keeps the expanded audit. Expect exit code 2 and **no model export** on the recorded seed 42 run. That is the correct result for a lost answer. Use a fresh directory on each run. The study's opt-in research exports bypass this gate for replication only.

For your own examples use `--data lessons.json` with the [generative training format](GENERATION.md#use-your-own-prompts) plus a fifth field named `protect`. Map each skill to a list of prompt and answer objects. Keep these prompts separate from training, replay, checkpoint selection and the final test. A watched prompt influences training even if it never appears in a gradient batch. Check for paraphrases yourself. ORIGAMI rejects normalized prompt duplicates and token duplicates.

~~~python
from origami.learning import GenerationSettings, GenerativeTrainer, Preservation
import json
from pathlib import Path

data = json.loads(Path("lessons.json").read_text())
with GenerativeTrainer("local-checkpoint") as trainer:
    run = trainer.fit(
        data["train"], data["monitor"], replay=data["replay"],
        settings=GenerationSettings(strategy="relational", tokens=64),
        preservation=Preservation(), protect=data["protect"],
    )
    print(run["preservation"]["coverage"])
    print(trainer.audit(data["test"]))
    trainer.save_report("run.json")
    decision = trainer.acceptance()
    if decision["passed"]:
        trainer.save_verified("verified-model")
    else:
        print(decision["reasons"])
~~~

Relational mode uses paired training examples and replay. Choose the stop rule and token budget that match your answers. The release gate requires improvement, the configured new-task floors, baseline competence and zero gross losses on protected tests. It also checks the watched prompts again using free generation at the selected checkpoint. Prompt coverage counts only initially correct answers. Provide at least one per watched skill. Gains on other prompts cannot cancel a loss.

## What actually runs

1. Record each correct greedy token sequence, including the first stop. Score every position along that original path in a causal forward pass. For a required token, its margin is its logit minus the best other logit. The smallest margin is the path score. If all margins stay strictly positive, greedy decoding follows the same path by induction on the prefix, assuming identical logits and stop rules. Zero is treated as unsafe. A different path can still spell the same answer.
2. Compute the candidate AdamW update on a separate decoder with copied moments. A quarter step in that copy yields a logit vector at each position. Extrapolate every logit before taking the strongest rival. This allows the rival to change. For preview fraction $p$ and candidate update $u$,

   $$\hat z = z(\theta)+[z(\theta+pu)-z(\theta)]/p.$$

   This is a local secant estimate. It can miss nonlinear changes. The forecast and proposed repair are computed before scoring the full candidate. **The final decision also uses full counterfactual forward passes.**
3. For each threatened position take the preview hidden vector $h_i$ and the vocabulary contrast $s_i=e_{correct}-e_{rival}$. A change $D$ in the output weight matrix changes this gap by $s_i^T D h_i$ at fixed $h_i$. Ask for a lift $b_i$ restoring the greater of 0.05 logits and 40% of the current lead against that rival. Solve the joint ridge problem

   $$\min_D \sum_i(s_i^T D h_i-b_i)^2 + \lambda\lVert D\rVert_F^2.$$

   The inner product between the two constraint matrices $s_i h_i^T$ and $s_j h_j^T$ is $K_{ij}=(s_i^T s_j)(h_i^T h_j)$. The normal equations give $D=\sum_i [(K+\lambda I)^{-1}b]_i s_i h_i^T$. We solve the small linear system, using $10^{-4}$ times the mean diagonal with a $10^{-12}$ floor on that mean. Keep at most the 64 worst forecast positions and rescale the correction to Frobenius norm at most 0.025. This last clipping is a safeguard, not an exact constrained optimum.
4. Check the full proposal and the alternative on the entire watched set. The hidden states can change, especially with tied embeddings. Use the unchanged full proposal if safe, otherwise the verified correction, otherwise a safe preview, otherwise skip. A shorter or corrected step keeps the gradient's proposed AdamW moments. Skipping discards both proposed weights and moments. The selected checkpoint can precede the last step.
5. Recheck with cached greedy generation and test separate prompts. Batched scores can disagree with generation through numerical precision. At baseline, a tie or a disagreement with the batch path check aborts training. A training exception restores the original decoder.

The homeostatic idea is to intervene on an endangered output while allowing other learning to continue. This is a design analogy to [activity regulation in neurons](https://pubmed.ncbi.nlm.nih.gov/9495341/). Related approaches already [forecast forgetting](https://arxiv.org/abs/2402.01865), [select threatened memories after virtual updates](https://arxiv.org/abs/1908.04742) and [constrain gradients](https://arxiv.org/abs/1706.08840). Here the operational target is an ordered sequence of receiver decisions. The repair uses both hidden-vector overlap and shared token competitors. The evidence below tests this combination. It cannot establish priority or a unique advantage of the inverse solver.

## Scope and cost

- Use small local full-precision decoders. Budget for a second model, temporary candidate weights, two sets of optimizer moments, live gradients, original and selected checkpoints, teacher cache and activations. A 4 GB input weight cap is not a training memory estimate. This path has no MLX, quantized or LoRA backend.
- At most 128 watched prompts, 8,192 padded positions per read, 24 million scored token-by-vocabulary entries and 32,768 path-step records. Reduce the watched set or step count if needed. One initial path read and three batched path reads per proposal. Baseline and final free decodes are additional. Reports contain skill names, one-based row numbers and margins. Treat these as sensitive.
- `predictive` is opt-in. `backtrack` tests half steps in place of repairs. `oracle` uses the full proposal to calculate a repair, without test labels. Diagnostic `observe` always applies the full proposal. `reverse` flips the repair sign before the same safety checks. Omit both new arguments for ordinary training.
- A guarantee about token winners on watched prefixes does not extend to new prompts, equivalent programs, sampling, chat templates or long-term continual learning. Correctness here means an exact stripped completion with a valid stop. Use task-specific tests for deployment.

## Paired study

Two dense SmolLM2 base sizes, seeds 42 and 73, 32 full-weight AdamW proposals per run, five policies. Same replay, checkpoint selection, batches and relational loss. We used 512 command examples, 36 replay examples and 84 monitors. The controller saw 28 separate prompts including four previously observed regression cases. It protected the 20 initially correct paths at 135M and all 28 at 360M. The audit used 256 commands in 128 counterfactual pairs, 96 earlier skill tests and 104 additional arithmetic, Python and geography completions. These are small synthetic panels with shared templates. The first attempt stopped before audit scoring because a Python answer exceeded the ten-token limit. We shortened one variable name and restarted every arm.

| Model and seed | New commands, plain → predictive | Lost watched answers | Lost on 200 other prompts | Full proposals repaired | Joint local criterion |
|---|---:|---:|---:|---:|---|
| 135M · 42 | 241 → 240 | 2 → 0 | 4 → 1 | 16 | Pass |
| 135M · 73 | 238 → 238 | 2 → 0 | 3 → 0 | 13 | Pass |
| 360M · 42 | 233 → 233 | 2 → 0 | 0 → 1 | 11 | Pass |
| 360M · 73 | 229 → 229 | 2 → 0 | 0 → 1 | 14 | Miss |

All losses count originally correct answers that became wrong. Denominators on the other prompts were 129 at 135M and 158 at 360M. All regressions there were in the extra 104 prompts. The local criterion required no committed path failures, zero watched losses, a nonzero selected checkpoint, at least 80% on each new task, at least 70% paired and within two points overall of matched observe. The last run had 101/128 dispatch commands correct (78.9%), exactly the same as observe. Only 135M seed 73 also cleared the zero-loss external test. No seed was selected for release.

Across seeds predictive scored 93.36% vs 93.55% at 135M and 90.23% vs 90.23% at 360M. The paired accuracy differences in percentage points were −0.20 [−0.59, 0] and 0 [0, 0]. These descriptive 95% intervals resample prompt pairs within each task 5,000 times after averaging over seeds. The latter zero reflects identical command correctness on this panel. Neither interval captures uncertainty across new tasks or training runs.

### What did the forecasts add?

On the predictive trajectories, 3,072 watched path checks produced 61 genuine threats. Extrapolation warned 62 times, caught all 61 and met the prespecified 80% precision and recall floors. A current lead below 0.05 caught 54 with 62 false alarms. Waiting for a loss at the quarter step caught 16 with no false alarms. The 61 events occurred on 54 proposed steps and only **four distinct prompts**. These are repeated measurements. They give little information about reliability on other prompts.

All 54 dangerous proposals were repaired. The controller accepted 74 unchanged proposals and skipped none. Shortening steps alone skipped 30 or 31 proposals per run and restored the original model in all four trials. Its zero losses came with zero command accuracy. The full-information repair produced identical audit strings to predictive in every trial. This supports a useful correction over the tested backtracking rule. It does not demonstrate an end-to-end advantage from predicting early over waiting for the full simulation. The forecast alone never authorizes a live update.

A closer look explains why the independent audit matters. At 360M both threatened prompts had the answer 10. In both seeds a formerly correct unseen response to `5 + 8 - 2` changed from 11 to 10. That pattern is consistent with favoring an answer token too widely. It does not prove a mechanism. A separate exploratory check on the 32 new Python completions used a restricted arithmetic parser at eight inputs to allow alternatives such as exponentiation. At 135M the baseline had 27 correct. Plain lost 2 and 3 of them, predictive lost 1 and 0. At 360M all 32 passed throughout. This test neither executes generated code nor proves program equivalence.

### Work and timing

| Arm | Mean fit seconds 135M | Mean fit seconds 360M |
|---|---:|---:|
| Plain v1.5 relational | 10.41 | 18.19 |
| Observe without veto | 12.51 | 28.18 |
| Backtrack | 12.81 | 32.64 |
| Predictive | 13.32 | 33.53 |
| Full-information repair | 14.82 | 35.85 |

Apple M4 Max, PyTorch MPS, float32. All four instrumented arms ran 97 batched path reads, covering 46,560 or 76,048 padded positions respectively. All used 17,536 training positions and 4,386 vocabulary rows. Equal model reads do not imply identical FLOPs or elapsed time. Plain omits all proposal checks. Model setup took 2.57 and 3.18 seconds once per size. Additional predictive evaluation averaged 7.21 and 10.26 seconds. In the measured study the final watched recheck ran in evaluation. The packaged trainer also runs it inside fit for export safety. Expect timing differences. Arms ran sequentially in shuffled order. Two runs per size cannot resolve thermal or ordering effects.

### Independent generation checks

Seed 42 was retrained for each size. At every warning or observed failure plus the weakest current path and full checkpoint panels, we used Hugging Face `generate` on both the untouched proposal and the chosen weights. The forecasts and checks ran first. We recorded 108 paired checks on 135M and 146 on 360M. Respectively 16 and 15 proposals produced a wrong completion in these checks and zero committed answers did. A specific proposal changed `number * number * number` to `number * number`. The repair restored the cube.

Across both replays there were zero sign changes relative to the original path traces and no action changes. Maximum absolute margin differences reached 0.00474 and 0.03923 logits. Reproducibility here means agreement on decisions, not exact floating-point equality. Loading the two saved research checkpoints without ORIGAMI reproduced all 484 recorded continuations per model.

### Did it preserve unrelated science answers?

The secondary test reused the project's [ARC panel](PANEL.md) after the synthetic experiments. No ARC data informed the controller. Seed 42 only. We scored all 570 Easy and 299 Challenge validation questions using the original choice order and the mean of aligned answer logits across cyclic rotations. These are constrained multiple-choice decisions, separate from the free-generation test.

| Model and readout | Base correct | Plain correct | Predictive correct | Previously correct lost by both |
|---|---:|---:|---:|---:|
| 135M original | 200 | 202 | 202 | 15 |
| 135M rotated mean | 238 | 228 | 227 | 41 |
| 360M original | 230 | 229 | 229 | 24 |
| 360M rotated mean | 260 | 254 | 254 | 20 |

The repair rescued **zero** previously correct science answers that ordinary training lost. It caused zero additional losses among the original correct answers. The two scoring rules use the same questions, so their losses must not be added. The unprotected checkpoints were regenerated under the same settings. Their dispatch and inventory totals were 241 and 234, versus 241 and 233 in the initial study. Treat this as exploratory evidence on weak science baselines. No broad protection was demonstrated.

The next discriminating test would balance answer tokens across watched and unwatched problems. Compare the joint repair with a simple token bias under the same checks. An arithmetic relation should survive a change of numbers even when the previous answer becomes a distractor.

### Reproduce

See the [aggregate results](../benchmarks/preservation.json) and [study runner](../examples/generative/preservation_study.py). Run from a checkout after installing the art extra. Define `BASE` as a directory containing the local 135M checkpoint under `small` and the 360M checkpoint under `model`. The optional ARC check also requires PyArrow and the [pinned validation files](../src/origami/benchmark/science.py) under `$BASE/data`. The scripts below never fetch a model. Choose a new private work directory and budget several GB for research checkpoints. The study files contain raw answers.

~~~sh
EX=examples/generative
mkdir study
for size in small model
do
  python "$EX/preservation_study.py" "$BASE/$size" "study/$size" --device mps --export
  python "$EX/preservation_score.py" "study/$size"
  python "$EX/preservation_verify.py" "$BASE/$size" "study/$size" --device mps
  python "$EX/standalone.py" "study/$size" predictive --device mps
done
~~~

For the optional ARC stress test, run the following before creating the summary. The control uses the original v1.5 audit. If that control declines export, record the failure and omit that ARC comparison.

~~~sh
for size in small model
do
  python "$EX/train.py" "$BASE/$size" "study/plain-$size" --seed 42 --device mps &&
  python "$EX/preservation_arc.py" "$BASE" "study/$size" "$BASE/$size" "study/plain-$size/model" --device mps
done
~~~

Finally run `python "$EX/preservation_summary.py" study study/report.json`. Use `--device cpu` instead of `--device mps` for CPU-only runs. Small changes in hardware or library versions can change a close decision. We used Python 3.12.2, torch 2.8.0, transformers 4.57.3 and NumPy 2.3.5.
