# Audit a real intervention

Can a change to one last-token activation explain the change in the checkpoint's next-token scores? This is a testable claim about inference. It makes no assumption about whether the answer improves.

## Reproduce on your checkpoint

Use a disposable, exclusive runtime and the [portable setup](PORTABLE.md) for a locally cached model. The original audit used v1.0.1. The scripts use private interfaces, so run them with the library from the same checkout. From the repository root, run the following with a fresh output directory. The fixture has three supplied answers.

~~~sh
python examples/portable/activation_capture.py qwen2.5 evidence
python examples/portable/activation_verify.py evidence
python examples/portable/activation_clamp.py qwen2.5 evidence
~~~

1. [Capture](../src/origami/auditing/capture.py) observes an ordinary reflect call. It records token IDs, model outputs and the requested vector. On diagnostic replays it also observes the next block's input and the last-token state leaving every block. It hashes the loaded parameters before and after. This incurs extra model passes, device synchronization, storage and hashing. Run privately. Captures contain recoverable prompts and raw model states.
2. [Verify](../src/origami/auditing/verify.py) loads only JSON and numerical arrays with NumPy. It rederives the direction by singular value decomposition, checks the activation and measured shift, reconstructs the controller and review, and checks clean replay. The measurement path under audit uses a small Gram solve. No model libraries are needed to verify a capture. A fabricated but internally consistent bundle remains possible. Reproduce locally on a prompt you select.
3. [Clamp](../src/origami/auditing/clamp.py) runs on the attached model. Use the standalone script for a fresh process. On a clean forward pass inject just the saved changed last-token vector into the next block. On a second forward pass run the genuine edit but put the clean vector back at that same boundary. Require the entire first result to equal the edited logits and the second to equal the original logits. Repeat both operations with the opposite sign and check the negative edit directly against its captured vocabulary vector. Check a fresh unedited read again. An exception is an audit failure requiring investigation. On MLX, additional differences report sensitivity to projection shape.

### Where the data comes from

| Step | Source | What an auditor should check |
|---|---|---|
| Runtime | [Runtime.reflect](../src/origami/portable/runtime.py), [Session._run](../src/origami/portable/session.py) | Fresh calls, depth selection, no answer key, no persistent history |
| Measurement | [TorchDecoder and AppleDecoder](../src/origami/portable/backend.py) | PyTorch forward hooks or explicit MLX block traversal, last token only, prefill |
| Reconstruction | [_contrast and _reflect](../src/origami/portable/agent.py) | Rotation order, question-free control, regularization, one depth, gain |
| Application | [Backend edit branches](../src/origami/portable/backend.py) | Original activation at the edit site, changed input at the next site, dtype, no changes to other positions present |
| Output | [_decision](../src/origami/portable/agent.py) and [_review](../src/origami/portable/self_review.py) | Native label winner, bounded external score update and optional language-model veto are separate |

The ordinary trace samples a block **before** any edit at that block. Zero drift there is expected. The extra witness observes the next block's input. Some models can omit earlier positions in late blocks. A one-row capture cannot establish anything about omitted positions. The default trace does not retain full activation vectors.

## Exact calculation and its limits

We use column vectors here. The implementation batches over orders and depths. Let $k$ be the number of choices. For each of the $k$ cyclic orders and each of three candidate blocks, normalize the last prompt activation. Call the task vectors $x_i$ and the vectors for the same options with the question replaced by an ellipsis $b_i$. Let $u=x_0$, and let $P=I-uu^\top$. Assume finite, nonzero vectors large enough that normalization floors are inactive.

$$
d=P(u-\bar x),\qquad B_{i,:}=[P(b_i-\bar b)]^\top,\qquad
\lambda=\max(10^{-9},0.02\,\mathrm{tr}(BB^\top)).
$$

The controller uses

$$
a=(BB^\top+\lambda I)^{-1}Bd,\qquad r=d-B^\top a.
$$

**What this proves.** The Hessian of $\|d-B^\top a\|^2+\lambda\|a\|^2$ is $2(BB^\top+\lambda I)$, positive definite because $\lambda>0$. Its unique minimizer is the expression above. Both $d$ and every row of $B$ lie in the tangent plane at $u$, hence $u^\top r=0$. The normal equations give $Br=\lambda a$. The null-order components therefore generally survive. In a thin SVD of $B$ the residual scales each right singular direction by $\lambda/(\sigma_i^2+\lambda)$ and leaves the orthogonal complement alone. In particular $\|r\|\leq\|d\|$. An older internal docstring says “orthogonal to the no-question response.” This is too strong. **Only tangency to the task state is exact.**

**Which layer gets edited.** For depth $D$ the sites are the integer floors of $D/4,D/2,3D/4$, numbered from one. Write $m=\|r\|$. Choose the first maximum of

$$
(0.55,0.775,1.0)_\ell \min(1,m_\ell/0.025)
\,m_\ell/\max(10^{-8},\|d_\ell\|).
$$

This is a heuristic preference for retained contrast and later blocks. It does not optimize measured answer quality. The contrast is the first ordering **minus** the average. Adding it can amplify sensitivity to that first ordering. It does not guarantee permutation invariance or select a semantically correct direction.

**What changes.** For a non-skipped edit set $g=\min(0.16,1.5m)$ and $v=r/m$. Let $h$ be the unnormalized state. The backend applies

$$
h'=\|h\|\frac{u+gv}{\|u+gv\|}.
$$

Since $u^\top v=0$ and both are unit length, the denominator is $\sqrt{1+g^2}$. Thus $\|h'\|=\|h\|$, the angle is $\arctan g$, and relative displacement is $\sqrt{2-2/\sqrt{1+g^2}}\le g$. These are real-arithmetic identities. Floating point casts and numerical floors introduce error. The implementation skips gains up to $10^{-6}$. Replaying without the edit restores ordinary behavior on the checked prompt. Applying a negative direction is a diagnostic and need not invert the forward computation.

**How answers are chosen.** Center the label logits for each view and undo its permutation. For task scores $S_i$ and question-free scores $N_i$, define the calibrated control $c=\bar S-0.35\bar N$. Let $e$ be the centered change in the first order's label logits from the actual probe. The controller uses

$$
f=c+\frac{0.4e}{\max(1,\max e-\min e)}.
$$

It follows by subtraction that the adjustment changes any pairwise margin by at most 0.4. A unique calibrated winner ahead by more than 0.4 cannot be displaced by this vote. The bound does not constrain the model's raw logits or the later reviewer. Ties at the initial restricted read use the first maximum. The controller abstains when the top two scores differ by less than $10^{-7}$. On a disputed revision, two fresh prompts present both alternatives in opposite orders, along with the layer, final movement and relative preference. Only a sum of signed review margins above $10^{-7}$ accepts the proposed change.

The constants, selected sites, template, measurement and review policy are design choices. None of these identities proves recovery of meaning, better reasoning, or statistical superiority. These derivations do not invoke an earlier finite-group or interaction-recovery theorem.

## Prior work and scope

Content-free calibration has precedent in [Zhao et al.](https://proceedings.mlr.press/v139/zhao21c.html). Selection bias in multiple-choice models is studied in [PriDe](https://arxiv.org/abs/2309.03882). Compare the intervention with [contrastive activation addition](https://aclanthology.org/2024.acl-long.828/), [dynamic steering](https://arxiv.org/abs/2410.12299) and [activation patching](https://arxiv.org/abs/2309.16042). The specific combination worth testing here is a task-local, regularized order contrast coupled to a measured downstream vote and an explicit preservation check. Establishing a priority claim would require a broader search. Establishing utility requires matched comparisons on new tasks.

Full causal verification requires an actual non-skipped probe. The public API also accepts pairs of generated drafts. See [evidence levels](AUDITING.md). It checks internal consistency given recorded prompts, token IDs, labels and captured model outputs. It cannot authenticate the origin of those inputs or verify that a tokenizer maps any arbitrary prompt exactly as claimed. Re-run the capture in a clean environment for stronger provenance. Device nondeterminism and model versions can break exact replay. A numerical failure must be investigated before interpreting results.
