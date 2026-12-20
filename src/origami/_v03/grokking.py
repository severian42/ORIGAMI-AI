"""origami.grokking — Predictive & Operational Grokking Harness for PyTorch & HuggingFace LLMs (v0.3.0).

Operationalizes ORIG EXP07C, EXP08, and EXP09 into a 1-line closed-loop training wrapper:
  1. PREDICTIVE RADAR: Tracks live spectral concentration sum(q_k^2), effective rank,
     weight norm ||W||_F, training phase ("fitting" -> "memorization_plateau" ->
     "probabilistic_readiness" -> "crystallized"), and early readiness lead steps.
  2. OPERATIONAL INDUCTION (Dense + Instant r×r LoRA + Fast Randomized Wide-Dense):
     - On LoRA modules (`OrigamiLoRALinear` or HuggingFace PEFT LoRA with `lora_A`/`lora_B`),
       performs EXACT r×r QR+SVD spectral-selective tail pruning on ΔW = B A in microseconds —
       scaling effortlessly to 7B–70B LLMs without ever materializing (out x in) matrices!
     - On dense 2-D weights, uses exact SVD (`d <= 256`) or fast O(k m n) randomized head/tail
       splitting (`dense_backend="auto"` / `"randomized"`) to protect dominant circuit modes
       while pruning the high-rank memorization tail.
  3. CLOSED-LOOP SAFETY & LABEL-FREE AUTO-RELEASE:
     - Smooth memorization gate on train_loss never disrupts initial fitting or collapses training.
     - Crystallization auto-release supports BOTH validation-based (`release_val_acc`) AND
       validation-free geometric plateau detection (`label_free_release=True`).
  4. HUGGINGFACE INTEGRATION: Drop-in `GrokkingTrainerCallback` for `transformers.Trainer`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .lora import OrigamiLoRALinear

try:
    from transformers import TrainerCallback as _HFBaseCallback
except ImportError:  # pragma: no cover
    class _HFBaseCallback:  # type: ignore
        pass


@dataclass
class GrokkingSnapshot:
    step: int
    phase: str
    train_loss: float
    val_loss: Optional[float]
    val_acc: Optional[float]
    spectral_concentration: float
    effective_rank: float
    weight_norm: float
    active_strength: float
    alert: str


def _iter_lora_pairs(model: nn.Module) -> List[Tuple[str, nn.Parameter, nn.Parameter, float]]:
    """Discover all trainable LoRA (B, A, scaling) pairs from OrigamiLoRALinear or HF PEFT modules."""
    found: List[Tuple[str, nn.Parameter, nn.Parameter, float]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, OrigamiLoRALinear):
            if mod.lora_A.requires_grad and mod.lora_B.requires_grad:
                found.append((name, mod.lora_B, mod.lora_A, float(mod.scaling)))
        elif hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            # Support standard HuggingFace PEFT ModuleDict or nn.Linear adapters cleanly
            la = getattr(mod, "lora_A")
            lb = getattr(mod, "lora_B")
            if isinstance(la, nn.ModuleDict) and isinstance(lb, nn.ModuleDict):
                for key in la.keys():
                    if key in lb and hasattr(la[key], "weight") and hasattr(lb[key], "weight"):
                        pa, pb = la[key].weight, lb[key].weight
                        if pa.requires_grad and pb.requires_grad:
                            sc_map = getattr(mod, "scaling", {})
                            sc = float(sc_map.get(key, 1.0)) if isinstance(sc_map, dict) else 1.0
                            found.append((f"{name}.{key}", pb, pa, sc))
            elif isinstance(la, nn.Parameter) and isinstance(lb, nn.Parameter):
                if la.requires_grad and lb.requires_grad:
                    found.append((name, lb, la, float(getattr(mod, "scaling", 1.0))))
    return found


class GrokkingHarness:
    """Closed-loop ORIGAMI Grokking Predictor & Inducer wrapping any PyTorch model + optimizer.

    Automatically accelerates via exact O(r^2 (m+n)) QR+SVD when LoRA adapters are present,
    and supports exact or fast randomized head/tail splitting on dense 2-D weights.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        strength: float = 1.5,
        mode: str = "spectral_tail",
        every: int = 5,
        gamma: float = 0.65,
        mem_loss_threshold: float = 0.25,
        release_val_acc: Optional[float] = 0.95,
        label_free_release: bool = False,
        dense_backend: str = "auto",
        randomized_head_rank: int = 16,
        exclude_name_substrings: Sequence[str] = ("pos", "bias", "norm", "ln"),
        slow_grad_beta: float = 0.0,
        slow_grad_lambda: float = 2.0,
        verbose: bool = False,
    ):
        if mode not in ("spectral_tail", "nuclear", "logdet"):
            raise ValueError(f"Unknown mode={mode!r}. Expected 'spectral_tail', 'nuclear', or 'logdet'.")
        if dense_backend not in ("auto", "exact", "randomized"):
            raise ValueError(f"Unknown dense_backend={dense_backend!r}.")

        self.model = model
        self.optimizer = optimizer
        self.strength = float(strength)
        self.mode = mode
        self.every = max(1, int(every))
        self.gamma = float(gamma)
        self.mem_loss_threshold = float(mem_loss_threshold)
        self.release_val_acc = None if release_val_acc is None else float(release_val_acc)
        self.label_free_release = bool(label_free_release)
        self.dense_backend = dense_backend
        self.randomized_head_rank = max(4, int(randomized_head_rank))
        self.exclude_name_substrings = tuple(s.lower() for s in exclude_name_substrings)
        self.slow_grad_beta = float(slow_grad_beta)
        self.slow_grad_lambda = float(slow_grad_lambda)
        self.verbose = bool(verbose)

        self.step_count: int = 0
        self.phase: str = "fitting"
        self.released: bool = False
        self.release_reason: Optional[str] = None
        self.first_readiness_step: Optional[int] = None
        self.grok_step_90: Optional[int] = None
        self.grok_step_95: Optional[int] = None
        self.history: List[GrokkingSnapshot] = []
        self._ema_grads: Dict[str, torch.Tensor] = {}
        self._last_active_strength: float = 0.0
        self._peak_eff_rank: float = 0.0
        self._stable_rank_streak: int = 0

        # Track parameter ids owned by LoRA adapters so we prune them via fast r×r QR+SVD
        # rather than pruning individual lora_A / lora_B separately!
        self._lora_pairs = _iter_lora_pairs(self.model)
        self._lora_param_ids = set()
        for _, pb, pa, _ in self._lora_pairs:
            self._lora_param_ids.add(id(pb))
            self._lora_param_ids.add(id(pa))

    def _is_target_dense_param(self, name: str, p: torch.Tensor) -> bool:
        if id(p) in self._lora_param_ids:
            return False
        if not p.requires_grad or p.ndim != 2 or min(p.shape) < 4:
            return False
        low = name.lower()
        return not any(sub in low for sub in self.exclude_name_substrings)

    def _current_lr(self) -> float:
        lrs = [float(g.get("lr", 1e-3)) for g in self.optimizer.param_groups]
        return float(np.mean(lrs)) if lrs else 1e-3

    def _mem_gate(self, train_loss: Optional[float]) -> float:
        if train_loss is None:
            return 1.0
        z = (self.mem_loss_threshold - float(train_loss)) / 0.08
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def _shrink_singular_values(self, S: torch.Tensor, step_strength: float) -> torch.Tensor:
        s_max = S.max().clamp_min(1e-6)
        s_rms = torch.sqrt((S * S).mean().clamp_min(1e-12))
        if self.mode == "spectral_tail":
            gate = 1.0 / (1.0 + (S / (self.gamma * s_max)) ** 4)
            shrink = step_strength * (2.5 * gate * S + 0.15 * s_rms)
        elif self.mode == "nuclear":
            shrink = step_strength * s_rms
        elif self.mode == "logdet":
            eps = (0.25 * s_max) ** 2
            raw = S / (S * S + eps)
            raw = raw * (s_rms / raw.mean().clamp_min(1e-12))
            shrink = step_strength * raw
        else:  # pragma: no cover
            shrink = torch.zeros_like(S)
        return torch.clamp(S - shrink, min=0.0)

    @torch.no_grad()
    def _apply_lora_spectral_step(self, step_strength: float) -> None:
        """Exact O(r^2 (m + n)) QR+SVD spectral tail pruning directly on LoRA ΔW = B A."""
        for _, pb, pa, _ in self._lora_pairs:
            B = pb.data.float()  # (out, r)
            A = pa.data.float()  # (r, in)
            if float((B * B).sum().item()) < 1e-12 or float((A * A).sum().item()) < 1e-12:
                continue
            Qb, Rb = torch.linalg.qr(B, mode="reduced")      # (out, r), (r, r)
            Qa, Ra = torch.linalg.qr(A.T, mode="reduced")    # (in, r),  (r, r)
            core = Rb @ Ra.T                                 # tiny (r, r)
            Ur, S, Vhr = torch.linalg.svd(core, full_matrices=False)
            S_new = self._shrink_singular_values(S, step_strength)
            # Reconstruct balanced factors so B_new @ A_new == Prox(B @ A) identically!
            sqrt_s = torch.sqrt(S_new.clamp_min(0.0))
            B_new = (Qb @ Ur) * sqrt_s.unsqueeze(0)
            A_new = sqrt_s.unsqueeze(1) * (Vhr @ Qa.T)
            pb.data.copy_(B_new.to(pb.data.dtype))
            pa.data.copy_(A_new.to(pa.data.dtype))

    @torch.no_grad()
    def _apply_dense_spectral_step(self, step_strength: float) -> None:
        for name, par in self.model.named_parameters():
            if not self._is_target_dense_param(name, par):
                continue
            W = par.data.float()
            min_dim = min(W.shape)
            use_rand = (
                self.dense_backend == "randomized"
                or (self.dense_backend == "auto" and min_dim > 256)
            )
            if not use_rand or min_dim <= self.randomized_head_rank + 4:
                U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                S_new = self._shrink_singular_values(S, step_strength)
                par.data.copy_(((U * S_new.unsqueeze(0)) @ Vh).to(par.data.dtype))
            else:
                # Fast O(k m n) SVD-free head/tail split for wide LLM layers!
                k = min(self.randomized_head_rank, min_dim - 2)
                Uk, Sk, Vk = torch.svd_lowrank(W, q=k, niter=2)
                W_head = (Uk * Sk.unsqueeze(0)) @ Vk.T
                W_tail = W - W_head
                s_max = Sk.max().clamp_min(1e-6)
                s_rms = torch.sqrt((W * W).sum().clamp_min(1e-12) / float(min_dim))
                # Head modes get smooth head-protecting gate; entire orthogonal tail gets tail shrinkage
                gate_k = 1.0 / (1.0 + (Sk / (self.gamma * s_max)) ** 4)
                Sk_new = torch.clamp(Sk - step_strength * (2.5 * gate_k * Sk + 0.15 * s_rms), min=0.0)
                tail_mult = max(0.0, 1.0 - step_strength * 2.5)
                W_new = (Uk * Sk_new.unsqueeze(0)) @ Vk.T + tail_mult * W_tail
                par.data.copy_(W_new.to(par.data.dtype))

    @torch.no_grad()
    def _apply_spectral_step(self, step_strength: float) -> None:
        if step_strength <= 0.0:
            return
        if self._lora_pairs:
            self._apply_lora_spectral_step(step_strength)
        self._apply_dense_spectral_step(step_strength)

    def step(self, train_loss: Optional[float] = None, skip_optimizer_step: bool = False) -> float:
        """Execute one optimizer step + optional slow-grad filter + closed-loop spectral tail pruning.

        Set `skip_optimizer_step=True` when called from a HuggingFace TrainerCallback (`on_step_end`)
        where `Trainer` already called `optimizer.step()`.
        """
        self.step_count += 1

        if not skip_optimizer_step:
            if self.slow_grad_beta > 0.0:
                alpha_ema = 1.0 - self.slow_grad_beta
                for name, par in self.model.named_parameters():
                    if par.grad is not None:
                        if name not in self._ema_grads:
                            self._ema_grads[name] = par.grad.detach().clone()
                        else:
                            self._ema_grads[name].mul_(self.slow_grad_beta).add_(par.grad.detach(), alpha=alpha_ema)
                        par.grad.add_(self._ema_grads[name], alpha=self.slow_grad_lambda)
            self.optimizer.step()

        gate = self._mem_gate(train_loss)
        release_mult = 0.05 if self.released else 1.0
        eff_strength = self.strength * gate * release_mult
        self._last_active_strength = eff_strength

        if eff_strength > 0.0 and (self.step_count % self.every == 0):
            lr = self._current_lr()
            self._apply_spectral_step(step_strength=lr * eff_strength * self.every)
        return eff_strength

    @torch.no_grad()
    def measure_spectrum(self) -> Dict[str, float]:
        """Measure mean spectral concentration sum(q_k^2), effective rank, and total ||W||_F."""
        concs, effs = [], []
        sq_norm = 0.0
        # Measure LoRA adapters via exact r×r QR+SVD
        for _, pb, pa, sc in self._lora_pairs:
            B = pb.data.float()
            A = pa.data.float()
            if float((B * B).sum().item()) < 1e-12 or float((A * A).sum().item()) < 1e-12:
                continue
            Rb = torch.linalg.qr(B, mode="r").R
            Ra = torch.linalg.qr(A.T, mode="r").R
            s = torch.linalg.svdvals(sc * (Rb @ Ra.T))
            e = s * s
            tot = float(e.sum().item())
            sq_norm += tot
            if tot > 1e-12:
                q = e / tot
                concs.append(float((q * q).sum().item()))
                effs.append(float(torch.exp(-(q * torch.log(q.clamp_min(1e-12))).sum()).item()))
        # Measure target dense 2-D weights
        for name, par in self.model.named_parameters():
            if not self._is_target_dense_param(name, par):
                continue
            W = par.data.float()
            if min(W.shape) > 512:
                _, s, _ = torch.svd_lowrank(W, q=min(32, min(W.shape) - 1), niter=2)
            else:
                s = torch.linalg.svdvals(W)
            e = s * s
            tot = float(e.sum().item())
            sq_norm += tot
            if tot > 1e-12:
                q = e / tot
                concs.append(float((q * q).sum().item()))
                effs.append(float(torch.exp(-(q * torch.log(q.clamp_min(1e-12))).sum()).item()))
        return {
            "spectral_concentration": float(np.mean(concs)) if concs else 0.0,
            "effective_rank": float(np.mean(effs)) if effs else 0.0,
            "weight_norm": float(math.sqrt(max(sq_norm, 0.0))),
        }

    def evaluate(
        self,
        step: Optional[int] = None,
        train_loss: float = 0.0,
        val_loss: Optional[float] = None,
        val_acc: Optional[float] = None,
    ) -> GrokkingSnapshot:
        """Log a checkpoint, update phase & readiness alerts, and check val or label-free auto-release."""
        s_num = self.step_count if step is None else int(step)
        m = self.measure_spectrum()
        alert = "nominal"
        eff_r = m["effective_rank"]
        if eff_r > self._peak_eff_rank:
            self._peak_eff_rank = eff_r

        # 1. Validation-based crystallization tracking & release
        if val_acc is not None:
            if self.grok_step_90 is None and val_acc >= 0.90:
                self.grok_step_90 = s_num
            if self.grok_step_95 is None and val_acc >= 0.95:
                self.grok_step_95 = s_num
            if self.release_val_acc is not None and val_acc >= self.release_val_acc and not self.released:
                self.released = True
                self.release_reason = f"val_acc>={self.release_val_acc}"

        # 2. Label-free geometric plateau auto-release (works even when val_acc is None!)
        if self.label_free_release and not self.released and len(self.history) >= 2 and train_loss < self.mem_loss_threshold:
            prev_r = self.history[-1].effective_rank
            rel_drop = (self._peak_eff_rank - eff_r) / max(self._peak_eff_rank, 1e-6)
            rel_delta = abs(eff_r - prev_r) / max(prev_r, 1e-6)
            if rel_drop >= 0.30 and rel_delta <= 0.03:
                self._stable_rank_streak += 1
                if self._stable_rank_streak >= 2:
                    self.released = True
                    self.release_reason = "label_free_spectral_plateau"
                    alert = "label_free_crystallization_release"
            else:
                self._stable_rank_streak = 0

        # 3. Phase & predictive readiness classification
        if len(self.history) >= 1:
            prev = self.history[-1]
            loss_drop = (prev.val_loss - val_loss) if (val_loss is not None and prev.val_loss is not None) else 0.0
            conc_rise = m["spectral_concentration"] - prev.spectral_concentration
            if (val_acc is not None and val_acc >= 0.90) or self.released:
                self.phase = "crystallized"
                if alert == "nominal" and prev.val_acc is not None and val_acc is not None and prev.val_acc < 0.90 and val_acc >= 0.90:
                    alert = "grokking_crystallized"
            elif train_loss < self.mem_loss_threshold:
                if loss_drop > 0.10 or (conc_rise > 0.015 and loss_drop > 0.02):
                    self.phase = "probabilistic_readiness"
                    if alert == "nominal":
                        alert = "early_probabilistic_readiness"
                    if self.first_readiness_step is None:
                        self.first_readiness_step = s_num
                else:
                    self.phase = "memorization_plateau"
            else:
                self.phase = "fitting"
        else:
            self.phase = "fitting" if train_loss >= self.mem_loss_threshold else "memorization_plateau"

        snap = GrokkingSnapshot(
            step=s_num,
            phase=self.phase,
            train_loss=round(float(train_loss), 5),
            val_loss=None if val_loss is None else round(float(val_loss), 5),
            val_acc=None if val_acc is None else round(float(val_acc), 5),
            spectral_concentration=round(m["spectral_concentration"], 5),
            effective_rank=round(eff_r, 3),
            weight_norm=round(m["weight_norm"], 3),
            active_strength=round(float(self._last_active_strength), 4),
            alert=alert,
        )
        self.history.append(snap)
        if self.verbose:
            print(
                f"[GrokkingHarness step={snap.step:4d} {snap.phase:23s}] "
                f"tr_loss={snap.train_loss:.4f} val_loss={snap.val_loss} val_acc={snap.val_acc} "
                f"conc={snap.spectral_concentration:.3f} eff_r={snap.effective_rank:.1f} "
                f"||W||={snap.weight_norm:.2f} [{snap.alert}]",
                flush=True,
            )
        return snap

    def readiness_lead(self) -> Optional[int]:
        if self.first_readiness_step is not None and self.grok_step_90 is not None:
            return int(self.grok_step_90 - self.first_readiness_step)
        return None

    def to_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "strength": self.strength,
            "dense_backend": self.dense_backend,
            "lora_adapters_tracked": len(self._lora_pairs),
            "final_phase": self.phase,
            "released": self.released,
            "release_reason": self.release_reason,
            "first_readiness_step": self.first_readiness_step,
            "grok_step_90": self.grok_step_90,
            "grok_step_95": self.grok_step_95,
            "readiness_lead": self.readiness_lead(),
            "history": [asdict(s) for s in self.history],
        }

    def summary(self) -> str:
        last = self.history[-1] if self.history else None
        return (
            f"GrokkingHarness(mode={self.mode}, strength={self.strength}, lora={len(self._lora_pairs)}) | "
            f"phase={self.phase} | readiness_step={self.first_readiness_step} | "
            f"grok90={self.grok_step_90} | lead={self.readiness_lead()} | "
            f"released={self.released} ({self.release_reason})"
            + (f" | final_val_acc={last.val_acc} ||W||={last.weight_norm}" if last else "")
        )


class GrokkingTrainerCallback(_HFBaseCallback):
    """Drop-in HuggingFace `TrainerCallback` wrapping `origami.GrokkingHarness`.

    Usage:
        trainer = Trainer(..., callbacks=[origami.GrokkingTrainerCallback(strength=1.2)])
    """

    def __init__(self, **harness_kwargs):
        super().__init__()
        self.harness_kwargs = harness_kwargs
        self.harness: Optional[GrokkingHarness] = None

    def _ensure_init(self, model, optimizer):
        if self.harness is None and model is not None and optimizer is not None:
            self.harness = GrokkingHarness(model, optimizer, **self.harness_kwargs)

    def on_step_end(self, args, state, control, model=None, optimizer=None, **kwargs):
        self._ensure_init(model, optimizer)
        if self.harness is not None:
            tr_loss = state.log_history[-1].get("loss") if getattr(state, "log_history", None) else None
            self.harness.step(train_loss=tr_loss, skip_optimizer_step=True)

    def on_evaluate(self, args, state, control, model=None, optimizer=None, metrics=None, **kwargs):
        self._ensure_init(model, optimizer)
        if self.harness is not None:
            tr_loss = state.log_history[-1].get("loss", 0.0) if getattr(state, "log_history", None) else 0.0
            val_loss = metrics.get("eval_loss") if metrics else None
            val_acc = metrics.get("eval_accuracy") if metrics else None
            self.harness.evaluate(
                step=int(getattr(state, "global_step", self.harness.step_count)),
                train_loss=float(tr_loss),
                val_loss=val_loss,
                val_acc=val_acc,
            )
