"""Empirical cache check on a supplied token prefix. No implicit generation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CacheReport:
    use_cache: bool
    reason: str
    compared: int
    max_logit_error: float | None
    forwards: int


def check_cache(model, input_ids, *, steps=4, atol=1e-3, rtol=1e-4):
    """Compare full and incremental HF logits on actual tokens, including top-1.

    For an eval-mode causal LM returning past_key_values. This is a bounded
    diagnostic, not a guarantee on other contexts. Nothing is persisted.
    """
    import inspect
    import torch
    from .anchoring import _number

    if (
        type(steps) is not int
        or not 1 <= steps <= 32
        or not torch.is_tensor(input_ids)
        or input_ids.dtype != torch.long
        or input_ids.ndim != 2
        or input_ids.shape[0] != 1
        or not steps < input_ids.shape[1] <= 4096
    ):
        raise ValueError(
            "Use a single torch.long sequence with steps < length <= 4096 and 1–32 steps"
        )
    if any(m.training for m in model.modules()):
        raise ValueError("Set the model to eval mode before comparing caches")
    atol, rtol = _number(atol), _number(rtol)
    n = input_ids.shape[1]
    worst = 0.0
    sig = inspect.signature(model.forward).parameters
    cache_name = "cache" if "cache" in sig else "past_key_values"
    calls = 0
    compared = 0

    def last(ids, **kwargs):
        nonlocal calls
        calls += 1
        if "logits_to_keep" in sig:
            kwargs["logits_to_keep"] = 1
        out = model(input_ids=ids, **kwargs)
        z = out.logits[0, -1].detach().float().clone()
        if z.ndim != 1 or not torch.isfinite(z).all().item():
            raise ArithmeticError("Nonfinite or malformed logits")
        return z, getattr(out, cache_name, None)

    with torch.inference_mode():
        cache = None
        for i in range(n - steps, n + 1):
            truth, _ = last(input_ids[:, :i], use_cache=False)
            try:
                if cache is None:
                    z, cache = last(input_ids[:, :i], use_cache=True)
                else:
                    z, cache = last(
                        input_ids[:, i - 1 : i], use_cache=True, **{cache_name: cache}
                    )
            except torch.OutOfMemoryError:
                raise
            except (
                TypeError,
                ValueError,
                RuntimeError,
                ArithmeticError,
                NotImplementedError,
            ) as exc:
                return CacheReport(
                    False, "cache_error:" + type(exc).__name__, compared, None, calls
                )
            if cache is None or z.shape != truth.shape:
                return CacheReport(False, "unsupported_cache", compared, None, calls)
            compared += 1
            worst = max(worst, (z - truth).abs().max().item())
            if (
                not torch.allclose(z, truth, atol=atol, rtol=rtol)
                or z.argmax().item() != truth.argmax().item()
            ):
                return CacheReport(False, "logits_differ", compared, worst, calls)
    return CacheReport(True, "matched_probe", compared, worst, calls)
