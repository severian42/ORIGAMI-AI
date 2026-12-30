"""Optional local decoder adapters. Loading and ownership stay with the caller."""

from __future__ import annotations

from time import perf_counter
from dataclasses import dataclass


@dataclass(frozen=True)
class _Ranked:
    rank: object
    split: object

    def __post_init__(self):
        if not callable(self.rank) or not callable(self.split):
            raise TypeError("Supply rank(input, remaining) and split(text) callbacks")

    def __call__(self, request, choice, remaining):
        # The session accounts for the original receipt before parsing it.
        return self.rank(request, remaining)


def local_generator(
    model,
    tokenizer,
    *,
    backend,
    prompt=None,
    max_tokens=128,
    max_input=4096,
    chat=True,
    chat_options=None,
    delimiter=None,
):
    """Adapt an already loaded single-device HF or MLX decoder to TaskSession.run."""
    from .task_session import Draft

    if backend not in ("hf", "mlx"):
        raise ValueError("Choose hf or mlx")
    if (
        type(max_tokens) is not int
        or max_tokens < 1
        or type(max_input) is not int
        or max_input < 1
    ):
        raise ValueError("Provide positive token limits")
    if prompt is not None and not callable(prompt):
        raise TypeError("Provide prompt(input, choice)")
    if delimiter is not None and (type(delimiter) is not str or not delimiter):
        raise ValueError("Provide a nonempty answer delimiter")
    opts = dict(chat_options or {})
    if backend == "hf":
        import torch

        if model.training or getattr(model.config, "is_encoder_decoder", False):
            raise ValueError("Use an eval-mode causal decoder")
    else:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

    def generate(request, choice, remaining):
        started = perf_counter()
        text = prompt(request, choice) if prompt else request
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Render a nonempty text prompt")
        if chat:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                tokenize=False,
                **opts,
            )
        ids = tokenizer.encode(text, add_special_tokens=not chat)
        if not 1 <= len(ids) <= max_input:
            raise ValueError("Prompt outside input budget")
        cap = min(max_tokens, remaining)
        if cap < 1:
            raise ValueError("No tokens remaining")
        if backend == "hf":
            tokens = torch.tensor([ids], device=model.device)
            cfg = model.generation_config
            eos = cfg.eos_token_id
            if eos is None:
                eos = tokenizer.eos_token_id
            stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
            if not stops or None in stops:
                raise ValueError("Require an explicit EOS token")
            with torch.inference_mode():
                result = model.generate(
                    input_ids=tokens,
                    attention_mask=torch.ones_like(tokens),
                    max_new_tokens=cap,
                    do_sample=False,
                    num_beams=1,
                    num_return_sequences=1,
                    pad_token_id=(
                        tokenizer.pad_token_id
                        if tokenizer.pad_token_id is not None
                        else min(stops)
                    ),
                    eos_token_id=sorted(stops),
                    return_dict_in_generate=False,
                )
            generated = result[0, len(ids) :].tolist()
            count = len(generated)
            complete = bool(count and generated[-1] in stops)
            output = tokenizer.decode(generated, skip_special_tokens=True)
        else:
            parts = []
            last = None
            for last in stream_generate(
                model,
                tokenizer,
                prompt=ids,
                max_tokens=cap,
                sampler=make_sampler(temp=0),
            ):
                parts.append(last.text)
            if last is None:
                raise ValueError("No model response")
            count = last.generation_tokens
            complete = last.finish_reason == "stop"
            output = "".join(parts)
        if delimiter is not None and delimiter in output:
            output = output.partition(delimiter)[0]
            complete = True
        return Draft(
            output.strip() if complete else "",
            int(count),
            perf_counter() - started,
            prompt_tokens=len(ids),
            model_calls=1,
            truncated=not complete,
        )

    return generate
