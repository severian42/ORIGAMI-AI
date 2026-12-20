"""Single-device, local-only LoRA with prompt-masked causal cross entropy."""

from pathlib import Path
import math
import numpy as np
from .core import batches
from .data import load


def fingerprint(model):
    """Bind plans to local weights, configuration and tokenizer assets."""
    import hashlib

    root = Path(model)
    digest = hashlib.sha256()
    for f in sorted(
        p
        for p in root.iterdir()
        if p.is_file()
        and p.suffix in {".safetensors", ".json", ".model", ".txt", ".jinja"}
    ):
        digest.update(f.name.encode("utf8") + b"\0")
        h = hashlib.sha256()
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(4194304), b""):
                h.update(block)
        digest.update(h.digest())
    return digest.hexdigest()


class LanguageTask:
    def __init__(
        self,
        model,
        data,
        *,
        seed=42,
        lr=0.0005,
        rank=8,
        device="auto",
        max_length=256,
        targets="q_proj,v_proj",
        layers=None,
        eval_batch=4,
        include_test=True,
        train_only=False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model

        if not Path(model).is_dir():
            raise ValueError("Give a local Transformers model directory")
        if (
            rank < 1
            or max_length < 2
            or not math.isfinite(lr)
            or lr <= 0
            or eval_batch < 1
        ):
            raise ValueError("Invalid model settings")
        self.torch = torch
        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        self.device = device
        torch.manual_seed(seed)
        parts, self.info = load(data, include_test, train_only)
        self.sources = sorted(self.info["counts"]["train"])
        self.skills = sorted(self.info["counts"].get("probe", {}))
        tok = self.tokenizer = AutoTokenizer.from_pretrained(
            str(model), local_files_only=True, trust_remote_code=False
        )
        if tok.eos_token_id is None:
            raise ValueError("Tokenizer must provide EOS")
        self.pad = (
            tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        )
        used = set()

        def encode(r):
            x = tok.encode(r["prompt"], add_special_tokens=False)
            y = tok.encode(r["completion"], add_special_tokens=False)
            if not x or not y:
                raise ValueError("Prompt and completion both need tokens")
            if tuple(x) in used:
                raise ValueError("Duplicate tokenized prompt")
            used.add(tuple(x))
            if y[-1] != tok.eos_token_id:
                y.append(tok.eos_token_id)
            if len(x) + len(y) > max_length:
                raise ValueError(
                    f"Sequence exceeds max_length={max_length}. Shorten it or raise the limit."
                )
            return x + y, len(x)

        self.pool = [
            [encode(r) for r in parts["train"] if r["source"] == s]
            for s in self.sources
        ]
        self.sizes = list(map(len, self.pool))
        self.val = {
            k: {s: [encode(r) for r in rows if r["skill"] == s] for s in self.skills}
            for k, rows in parts.items()
            if k != "train"
        }
        base = AutoModelForCausalLM.from_pretrained(
            str(model),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        if max_length > getattr(base.config, "max_position_embeddings", max_length):
            raise ValueError("max_length exceeds model context")
        kw = {}
        if layers is not None:
            n = base.config.num_hidden_layers
            if not 1 <= layers <= n:
                raise ValueError("Invalid last-layer count")
            kw["layers_to_transform"] = list(range(n - layers, n))
        config = LoraConfig(
            r=rank,
            lora_alpha=rank * 2,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[s.strip() for s in targets.split(",")],
            **kw,
        )
        self.model = get_peft_model(base, config).to(device)
        self.model.config.use_cache = False
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.start = [p.detach().clone() for p in self.params]
        self.lr = lr
        self.eval_batch = eval_batch
        self.info.update(
            checkpoint_sha256=fingerprint(model),
            model=Path(model).resolve().name,
            device=device,
            lr=lr,
            rank=rank,
            targets=targets,
            layers=layers,
            max_length=max_length,
            trainable=sum(p.numel() for p in self.params),
            torch=str(torch.__version__),
            loss="completion NLL in nats per token, example mean",
        )

    def loss(self, rows):
        torch = self.torch
        n = max(len(x) for x, prefix in rows)
        ids = torch.tensor(
            [x + [self.pad] * (n - len(x)) for x, prefix in rows], device=self.device
        )
        pos = torch.arange(n, device=self.device)[None, :]
        mask = (
            pos
            < torch.tensor([len(x) for x, prefix in rows], device=self.device)[:, None]
        )
        target = mask & (
            pos >= torch.tensor([p for x, p in rows], device=self.device)[:, None]
        )
        logits = self.model(
            input_ids=ids, attention_mask=mask.long(), use_cache=False
        ).logits
        labels = ids[:, 1:].masked_fill(~target[:, 1:], -100)
        ce = torch.nn.functional.cross_entropy(
            logits[:, :-1].transpose(1, 2).float(),
            labels,
            reduction="none",
            ignore_index=-100,
        )
        return ce.sum(1) / target.sum(1)

    def train(self, counts, steps, seed):
        torch = self.torch
        torch.manual_seed(seed)
        with torch.no_grad():
            for p, w in zip(self.params, self.start):
                p.copy_(w)
        self.model.zero_grad(set_to_none=True)
        self.model.train()
        opt = torch.optim.AdamW(self.params, lr=self.lr, weight_decay=0.0)
        total = labels = 0
        for batch in batches(counts, self.sizes, steps, seed):
            rows = [self.pool[i][j] for i, j in batch]
            total += sum(len(x) for x, p in rows)
            labels += sum(len(x) - p for x, p in rows)
            opt.zero_grad(set_to_none=True)
            loss = self.loss(rows).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
            opt.step()
        self.work = dict(tokens=total, supervised_tokens=labels)

    def evaluate(self, split):
        self.model.eval()
        with self.torch.no_grad():
            n = self.eval_batch
            return {
                s: float(
                    np.mean(
                        [
                            v
                            for i in range(0, len(rows), n)
                            for v in self.loss(rows[i : i + n]).cpu().tolist()
                        ]
                    )
                )
                for s, rows in self.val[split].items()
            }

    def save(self, path):
        self.model.save_pretrained(
            path, safe_serialization=True, save_embedding_layers=False
        )
        self.tokenizer.save_pretrained(path)
