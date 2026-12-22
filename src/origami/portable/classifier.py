"""Frozen single-label Transformer receivers. Imports Torch only on demand."""

import hashlib
import json
import re

import numpy as np

from .backend import identity, resolve_hf, select_device
from .session import Session, _finite, _serial
from .sensitivity import Replacement

FAMILIES = ("bert", "roberta", "xlm-roberta", "deberta-v2")


class _Encoder:
    def __init__(self, root, device, max_weight_gb):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from safetensors import safe_open

        config = root / "config.json"
        raw = json.loads(config.read_text())
        if not isinstance(raw, dict):
            raise ValueError("Expected a classifier configuration object")
        family = raw.get("model_type")
        labels = raw.get("id2label")
        if labels is not None:
            if (
                not isinstance(labels, dict)
                or set(labels) != {str(i) for i in range(len(labels))}
                or not all(isinstance(x, str) and x.strip() for x in labels.values())
            ):
                raise ValueError(
                    "Expected contiguous classifier label IDs starting at zero"
                )
            mapping = raw.get("label2id")
            if mapping is not None and mapping != {
                v: int(k) for k, v in labels.items()
            }:
                raise ValueError("Classifier label mappings disagree")
            if raw.get("num_labels", len(labels)) != len(labels):
                raise ValueError("Classifier label count mismatch")
        if (
            family not in FAMILIES
            or raw.get("problem_type") not in (None, "single_label_classification")
            or raw.get("quantization_config")
            or (root / "adapter_config.json").exists()
        ):
            raise ValueError(
                "Choose a dense single-label BERT, RoBERTa, XLM-R or DeBERTa v2/v3 classifier"
            )
        weight = root / "model.safetensors"
        if not weight.is_file():
            raise ValueError("Classifier needs a single model.safetensors file")
        if weight.stat().st_size * 2 > max_weight_gb * 1e9:
            raise MemoryError(
                "Classifier weights exceed the configured storage estimate"
            )
        with safe_open(str(weight), framework="pt", device="cpu") as f:
            keys = set(f.keys())
        depth = raw.get("num_hidden_layers")
        blocks = {
            int(m[1]) for k in keys if (m := re.search(r"\.encoder\.layer\.(\d+)\.", k))
        }
        if (
            type(depth) != int
            or depth < 4
            or len(blocks) != depth
            or blocks != set(range(depth))
        ):
            raise ValueError(
                "Classifier block count disagrees with weights or is below four"
            )
        self.torch = torch
        self.device = select_device(torch, device)
        opts = dict(local_files_only=True, trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(root, **opts)
        model, info = AutoModelForSequenceClassification.from_pretrained(
            root, use_safetensors=True, output_loading_info=True, **opts
        )
        if any(
            info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")
        ) or any(
            k not in keys or param.is_meta for k, param in model.named_parameters()
        ):
            raise ValueError(
                "Incomplete classifier checkpoint or missing classification head"
            )
        # Older exports may persist index buffers which modern HF rebuilds.
        extra = (keys | set(info.get("unexpected_keys", ()))) - set(model.state_dict())
        ignored = {
            model.base_model_prefix + ".embeddings." + suffix
            for suffix in ("position_ids", "token_type_ids")
        }
        if extra - ignored:
            raise ValueError(
                "Unexpected classifier weights. Verify the model architecture"
            )
        cfg = model.config
        self.labels = tuple(cfg.id2label[i] for i in range(cfg.num_labels))
        if (
            not 2 <= len(self.labels) <= 256
            or len(set(self.labels)) != len(self.labels)
            or not all(
                isinstance(x, str) and x.strip() and len(x) <= 128 for x in self.labels
            )
        ):
            raise ValueError("Expected 2–256 distinct class names")
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.layers = model.base_model.encoder.layer
        self.depth = len(self.layers)
        self.width = cfg.hidden_size
        self.dtype = str(next(model.parameters()).dtype)
        self.kind = "hf/classifier/" + family
        self.tokenizer = tok
        offset = cfg.pad_token_id + 1 if family in ("roberta", "xlm-roberta") else 0
        self.context = min(
            tok.model_max_length, cfg.max_position_embeddings - offset, 512
        )
        files = [weight, config] + sorted(
            f
            for f in root.iterdir()
            if f.is_file() and f != config and f.suffix in (".json", ".txt", ".model")
        )
        self.fingerprint = hashlib.sha256(
            (identity(files) + type(tok).__name__ + str(self.labels)).encode()
        ).hexdigest()

    def encode(self, text):
        args = (text,) if isinstance(text, str) else text
        t = self.tokenizer(*args, truncation=False, return_attention_mask=False)
        ids = t.input_ids
        if not ids or ids[0] != self.tokenizer.cls_token_id:
            raise ValueError("Expected a leading classification token")
        return list(zip(ids, t.get("token_type_ids", [0] * len(ids)), strict=True))

    def run(self, ids, depths, edit, steps):
        torch = self.torch
        tokens, types = zip(*ids)
        kwargs = {"input_ids": torch.tensor([tokens], device=self.device)}
        if "token_type_ids" in self.tokenizer.model_input_names:
            kwargs["token_type_ids"] = torch.tensor([types], device=self.device)
        states = {}

        def hook(i):
            def apply(module, args, out):
                h = out[0] if isinstance(out, tuple) else out
                if i in depths:
                    x = h[0].float()
                    states[i] = torch.stack(
                        [x[0], torch.nn.functional.normalize(x, dim=-1).mean(0)]
                    )
                if edit is None or edit[0] != i:
                    return
                updated = h.clone()
                v = edit[1]
                if isinstance(v, Replacement):
                    updated[0, 0] = torch.as_tensor(
                        v.value, device=h.device, dtype=h.dtype
                    )
                else:
                    original = h[0, 0].float()
                    length = original.norm()
                    move = torch.as_tensor(v, device=h.device, dtype=torch.float32)
                    new = (
                        torch.nn.functional.normalize(original + length * move, dim=0)
                        * length
                    )
                    updated[0, 0] = new.to(h.dtype)
                return (updated, *out[1:]) if isinstance(out, tuple) else updated

            return apply

        handles = []
        with torch.inference_mode():
            try:
                for i in set(depths) | ({edit[0]} if edit else set()):
                    handles.append(self.layers[i - 1].register_forward_hook(hook(i)))
                z = self.model(**kwargs, return_dict=True).logits[0]
                if set(states) != set(depths) or z.shape != (len(self.labels),):
                    raise RuntimeError("Unexpected classifier interface")
                return (
                    {k: v.cpu().numpy().copy() for k, v in states.items()},
                    z.float().cpu().numpy().copy(),
                    [],
                )
            finally:
                for handle in handles:
                    handle.remove()


class _ClassificationSession(Session):
    def _valid_input(self, x):
        return isinstance(x, str) or (
            type(x) == tuple and len(x) == 2 and all(isinstance(t, str) for t in x)
        )

    def _ids(self, text, extra=0):
        if not self._valid_input(text) or any(
            not x.strip() or len(x) > 8192
            for x in ((text,) if isinstance(text, str) else text)
        ):
            raise ValueError(
                "Use a text or (text, hypothesis) tuple with 1–8192 characters per field"
            )
        ids = self._backend.encode(text)
        if len(ids) > self._backend.context:
            raise ValueError("Classifier input exceeds the session token limit")
        return ids

    @_serial
    def classify(self, text, relation=None, *, strength=0.25, layer=None):
        edit = self._edit(relation, strength, layer)
        ids = self._ids(text)
        labels = self._backend.labels

        def result(z):
            scores = z.astype(float)
            p = np.exp(scores - scores.max())
            winner = int(scores.argmax())
            return dict(
                label=labels[winner] if (scores == scores[winner]).sum() == 1 else None,
                logits=dict(zip(labels, scores.tolist())),
                probabilities=dict(zip(labels, (p / p.sum()).tolist())),
            )

        z = self._run(ids)[1]
        if edit is None:
            return result(z)
        try:
            changed = self._run(ids, edit)[1]
            if not np.array_equal(self._run(ids)[1], z):
                raise RuntimeError("Restore check failed, session closed")
        except BaseException:
            self.close()
            raise
        return dict(original=result(z), edited=result(changed), restored=True)


class ClassifierSession:
    """Restricted interface for classification. No generation or KV state."""

    def __init__(self, backend, layers):
        s = self._session = _ClassificationSession(backend)
        if layers is not None:
            if (
                not isinstance(layers, (list, tuple))
                or len(layers) != 3
                or any(type(x) != int or not 1 <= x <= backend.depth for x in layers)
                or sorted(set(layers)) != list(layers)
            ):
                raise ValueError("Choose three increasing one-based block numbers")
            s.layers = tuple(layers)
        s.info.update(layers=s.layers, labels=backend.labels, position="CLS")
        self.labels = backend.labels

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._session.close()

    def __dir__(self):
        return sorted(set(super().__dir__()) | self._public)

    _public = frozenset(
        {
            "layers",
            "profile",
            "info",
            "work",
            "width",
            "measure",
            "learn",
            "states",
            "match",
            "reconstruct",
            "sensitivity",
            "classify",
        }
    )

    def __getattr__(self, name):
        if name in self._public:
            return getattr(self._session, name)
        raise AttributeError(name)


def from_classifier(
    model, *, device="cpu", revision=None, layers=None, max_weight_gb=4
):
    """Open an offline folder or cached HF classifier ID. Pass layers=(8,10,12) to override defaults."""
    _finite(max_weight_gb, 0.001, 128)
    try:
        root = resolve_hf(model, False, revision)
    except FileNotFoundError:
        raise FileNotFoundError(
            "Classifier unavailable offline. Supply a local safetensors folder or a cached HF classifier ID."
        ) from None
    return ClassifierSession(_Encoder(root, device, max_weight_gb), layers)
