"""Standalone verification. Uses ordinary Transformers logits without ORIGAMI."""

import torch, numpy as np, json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from hashlib import sha256
from time import perf_counter

start = perf_counter()
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = (
    AutoModelForCausalLM.from_pretrained(
        "exported", local_files_only=True, use_safetensors=True, dtype=torch.float32
    )
    .to(device)
    .eval()
)
tok = AutoTokenizer.from_pretrained("exported", local_files_only=True)
labels = np.load("records/model.npz")["labels"].tolist()
reference = np.load("runs/adaptive-0-42.npz")
outputs = {}
with torch.inference_mode():
    for task in ("sst2", "mrpc", "rte", "copa"):
        texts = json.loads(Path(task + ".json").read_text())
        items = [tok.encode(x, add_special_tokens=False) for q in texts for x in q]
        hashes = [
            sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest() for x in items
        ]
        assert (
            hashes
            == np.load(f"records/{task}-validation.npz")["key"].flatten().tolist()
        )
        value = np.zeros(len(items))
        indices = sorted(range(len(items)), key=lambda i: len(items[i]))
        while indices:
            n = min(32, len(indices))
            while n * len(items[indices[n - 1]]) > 2048:
                n -= 1
            group, indices = indices[:n], indices[n:]
            length = len(items[group[-1]])
            inputs = torch.tensor(
                [items[i] + [0] * (length - len(items[i])) for i in group],
                device=device,
            )
            positions = torch.tensor([len(items[i]) - 1 for i in group], device=device)
            logits = model(inputs, use_cache=False).logits[
                torch.arange(n, device=device), positions
            ]
            value[group] = (logits[:, labels[0]] - logits[:, labels[1]]).cpu().numpy()
        actual = value.reshape(-1, 2)
        outputs[task] = actual
        cached = reference[task][-1]
        print(
            task,
            len(value),
            float(abs(actual - cached).max()),
            int(((actual > 0) != (cached > 0)).sum()),
            flush=True,
        )
np.savez("standalone.npz", **outputs)
print("Seconds", perf_counter() - start)
