"""Synthetic paired stress test, not a pretrained accuracy benchmark."""

import json
import time
import torch
import numpy as np
from torch.nn.functional import cross_entropy
from origami import DeltaAnchor


def trial(seed):
    gen = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=gen)

    ref = draw(4, 32) * 0.15
    tasks = []
    for _ in range(3):
        goal = ref + draw(4, 32) * 0.15
        x = draw(832, 32)
        y = (x @ goal.T).argmax(-1)
        indices = torch.randint(320, (60, 32), generator=gen)
        tasks.append((x, y, indices))
    names = ["fixed", "adamw", "always", "original", "previous"]
    for arm in np.random.default_rng(seed).permutation(names):
        model = torch.nn.Linear(32, 4, bias=False)
        with torch.no_grad():
            model.weight.copy_(ref)
        history = []
        applied = 0
        losses = []
        start = time.perf_counter()
        for stage, (x, y, indices) in enumerate(tasks):
            if arm not in ("adamw", "fixed") and (stage == 0 or arm == "previous"):
                anchor = DeltaAnchor(
                    model.named_parameters(), max_loss=None if arm == "always" else 1.25
                )
            if arm != "fixed":
                opt = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.05)
                for idx in indices:
                    opt.zero_grad(set_to_none=True)
                    loss = cross_entropy(model(x[idx]), y[idx])
                    loss.backward()
                    losses.append(float(loss.detach()))
                    opt.step()
                    if arm != "adamw":
                        applied += int(anchor.after_step(losses[-1]))
            with torch.no_grad():
                history.append(
                    [
                        float((model(a[320:]).argmax(-1) == b[320:]).float().mean())
                        for a, b, _ in tasks
                    ]
                )
        elapsed = time.perf_counter() - start
        yield dict(
            arm=str(arm),
            seed=seed,
            history=history,
            loss=losses,
            elapsed=elapsed,
            applied=applied,
            mean=float(np.mean(history[-1])),
            bwt=float(np.mean([history[-1][t] - history[t][t] for t in (0, 1)])),
            drift=float((model.weight.detach() - ref).norm()),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    list(trial(99))  # optimizer initialization and timing warmup only
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                rows=[r for i in range(100, 112) for r in trial(i)],
            )
        )
    )
