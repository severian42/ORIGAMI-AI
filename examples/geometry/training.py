"""Two steps on a tiny local network, with an opt-in anchored optimizer scope."""

import torch
import origami


def main():
    torch.manual_seed(8)
    model = torch.nn.Sequential(
        torch.nn.Linear(12, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)
    )
    plan = origami.auto_plan(model, names=["0.weight"])
    x = torch.randn(16, 12)
    y = (x[:, 0] > 0).long()
    irrelevant = x.clone()
    irrelevant[:, 1] *= -1
    relevant = x.clone()
    relevant[:, 0] *= -1
    with plan.training(every=1, max_loss=1.25, rate=0.05) as anchor:
        opt = torch.optim.AdamW(anchor.parameters, lr=0.001)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            h = model[:2](x)
            ce = torch.nn.functional.cross_entropy(model[2](h), y)
            auxiliary = origami.selectivity_loss(
                h, model[:2](irrelevant), model[:2](relevant)
            )
            (ce + auxiliary).backward()
            opt.step()
            anchor.after_step(float(ce.detach()))
        print(plan, anchor.measure())


if __name__ == "__main__":
    main()
