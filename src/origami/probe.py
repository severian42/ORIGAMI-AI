def label_probe(task):
    """Cache a small Llama probe and project only the label-predicting positions."""
    torch = task.torch
    rows = [row for skill in task.skills for row in task.val["probe"][skill]]
    if not rows or len(rows) > 64 or any(len(x) - p != 2 for x, p in rows):
        raise ValueError(
            "Fast probe requires at most 64 one-token labels followed by EOS"
        )
    sizes = [len(task.val["probe"][s]) for s in task.skills]
    n = max(len(x) for x, p in rows)
    ids = torch.tensor(
        [x + [task.pad] * (n - len(x)) for x, p in rows], device=task.device
    )
    positions = torch.tensor([p - 1 for x, p in rows], device=task.device)
    batch = torch.arange(len(rows), device=task.device)
    targets = ids[batch, positions + 1]
    mask = (
        torch.arange(n, device=task.device)[None, :] < positions[:, None] + 3
    ).long()
    base = task.model.get_base_model()
    if base.config.model_type != "llama":
        raise ValueError("Fast probe requires the Llama model architecture")

    @torch.no_grad()
    def fast():
        task.model.eval()
        hidden = base.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        scores = base.lm_head(hidden[batch, positions])
        loss = torch.nn.functional.cross_entropy(
            scores.float(), targets, reduction="none"
        )
        return torch.stack([v.mean() for v in loss.split(sizes)]).cpu().numpy()

    return fast
