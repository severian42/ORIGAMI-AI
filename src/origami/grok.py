"""Experimental PyTorch aids for controlled delayed-generalization studies."""


def sustained_hit(points, threshold=0.9, count=5):
    """First checkpoint of a sustained run, or None if unconfirmed."""
    if count < 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold or count")
    streak = 0
    previous = -1
    for step, accuracy in points:
        if step <= previous or not 0 <= accuracy <= 1:
            raise ValueError("Expected increasing steps and valid accuracy")
        previous = step
        if accuracy >= threshold:
            if streak == 0:
                first = step
            streak += 1
            if streak == count:
                return first
        else:
            streak = 0
    return None


def centered_logits(logits):
    return logits - logits.mean(-1, keepdim=True)


def relation_penalty(logits, groups):
    """Average within-group variance of centered logits. Use training rows only."""
    import torch

    if logits.ndim != 2 or not len(logits) or groups.shape != (len(logits),):
        raise ValueError("Expected [rows, classes] logits and one group per row")
    z = centered_logits(logits.float())
    _, inverse, counts = torch.unique(groups, return_inverse=True, return_counts=True)
    sums = z.new_zeros((len(counts), z.shape[1])).index_add(0, inverse, z)
    return (z - (sums / counts[:, None])[inverse]).square().mean()


def completion_penalty(logits, labels, *, mode="group"):
    """One shared-vocabulary label per row. labels masks prompt with -100.

    Pass unshifted causal-LM labels. First supervised token defines the group.
    This interface assumes single-token classifications, optionally followed by EOS.
    """
    import torch

    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError(
            "Provide full [batch,time,vocabulary] logits and aligned labels"
        )
    mask = labels.ne(-100)
    if not mask.any(1).all() or mask[:, 0].any():
        raise ValueError("Every row needs a masked prompt followed by a target")
    pos = mask.int().argmax(1)
    rows = torch.arange(len(labels), device=labels.device)
    scores = logits[rows, pos - 1].float()
    if mode == "shrink":
        return centered_logits(scores).square().mean()
    if mode != "group":
        raise ValueError("Expected group or shrink")
    groups = labels[rows, pos]
    if groups.unique().numel() == len(groups):
        raise ValueError("No repeated labels in batch")
    return relation_penalty(scores, groups)
