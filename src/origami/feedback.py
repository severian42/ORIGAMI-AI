"""Closed-loop alternative to selecting a fixed projection schedule."""

from dataclasses import replace
from .grok_control import GrokController, recover_pairing, project_, spectra


def alignment(weight, pairing):
    """Fraction of mixed non-DC energy on matched absolute frequencies, in [0,1]."""
    import torch

    with torch.no_grad():
        e = spectra(weight)[:, :, 1:].abs().square()
        total = (e[:, 0].sum(1) * e[:, 1].sum(1)).sum()
        paired = (e[:, 0] * e[:, 1, list(pairing)]).sum()
        if not torch.isfinite(total) or total <= 0:
            raise ValueError("Undefined mixed interaction energy")
        return (paired / total).item()


class FeedbackController(GrokController):
    """Check pair alignment periodically. Supply replay offsets for timing ablation."""

    def __init__(self, action, threshold=0.75, replay=None):
        if action.mode != "matched" or not 0 <= threshold <= 1:
            raise ValueError("Expected a matched action and threshold in [0,1]")
        super().__init__([action])
        self.threshold = threshold
        self.replay = None if replay is None else frozenset(replay)
        self.measurements = []

    def decide(self, net, x, y, monitor=None):
        slope, pairing = recover_pairing(x, y)
        self.selected = replace(self.actions[0], pairing=pairing)
        self.measurements = []
        return dict(slope=slope, pairing=pairing, selected=self.selected.name)

    def before_step(self, net, optimizer, offset):
        a = self.selected
        if a is None:
            raise RuntimeError("Call decide before training")
        for group in optimizer.param_groups:
            group.update(lr=a.lr, weight_decay=a.decay)
        if offset % a.period == 0:
            energy = alignment(net[0].weight, a.pairing)
            pulse = (
                energy < self.threshold
                if self.replay is None
                else offset in self.replay
            )
            self.measurements.append(dict(step=offset, alignment=energy, pulse=pulse))
            if pulse:
                project_(net[0].weight, a)
