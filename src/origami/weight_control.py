"""Convenience interface for G05. Only for the cyclic squared-MLP benchmark."""

from dataclasses import replace
from .grok_control import GrokController, Action
from .recovery import recover_symmetry


class WeightController(GrokController):
    """Choose the pairing once from a fitted model and run a fixed schedule.

    No examples are used to choose the pairing. Training still needs labeled
    examples. The estimator assumes that a cyclic relation exists. It cannot
    tell you whether that assumption is justified.
    """

    def __init__(self, *, incoherent=False):
        super().__init__(
            [
                Action(
                    "product-fast",
                    mode="matched",
                    lr=0.035,
                    period=10,
                    keep=1,
                    strength=1.0,
                    shrink=0.1,
                )
            ]
        )
        self.incoherent = incoherent

    def decide(self, net):
        self.selected = None
        report = recover_symmetry(
            net[0].weight, net[2].weight, incoherent=self.incoherent
        )
        self.selected = replace(self.actions[0], pairing=report["pairing"])
        return dict(**report, selected=self.selected.name, signed=not self.incoherent)
