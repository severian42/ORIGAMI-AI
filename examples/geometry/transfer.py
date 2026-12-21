"""A toy representation-transfer test. No language generation or saved states."""

import origami
import numpy as np
import json


def states(name, prompts):
    with origami.from_pretrained(name) as m:
        x = m.states(prompts, layer=m.layers[-1])
        return x.astype(float), m.info, m.work


def main(panel="original"):
    objects = "chair hat bike shirt door brush bag vase train truck wall cup stool box coat shoe desk car pen flag shelf cart house plane kite toy mug pot sign suitcase bench balloon".split()
    if panel == "fresh":
        objects = "guitar scarf helmet blanket notebook window taxi sweater badge ladder ring bottle van package banner button pillow bicycle plate jacket sock bowl ribbon kettle clock carpet marker wagon tie drum envelope basket".split()
    if panel == "check":
        objects = "pencil mirror rock laptop purse tray earring camera barrel flute handle refrigerator wheel comb shovel lantern paintbrush frisbee cabinet hoodie rail umbrella drone motorcycle birdhouse sticker eraser fountain mailbox toolbox key fork".split()
    colors = "red blue yellow green".split()
    prompts = [f"The {o} is {c}. Color:" for o in objects for c in colors]
    groups = [o for o in objects for _ in colors]
    x, s, sw = states("smollm2", prompts)
    z, t, tw = states("qwen2.5", prompts)
    # Frozen native nearest-centroid readout, learned on fit objects only.
    means = z[:64].reshape(16, 4, -1).mean(0)
    read = (means - means.mean(0)).T
    split = ["fit"] * 64 + ["tune"] * 16 + ["confirm"] * 16

    def audit(source):
        bridge = origami.fit_bridge(
            source, z[:96], split=split, groups=groups[:96], receiver=read
        )
        h = bridge.transform(x[96:])

        def correct(a):
            return int(
                np.sum(
                    np.argmin(((a[:, None] - means) ** 2).sum(-1), axis=1)
                    == np.arange(len(a)) % 4
                )
            )

        return dict(
            method=bridge.method,
            accepted=bridge.accepted,
            report=bridge.report,
            native=correct(z[96:]),
            transferred=correct(h) if h is not None else None,
            total=len(x) - 96,
        )

    def shuffle(seed):
        scrambled = x[:96].copy()
        scrambled[:64] = scrambled[np.random.default_rng(seed).permutation(64)]
        return audit(scrambled)

    print(
        json.dumps(
            dict(
                source=s,
                target=t,
                work=[sw, tw],
                paired=audit(x[:96]),
                shuffled=[shuffle(i) for i in range(7, 39)],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "original")
