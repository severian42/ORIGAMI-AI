from pathlib import Path
from origami.evolve.correction import _read, CorrectionPolicy, _atomic
import sys
from time import monotonic
import numpy as np

for q in sorted(Path(sys.argv[1]).glob("*/dev.json")):
    p = q.parent
    start = monotonic()
    dev = _read(q)
    pol, tr = CorrectionPolicy.calibrate(_read(p / "fit.json"), dev)
    print(p.name, {k: v.get("pick") for k, v in tr.items()})
    if len(sys.argv) > 2:
        pol.save(p / "control.json")
        _atomic(p / "selection.json", dict(selection=tr, seconds=monotonic() - start))
        restored = CorrectionPolicy.load(p / "control.json")
        assert restored._record == pol._record
        for k in tr:
            assert np.array_equal(
                restored.prescribe(dev["x"], k)[0], pol.prescribe(dev["x"], k)[0]
            )
