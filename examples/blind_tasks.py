"""Can a cheap label identify a parcel's depot? Run offline with the base package."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from origami import Draft, Evolve

# The host supplies the catalog and permitted measurements. Two depots use blue.
CATALOG = {
    "east": {"color": "blue", "stamp": 11},
    "west": {"color": "gold", "stamp": 12},
    "south": {"color": "blue", "stamp": 13},
}


def main():
    rows = [{"id": "box-7", "input": "label-77"}]
    scans = {"label-77": {"color": "blue", "stamp": 13}}
    options = dict(
        choices=["east", "west"],
        generate=lambda ticket, site, left: Draft(site, 0, model_calls=0),
        probes={"color": 1, "stamp": 2},
        predict=lambda ticket, site, keys: [CATALOG[site][q] for q in keys],
        observe=lambda ticket, key: scans[ticket][key],
        max_reads=1,
        budget=2,
    )

    with TemporaryDirectory() as tmp:
        root = Path(tmp)

        def session(arm):
            return Evolve.task(root / (arm + ".sqlite"), scope="parcel/v1")

        # Freeze both arms before looking up any reference. Keep exports private.
        for arm, extra in (("short", {}), ("expanded", {"expand": list(CATALOG)})):
            batch = session(arm).propose(rows, **options, **extra)
            (root / f"{arm}.json").write_text(json.dumps(batch), encoding="utf8")

        # A separate operator can now supply the original dispatch record.
        truth = {"box-7": "south"}
        for arm in ("short", "expanded"):
            task = session(arm)
            batch = json.loads((root / f"{arm}.json").read_text(encoding="utf8"))
            score = task.grade(batch, truth, subgroups=truth)
            item = batch["items"][0]
            print(
                arm,
                item["observations"][0]["key"],
                item["answer"],
                score["results"][0]["status"],
                "missing",
                score["blind_spots"],
            )
            assert task.recall("box-7") is None
            if arm == "expanded":
                assert score["correct"] == score["recovered_candidates"] == 1
                assert score["initial_blind_spots"] == ["south"]
                assert item["expansion"]["trigger"] == "collision"
            else:
                assert score["blind_spots"] == ["south"] and score["wrong"] == 1


if __name__ == "__main__":
    main()
