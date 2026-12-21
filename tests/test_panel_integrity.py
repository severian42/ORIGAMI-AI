"""Release regressions using public aggregates and artificial run fragments only."""

import json
from pathlib import Path
import numpy as np
import pytest
from origami import benchmark as lab
from origami.benchmark.train import write, publish_or_compare
from origami.benchmark.validation import transfer_diagnostic, same
from origami.benchmark.trial import digest, passes
from origami.benchmark.report import fingerprint


def aggregate():
    return json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks/panel-40.json").read_text()
    )


@pytest.mark.parametrize(
    "keys,bad",
    [
        ("benchmark passed", True),
        ("benchmark primary conventional interval", [0.1, 0.12]),
        ("benchmark paired mrpc conventional clusters", 408),
        ("benchmark scores sst2 joint selected correct", 730),
        ("science scores ARC-Easy joint native_A", 555),
        ("steering tasks sst2 correct first_read", 0),
        ("transfer methods small sst2 scores bridge correct", 111),
        ("development joint sst2 policy", "mean"),
    ],
)
def test_archive_and_renderer_reject_changed_values(tmp_path, keys, bad):
    data = aggregate()
    assert lab.verify_archive(data)
    live = dict(data, replay_digest=fingerprint(data))
    parent = data
    *route, field = keys.split()
    for key in route:
        parent = parent[key]
    assert parent[field] != bad
    parent[field] = bad
    with pytest.raises(ValueError):
        lab.verify_archive(data)
    for result in (data, live):
        with pytest.raises(ValueError):
            lab.dashboard(result, tmp_path / "bad.html")
    assert not (tmp_path / "bad.html").exists()


def test_pass_needs_all_criteria():
    rows = aggregate()["benchmark"]["paired"]
    test = dict(delta=0.03, interval=[0.001, 0.04])
    assert not passes(test, rows)
    rows["cb"]["conventional"]["delta"] = -0.03
    assert passes(test, rows)
    assert not passes(dict(test, interval=[0, 0.04]), rows)
    assert not passes(dict(test, delta=0.029), rows)


def test_exact_replay_and_no_overwrite(tmp_path):
    p = tmp_path / "predictions.json"
    original = {"lock": "abc", "predictions": [0, 1]}
    publish_or_compare(p, original)
    sha = digest(p)
    publish_or_compare(p, original)
    with pytest.raises(FileExistsError):
        write(p, original)
    with pytest.raises(ValueError):
        publish_or_compare(p, dict(original, lock="def"))
    with pytest.raises(ValueError):
        publish_or_compare(p, dict(original, predictions=[1, 0]))
    assert digest(p) == sha
    report = tmp_path / "dashboard.html"
    lab.dashboard(aggregate(), report)
    lab.dashboard(aggregate(), report, resume=True)
    assert "Aggregate replay" in report.read_text(encoding="utf8")
    report.write_text("stale")
    with pytest.raises(ValueError, match="Stale dashboard"):
        lab.dashboard(aggregate(), report, resume=True)
    assert report.read_text() == "stale"


def test_export_requires_unchanged_training_history(tmp_path):
    from origami.benchmark.panel import ARMS

    write(tmp_path / "panel.json", {})
    logs = {}
    for arm in ARMS:
        p = tmp_path / arm
        p.mkdir()
        write(p / "work.json", {"weights": arm})
        logs[arm] = digest(p / "work.json")
    write(
        tmp_path / "trained.json",
        dict(config=digest(tmp_path / "panel.json"), logs=logs),
    )
    (tmp_path / "joint/work.json").write_text('{"weights":"ce"}')
    with pytest.raises(ValueError, match="Training log"):
        lab.export_receiver(tmp_path, "sst2", tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="experimental"):
        lab.export_receiver(
            tmp_path, "sst2", tmp_path / "bad.npz", arm="small", transfer=True
        )
    assert not (tmp_path / "bad.npz").exists()


def test_transfer_collapse_and_controls():
    y = np.array([1, 0, 1, 1])
    pred = dict(native=[1, 1, 0, 0], direct=y, bridge=[1] * 4, mispaired=[1] * 4)
    d = transfer_diagnostic(y, pred, dict(mispaired_accepted=True))
    assert d["collapse"] and d["best_fixed_slot"] == 3 and d["gain"] == -1
    assert d["mispaired_pass"]


@pytest.mark.parametrize(
    "damaged", [{"a": [True]}, {"a": [1, 1]}, {"a": [1], "b": []}, {}]
)
def test_replay_enforces_identity_and_type(damaged):
    with pytest.raises(ValueError):
        same(damaged, {"a": [1]}, "predictions")


def test_export_declines_consistent_plan_with_conflicting_receiver(tmp_path):
    from origami.benchmark.trial import check_receiver
    from origami.benchmark.validation import check_selection

    d = aggregate()
    selection = d["development"]["joint"]["sst2"]
    file = tmp_path / "sst2.npz"
    np.savez(
        file,
        policy=selection["policy"],
        head=np.zeros((2, 5)),
        plain=np.zeros((5, 2)),
        contrast=np.zeros((5, 2)),
        bias=np.zeros(2),
        mix=selection["weights"],
        simple_mix=selection["simple_weights"],
    )
    check_receiver(file, selection)
    selection["dev"]["contrast"] = 74
    selection["policy"] = "mix"
    check_selection(d["development"], d["conventional"], d["simple"])
    with pytest.raises(ValueError, match="Policy mismatch"):
        check_receiver(file, selection)
    selection["policy"] = "contrast"
    selection["weights"][0] += 0.1
    with pytest.raises(ValueError, match="Blend mismatch"):
        check_receiver(file, selection)
