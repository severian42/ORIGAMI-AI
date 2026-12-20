import json, hashlib
import numpy as np
import pytest
from origami import run, Config, forecast, batches, schedule, Classifier, predict
from origami.data import prepare, load, validate


class Toy:
    sources = ["First", "Second"]
    skills = ["read", "write"]
    sizes = [200, 100]

    def __init__(self, out, bad=False):
        self.out = out
        self.bad = bad

    def train(self, a, n, seed):
        self.x = a[0] / sum(a)
        self.n = n

    def evaluate(self, split):
        if split == "test":
            assert (self.out / "recipe.json").exists()
        gain = 0 if not self.n else (-1 if self.bad else 1 - (self.x - 0.25) ** 2)
        return {"read": 2 - gain, "write": 3 - gain}

    def save(self, out):
        out.mkdir()


def test_matrix():
    s = np.array([[2.0, 1], [1, 1], [0.3, 0.4]])
    p = {(0, 1): np.array([4.0, 1])}
    np.testing.assert_allclose(forecast(np.eye(3), s, p), s)
    np.testing.assert_allclose(forecast([0.5, 0.5, 0], s, p), [4, 1])


def test_plan_and_seal(tmp_path):
    r = run(Toy(tmp_path), tmp_path)
    assert r["recipe"]["policy"] == "pairwise"
    assert r["recipe"]["counts"] == [2, 6]
    assert r["tests"]["selected"]["utility"] == 1
    assert (
        hashlib.sha256((tmp_path / "recipe.json").read_bytes()).hexdigest()
        == r["recipe_sha256"]
    )
    with pytest.raises(ValueError):
        run(Toy(tmp_path), tmp_path)


def test_guard(tmp_path):
    r = run(Toy(tmp_path, True), tmp_path, Config(max_harm=0.01))
    assert r["recipe"]["policy"] == "unchanged"
    assert r["tests"]["selected"]["gain"] == [0, 0]
    assert not (tmp_path / "model").exists()


def test_measured_splits_only(tmp_path):
    task = Toy(tmp_path)
    old = task.evaluate

    def limited(split):
        assert split != "test"
        return old(split)

    task.evaluate = limited
    r = run(task, tmp_path, Config(margin=1.0, pairs=False), plan_only=True)
    assert not r["tests"] and not r["pairs"] and r["recipe"]["policy"] == "balanced"


def test_batch():
    a = list(batches([0, 2, 2], [3, 2, 5], 5, 17))
    assert a == list(batches([0, 2, 2], [3, 2, 5], 5, 17))
    for b in a:
        assert sorted(i for i, j in b) == [1, 1, 2, 2]
    rows = [{"source": s} for s in "aabbb"]
    x = schedule(dict(sources=["a", "b"], counts=[1, 2], steps=5, seed=42), rows)
    assert len(x) == 15 and sum(i < 2 for i in x) == 5


@pytest.mark.parametrize(
    "kw",
    [
        {"batch": 3},
        {"steps": 1},
        {"max_harm": -1},
        {"risk": 1.2},
        {"margin": float("nan")},
    ],
)
def test_bad_config(kw):
    with pytest.raises(ValueError):
        Config(**kw)


def test_split(tmp_path):
    rows = [
        dict(prompt=f"sample {i}", completion=" yes", source=str(i % 2), skill="qa")
        for i in range(32)
    ]
    p = tmp_path / "rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    prepare(p, tmp_path / "data")
    parts, meta = load(tmp_path / "data")
    assert meta["counts"]["train"] == {"0": 10, "1": 10}
    parts["gate"][0]["group"] = "abc"
    parts["test"][0]["group"] = "ABC"
    with pytest.raises(ValueError, match="Group"):
        validate(parts)
    parts["test"][0].pop("group")
    parts["test"][0]["prompt"] = " " + parts["probe"][0]["prompt"].upper()
    with pytest.raises(ValueError, match="Repeated"):
        validate(parts)


def test_report_safety(tmp_path):
    t = Toy(tmp_path)
    t.sources = ["</script><script>alert(1)</script>", "OK"]
    run(t, tmp_path)
    h = (tmp_path / "report.html").read_text()
    assert "alert(1)</script>" not in h and h.count("<script>") == 1


def test_classifier(tmp_path):
    x = np.array([[1, 0], [0, 1]] * 5)
    split = (x, np.array([0, 1] * 5), ["a", "b"] * 5)
    t = Classifier(*([split] * 4))
    r = run(t, tmp_path)
    assert r["tests"]["selected"]["mean"] < 0.5
    np.testing.assert_equal(predict(tmp_path / "model/classifier.npz", x), split[1])


def test_geometry(tmp_path):
    from origami import geometry

    r = run(Toy(tmp_path), tmp_path)
    g = geometry(r)
    assert g["effective_rank"] == pytest.approx(1.0)
    assert g["distance"][0][1] == pytest.approx(0.5)
    assert g["pairs"][0]["mean_residual"] == pytest.approx(0.25)
