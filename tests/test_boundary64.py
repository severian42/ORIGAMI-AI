"""Behavioral tests using generated cases and a local random decoder."""

import json
from itertools import product
from random import Random
import numpy as np
import pytest
from origami import BoundaryDiscovery
from origami.evolve.boundary_rules import learn, kind, neighbors
from origami.evolve.engram_memory import View, cues


def panel():
    rows = []
    for k, t in enumerate(product([0, 1], repeat=4)):
        for c, d in product([0, 1], repeat=2):
            a, b, u, v = t
            order = "cat before dog" if a else "dog before cat"
            s = f"{order} {b+10} {u+20} {v+30} {c+40} {d+50}"
            rows.append((k, s, bool(a * b), bool(u * c)))
    Random(21).shuffle(rows)
    x = np.eye(16, dtype=np.float32)[[r[0] for r in rows]]
    x = np.concatenate([x, x])
    new = [r[1] for r in rows]
    old = ["old name " + s for s in new]
    v = View(x, x, tuple(cues(s, s.split()) for s in old + new), tuple(range(128)))
    return rows, old, new, v


@pytest.mark.parametrize("mode", ("rule", "exception", "wording"))
def test_same_mass_and_unseen_permutations(mode):
    rows, old, new, v = panel()
    truth = [dict(rule=x, exception=y, wording=False)[mode] for _, _, x, y in rows]
    trial, z = learn(old, new, v, lambda j: truth[j], 24, "adaptive")
    assert z["kind"] == mode and z["versions"] == 1
    assert len(set(z["probes"])) == 24
    assert z["support"] == truth
    shifted = ["renamed " + " ".join(s.split()[3:][::-1] + s.split()[:3]) for s in new]
    assert trial.apply(shifted, v.take(range(64))).tolist() == truth
    assert z["estimated"] == (0 if mode == "wording" else 16)


def test_same_observation_different_unmeasured_outcome():
    rows, old, new, v = panel()

    def ask(mode, n):
        return learn(
            old, new, v, lambda i: bool(mode and rows[i][mode]), n, "adaptive"
        )[1]

    blank = ask(0, 1)
    i = blank["probes"][0]
    for j in (2, 3):
        if not rows[i][j]:
            assert blank == ask(j, 1)
            assert ask(j, 24)["kind"] != ask(0, 24)["kind"]
            break
    else:
        pytest.fail("Fixture needs one invisible alternative")
    assert blank["kind"] == "uncertain" and blank["versions"] > 1


def test_discord_counts_contexts():
    p = np.repeat(np.eye(4), 4, axis=0)
    links = neighbors(p @ p.T)
    assert kind(np.arange(16) < 4, links) == ("rule", 0.0)
    assert kind(np.arange(16) % 4 == 0, links) == ("exception", 1.0)
    assert kind(np.zeros(16, bool), links) == ("wording", 0.0)


def test_replay_gate_and_invalid_reviews(tmp_path):
    from test_generative import tiny

    m = tiny(tmp_path)

    def start():
        return BoundaryDiscovery(m, backend="hf", device="cpu", labels=("red", "blue"))

    source = [(f"red {i}", f"blue {i}") for i in range(4)]
    verify = lambda s, l: s.startswith(l)

    def feed(i):
        return (f"green {i}", f"more {i}")

    cases = [feed(i) for i in range(8, 24)]
    checks = [feed(i) for i in range(24, 30)]
    prompts = ["answer 36", "more 39"]
    with start() as r:
        with pytest.raises(RuntimeError):
            r.predict(prompts)
        with pytest.raises(ValueError):
            r.fit(source, verify=lambda *x: True)
        r.fit(source, verify=verify)
        initial = r.predict(prompts)
        for n in [0, 17, True]:
            with pytest.raises(ValueError):
                r.update(cases, checks=checks, review=lambda *x: None, budget=n)
        with pytest.raises(ValueError):
            r.update(cases, checks=checks, review=lambda *x: None)
        with pytest.raises(ValueError):
            r.update(cases, checks=cases[:4], review=lambda *x: None)
        assert r.version == 0
        with pytest.raises(ValueError):
            r.explain()
        guard = [p[1] for p in checks]
        base = dict(zip(guard, r.predict(guard)))
        opposite = {"red": "blue", "blue": "red"}

        def judge(a, b):
            if b in base:
                return (base[b], opposite[base[b]])
            return ("red", "blue")

        def veto(a, b):
            if b in base:
                return (base[b], base[b])
            return ("red", "blue")

        def late_change(a, b):
            return ("red", "blue" if b == guard[-1] else "red")

        miss = r.update(cases, checks=checks, review=late_change)
        assert miss["kind"] == "wording" and miss["action"] == "review"
        assert r.explain()["active"] == "preserve" and r.rollback() == 0
        blocked = r.update(cases, checks=checks, review=veto)
        assert blocked["false_changes"] == 6 and blocked["action"] == "review"
        assert r.predict(prompts) == initial and r.rollback() == 0
        accepted = r.update(cases, checks=checks, review=judge)
        assert accepted["action"] == "commit" and accepted["gain"] == 6
        assert r.predict(prompts, version=0) == initial
        assert r.predict(prompts) == [opposite[x] for x in initial]
        assert r.predict(prompts, trace=True)["applied"] == [[1], [1]]
        detail = r.explain()
        assert detail["active"] == "sparse"
        assert detail["clauses"] == [[]] and detail["required_votes"] == 1
        assert len(detail["reviewed_neighbors"]) == 48
        assert all(same and a != b for a, b, same in detail["reviewed_neighbors"])
        detail["decision"]["effects"].clear()
        assert len(r.explain(1)["decision"]["effects"]) == 16
        accepted["probes"].clear()
        with pytest.raises(ValueError):
            r.update(cases, checks=checks, review=judge)
        path = r.save(tmp_path / "history.json")
        with pytest.raises(FileExistsError):
            r.save(path)
        assert not path.stat().st_mode & 0o077
    with start() as r:
        with pytest.raises(ValueError):
            r.restore(path, verify=verify, review=veto)
        assert r.version == 0
        r.restore(path, verify=verify, review=judge)
        assert r.rollback() == 0 and r.predict(prompts) == initial
        with pytest.raises(ValueError):
            r.predict(prompts, version=1)
    blob = json.loads(path.read_text())
    blob["data"]["events"] = []
    path.write_text(json.dumps(blob))
    with start() as r:
        with pytest.raises(ValueError):
            r.restore(path, verify=verify, review=judge)


def test_rare_exception_identifiability_limit():
    # Choose a single hidden reversal outside the model's clause class.
    _, old, new, v = panel()
    no_edit = learn(old, new, v, lambda _: False, 24, "adaptive")[1]
    unseen = next(i for i in range(64) if i not in no_edit["probes"])
    rare = learn(old, new, v, lambda i: i == unseen, 24, "adaptive")[1]
    assert rare == no_edit and rare["kind"] == "wording"
    assert learn(old, new, v, lambda i: i == unseen, 64, "adaptive")[1]["changed"] == 1


def test_deterministic_ridge_fallback():
    rows, old, new, v = panel()
    # Alternating parity on three bits needs more than a single conjunction.
    truth = [r[0].bit_count() % 2 for r in rows]
    candidate, z = learn(old, new, v, lambda j: bool(truth[j]), 64, "adaptive")
    assert z["versions"] == 0 and z["unmodeled"] > 0 and z["method"] == "ridge"
    assert np.isfinite(candidate.weights).all()
    assert z["support"] == truth


def test_phrase_budget_resists_word_crowding():
    from origami.evolve.boundary_rules import vocabulary

    rows, _, new, v = panel()
    clutter = []
    for (g, *_), s in zip(rows, new):
        # Many individually common, stable words compete for the candidate cap.
        extra = " ".join(f"filler{i}" for i in range(40) if ((g + i) % 8) < 3)
        clutter.append(extra + " " + s)
    target = np.array([r[2] for r in rows])
    short = vocabulary(clutter, clutter)[1]
    assert not (short == target).all(1).any()
    names, mixed = vocabulary(clutter, clutter, "mixed")
    assert (mixed == target).all(1).any()
    assert sum(bool(k) and len(k) == 1 for k in names) <= 32
    with pytest.raises(ValueError, match="feature order"):
        BoundaryDiscovery("invalid", feature_order="guess")
