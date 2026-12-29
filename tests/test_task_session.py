"""The same Evolve contract on datasets, model adapters and repeated decisions."""

import json

import pytest

from origami import Draft, Evolve, TaskSession


def session(tmp_path):
    return Evolve.task(tmp_path / "journal.sqlite", scope="orders/model-v1/verifier-v1")


def row(key, value, label, group="a"):
    return dict(id=key, input=value, target=label, group=group)


def echo(x, choice, left):
    return Draft(x, 1, 0.5, prompt_tokens=3)


def test_public_dataset(tmp_path):
    task = session(tmp_path)
    assert isinstance(task, TaskSession)
    calls = []

    def generate(data, choice, cap):
        calls.append((data, choice, cap))
        return Draft('{"id":5,"amount":3}', 4, 0.25, prompt_tokens=10)

    r = task.run(
        [dict(ticket=1, note="Order 5", qty=3, truth=dict(amount=3, id=5))],
        key="ticket",
        request=("note", "qty"),
        target="truth",
        decode=json.loads,
        generate=generate,
    )
    assert calls == [({"note": "Order 5", "qty": 3}, "answer", 2048)]
    assert r["ok"] and r["totals"]["prompt_tokens"] == 10
    assert session(tmp_path).recall("1") == '{"id":5,"amount":3}'
    assert "Order 5" not in json.dumps(task.history())


def test_cross_format_and_failed_decisions(tmp_path):
    task = session(tmp_path)
    f = tmp_path / "input.csv"
    f.write_text("id,input,target\n1,yes,yes\n2,no,yes\n")
    r = task.run(f, generate=echo, target="target")
    assert not r["ok"] and r["verified"] == 1 and task.recall("2") is None
    f = tmp_path / "dataset.jsonl"
    f.write_text(
        "\n".join(
            json.dumps(r)
            for r in [row(3, "true", 1), row(4, "1", 1), row(5, "null", None)]
        )
    )
    r = task.run(f, generate=echo, target="target", decode=json.loads)
    assert r["verified"] == 2 and task.recall("3") is None
    assert not task.replay(lambda k, v: "pass", required=["1", "2", "4", "5"])["ok"]
    assert task.replay(lambda k, v: "pass", required=["1", "4", "5"])["ok"]
    assert task.replay(lambda k, v: "pass", required=["4", "5"])["unexpected"] == ["1"]


@pytest.mark.parametrize(
    "bad",
    [
        "id,input,input,target\na,b,c,d",
        "id,input,target\na,b,c,d",
        "id,input,target\na,b",
    ],
)
def test_csv_malformed(tmp_path, bad):
    f = tmp_path / "f.csv"
    f.write_text(bad)
    with pytest.raises(ValueError):
        session(tmp_path).run(f, generate=echo, target="target")


@pytest.mark.parametrize("label", [True, False])
def test_audit_no_retention_or_shared_group(tmp_path, label):
    b = session(tmp_path)
    r = b.run(
        [row(1, "yes", "yes" if label else "no")],
        target="target",
        generate=echo,
        group="group",
        audit=True,
    )
    assert r["ok"] is label and r["passed"] == int(label) and r["verified"] == 0
    assert "source" not in r["results"][0] and not b.replay(lambda *_: "pass")["ok"]
    with pytest.raises(KeyError):
        b.training_rows({"1": "private"})
    with pytest.raises(ValueError, match="group"):
        session(tmp_path).run(
            [row(2, "something", "something", "b"), row(3, "yes", "yes")],
            target="target",
            generate=echo,
            group="group",
        )
    assert b.progress()["attempts"] == 1
    with pytest.raises(ValueError):
        b.solve(
            "1",
            ["only"],
            evidence="second",
            draft=lambda *_: Draft("other", 1),
            verify=lambda s: "pass",
        )


def test_rejection_and_withdrawal_do_not_erase_exposure(tmp_path):
    b = session(tmp_path)
    b.run(
        [row("bad", "n", "y"), row("win", "a", "a", "b")],
        generate=echo,
        target="target",
        group="group",
    )
    b.retire("win", reason="withdrawn")
    for g in ["a", "b"]:
        with pytest.raises(ValueError, match="group"):
            b.run(
                [row("fresh", "new", "new", g)],
                generate=echo,
                target="target",
                audit=True,
                group="group",
            )


def test_bad_input_before_generation(tmp_path):
    s = session(tmp_path)
    for rows in [
        [row(1, "a", "a"), row("1", "b", "b")],
        [row(1, "a", "b"), {}],
        [],
        [row(1, "a", float("nan"))],
    ]:
        with pytest.raises(ValueError):
            s.run(rows, target="target", generate=echo)
    with pytest.raises(ValueError):
        s.run([row("a", "a", "a")], request="target", target="target", generate=echo)
    with pytest.raises(ValueError):
        s.run([row("a", "a", "a")], generate=echo)
    assert s.progress()["attempts"] == 0


def test_total_spend_and_cache(tmp_path):
    b = session(tmp_path)

    def rows():
        yield row("first", "a", "a")
        yield row("cached", "b", "b")
        yield row("stop", "c", "c")
        raise AssertionError("overread")

    def generate(x, c, n):
        return Draft(x, 1, 0.5, prompt_tokens=4, cached=x == "b")

    r = b.run(rows(), target="target", generate=generate, total_tokens=2, limit=3)
    assert r["unattempted"] == ["stop"] and not r["ok"] and r["stop"] == "total_tokens"
    t = r["totals"]
    assert (
        t["calls"] == 2
        and t["fresh_calls"]
        == t["generated_tokens"]
        == t["cache_hits"]
        == t["cached_tokens"]
        == 1
    )
    assert (
        t["model_seconds"] == 1
        and t["generated_seconds"] == 0.5
        and t["prompt_tokens"] == 4
    )

    def crash(*a):
        raise RuntimeError("generator down")

    r = b.run(
        [row(8, "a", "a"), row(9, "b", "b")],
        generate=crash,
        target="target",
        total_tokens=10,
    )
    assert (
        r["stop"] == "unreliable_usage"
        and r["totals"]["unreported_calls"] == 1
        and r["unattempted"] == ["9"]
    )


def run_case(s, key, truth, **kw):
    table = {
        "alpha": {"a": 0, "b": 0},
        "beta": {"a": 1, "b": 0},
        "gamma": {"a": 1, "b": 1},
    }
    options = dict(
        choices=list(table),
        family="policy",
        generate=lambda x, c, n: Draft(c, 1),
        predict=lambda x, c, keys: [table[c][k] for k in keys],
        observe=lambda x, k: table[truth][k],
        probes={"a": 1, "b": 1},
        target="target",
    )
    options.update(kw)
    return s.run([row(key, "new contract", truth)], **options)["results"][0]


def test_competing_observations(tmp_path):
    s = session(tmp_path)
    a = run_case(s, "one", "beta")
    assert a["diagnosis"] == "read_limit" and a["survivors"] == ["beta", "gamma"]
    assert a["next_question"] == {"key": "b", "cost": 1}
    a = run_case(s, "two", "beta", max_reads=2, budget=1)
    assert a["diagnosis"] == "budget_exhausted" and a["cost"]["reads"] == 1
    a = run_case(s, "three", "beta", max_reads=2, budget=2)
    assert (
        a["status"] == "verified"
        and a["cost"]["units"] == 2
        and len(a["observations"]) == 2
    )
    assert run_case(s, "four", "gamma", max_reads=2)["source"] == "gamma"

    def crash(x, q):
        if q == "b":
            raise ValueError
        return 1

    a = run_case(s, "five", "beta", max_reads=2, observe=crash)
    assert a["cost"]["reads"] == 2 and a["status"] == "deferred"
    page = tmp_path / "page.html"
    s.workbench(page)
    assert "next b" in page.read_text() and "new contract" not in page.read_text()


def test_prices_and_expected_set(tmp_path):
    b = Evolve.engineer(tmp_path / "code.sqlite", scope="legacy")
    for i in (0, 1):
        a = b.solve(
            "task" + str(i),
            ["a", "b"],
            family="same",
            probes={"short": 1, "deep": 12},
            predict=lambda c, qs: [c if i or q == "deep" else "same" for q in qs],
            observe=lambda q: "a",
            draft=lambda k, n: Draft(k, 1),
            verify=lambda s: "pass" if s == "a" else "wrong",
            evidence=str(i),
        )
        assert a["cost"]["units"] == (1 if i else 12)
    a = run_case(b, "expensive", "alpha", budget=0)
    assert a["cost"]["calls"] == 0 and a["cost"]["predictions"] == 0
    assert not b.replay(lambda *_: "pass", required=["task0", "task1", "expensive"])[
        "ok"
    ]


def test_do_not_admit_weak_verification(tmp_path):
    b = session(tmp_path)
    bad = b.run([row(12, "a", "a")], generate=echo, verify=lambda original, val: True)
    assert not bad["ok"] and b.recall("12") is None
    b.run(
        [row(13, "b", "b"), row(14, "a", "a")],
        generate=echo,
        verify=lambda original, val: "pass" if original["target"] == val else "wrong",
    )
    items = b.training_rows(
        {"13": "first?", "14": "second?"}, pairs={"13": "p", "14": "p"}
    )
    assert items[0] == {"prompt": "first?", "pair": "p", "answer": "b"}
    assert len(items) == 2
    with pytest.raises(ValueError):
        b.training_rows({"13": "first?"}, pairs={"13": "p"})


def test_known_metadata_does_not_require_observations(tmp_path):
    b = session(tmp_path)
    r = b.run(
        [row("same", "b", "b")],
        generate=lambda x, c, n: Draft(c, 3),
        target="target",
        known=lambda x: x,
        choices=["a", "b"],
        budget=0,
    )
    assert r["ok"] and r["totals"]["calls"] == 1 and r["totals"]["reads"] == 0


def test_audit_contamination_and_input_derived_key(tmp_path):
    t = session(tmp_path)
    original = dict(q="text", y="text")
    result = t.run(
        [original],
        key=None,
        request="q",
        generate=echo,
        verify=lambda row, x: "pass" if row["y"] == x else "wrong",
    )
    assert result["ok"] and result["results"][0]["key"].startswith("input-")
    with pytest.raises(ValueError):
        t.run([original], key=None, request="q", target="y", generate=echo, audit=True)
    assert t.progress()["attempts"] == 1


def test_canonical_json_is_verified_and_retained(tmp_path):
    t = session(tmp_path)
    fenced = '```json\n{"z": 0, "a": "fine"}\n```'
    y = dict(a="fine", z=0)
    r = t.run([row("plain", fenced, y)], target="target", generate=echo, decode="json")
    assert r["results"][0]["diagnosis"] == "invalid_json" and not r["ok"]
    r = t.run(
        [row("rich", fenced, y)], target="target", generate=echo, decode="json_fenced"
    )
    assert r["ok"] and t.recall("rich") == '{"a":"fine","z":0}'
    assert r["results"][0]["proposals"][0]["normalized"]


@pytest.mark.parametrize(
    "payload",
    [
        "Here: ```json\ntrue\n```",
        "```json\ntrue\n```\nok",
        '{"a":1,"a":2}',
        "Infinity",
        "1e999",
        "NaN",
        "[] []",
        "```python\n5\n```",
    ],
)
def test_unsafe_repairs_not_attempted(tmp_path, payload):
    t = session(tmp_path)
    r = t.run(
        [row("a", payload, True)],
        generate=echo,
        decode="json_fenced",
        verify=lambda r, x: "pass",
    )
    assert not r["ok"] and t.recall("a") is None
    assert r["results"][0]["diagnosis"] == "invalid_json"


def test_interruption_is_not_an_answer(tmp_path):
    b = session(tmp_path)
    r = b.run(
        [row(1, "x", "x")],
        target="target",
        generate=lambda *_: Draft("x", 3, truncated=True),
    )
    assert not r["ok"] and r["results"][0]["diagnosis"] == "truncated"
    assert r["totals"]["generated_tokens"] == 3 and r["totals"]["checks"] == 0


def test_training_and_audit_share_no_answers(tmp_path):
    b = session(tmp_path)
    for i in (1, 2):
        b.run([row(i, "one", "one")], generate=echo, target="target")
    with pytest.raises(ValueError, match="differ"):
        b.training_rows({"1": "before", "2": "after"}, pairs={"1": "g", "2": "g"})


def test_total_units_and_split_roles(tmp_path):
    b = session(tmp_path)
    a = b.run(
        [row(1, "x", "b"), row(2, "x", "a")],
        generate=lambda x, c, n: Draft(c, 1),
        target="target",
        choices=["a", "b"],
        probes={"q": 1},
        predict=lambda x, c, k: [c],
        observe=lambda x, q: "b",
        budget=1,
        total_units=1,
    )
    assert a["totals"]["reads"] == 1 and a["totals"]["calls"] == 2
    assert a["results"][1]["diagnosis"] == "no_affordable_evidence"
    assert a["totals"]["prediction_batches"] == 2
    assert b.recall("1") == "b" and b.recall("2") is None


def test_real_hf_dataset_if_available(tmp_path):
    datasets = pytest.importorskip("datasets")
    d = datasets.Dataset.from_dict({"q": ["red", "green"], "answer": ["red", "green"]})
    assert session(tmp_path).run(
        d, key=None, request="q", target="answer", generate=echo
    )["ok"]


def test_mixed_practice_audit_accounting(tmp_path):
    s = session(tmp_path)
    s.run([row("work", "a", "a")], generate=echo, target="target")
    report = s.run(
        [row("done", "1", 1), row("bad", "oops", 2), row("wrong", "2", 3)],
        generate=echo,
        target="target",
        decode="json",
        audit=True,
    )
    assert report["diagnoses"] == {
        "audit_only": 1,
        "invalid_json": 1,
        "verification/target_mismatch": 1,
    }
    p = s.progress()
    assert p["tokens_per_success"] == 1 and p["totals"]["tokens"] == 4
    assert p["audit_passed"] == 1 and p["audits"] == 3 and p["verified"] == 1
    view = tmp_path / "summary.html"
    s.workbench(view)
    assert "1 passed / 3 audit cases" in view.read_text()


def test_job_bridge_compiles_adjacent_teaching_pairs(tmp_path):
    from pathlib import Path
    from runpy import run_path
    from origami import EvolveJob

    demo = run_path(
        str(Path(__file__).resolve().parents[1] / "examples/verified_tasks.py")
    )
    job = demo["teaching_job"](tmp_path)
    assert isinstance(job, EvolveJob)
    skill = job.spec["skills"][0]
    assert [r["group"] for r in skill["teach"]] == ["coat", "coat", "boot", "boot"]
    assert skill["practice"] == []
    assert len(skill["test"]) == len(skill["dev"]) == len(job.spec["protected"]) == 2
    assert job.inspect()


def test_training_rows_cannot_relabel_audit_group(tmp_path):
    s = session(tmp_path)
    s.run(
        [row("a", "left", "left"), row("b", "right", "right")],
        target="target",
        generate=echo,
    )
    s.run(
        [row("x", "one", "one", "exam")],
        group="group",
        target="target",
        generate=echo,
        audit=True,
    )
    prompts = {"a": "first?", "b": "second?"}
    with pytest.raises(ValueError, match="paired"):
        s.training_rows(prompts, skill="orders")
    with pytest.raises(ValueError, match="audit"):
        s.training_rows(prompts, skill="orders", pairs={"a": "exam", "b": "exam"})
    with pytest.raises(ValueError, match="audit"):
        s.training_rows(prompts, pairs={"a": "exam", "b": "exam"})


@pytest.mark.parametrize("audit", [False, True])
def test_in_place_loss_cannot_rewrite_verifier_or_admit_bad_lesson(tmp_path, audit):
    task = session(tmp_path)
    rows = [{"id": "box", "items": ["red", "blue", "red"]}]

    def drop_duplicate(items, choice, left):
        items[:] = sorted(set(items))
        return Draft(json.dumps(items), 3)

    def check(original, answer):
        return "pass" if sorted(original["items"]) == answer else "missing_item"

    result = task.run(
        rows,
        request="items",
        generate=drop_duplicate,
        decode="json",
        verify=check,
        audit=audit,
    )
    assert result["diagnoses"] == {"verification/missing_item": 1}
    assert result["passed"] == result["verified"] == 0
    assert rows[0]["items"] == ["red", "blue", "red"]
    reopened = session(tmp_path)
    assert reopened.recall("box") is None
    with pytest.raises(KeyError):
        reopened.training_rows({"box": "Pack the order"})


def test_in_place_flip_is_checked_against_original_grid(tmp_path):
    task = session(tmp_path)
    grid = [[1, 2], [3, 4]]

    def flip(data, choice, left):
        for line in data["grid"]:
            line.reverse()
        return Draft(json.dumps(data["grid"]), 4)

    def check(row, answer):
        expected = [line[::-1] for line in row["grid"]]
        row["private"]["notes"].append("checked")
        return "pass" if expected == answer else "wrong_flip"

    record = {"id": "flip", "grid": grid, "private": {"notes": []}}
    report = task.run(
        [record],
        request=["grid"],
        generate=flip,
        verify=check,
        decode="json",
    )
    assert report["verified"] == 1
    assert session(tmp_path).recall("flip") == "[[2,1],[4,3]]"
    assert grid == [[1, 2], [3, 4]] and record["private"]["notes"] == []


def test_each_interpretation_and_probe_gets_clean_input(tmp_path):
    task = session(tmp_path)
    seen = []
    table = {"a": (0, 0), "b": (1, 0), "c": (1, 1)}

    def touch(data, stage):
        seen.append((stage, list(data["nested"])))
        data["nested"].append(stage)

    def choices(x):
        touch(x, "choices")
        return list(table)

    def generate(x, choice, left):
        touch(x, "generate")
        return Draft(choice, 1)

    def predict(x, choice, keys):
        touch(x, "predict")
        return [table[choice][int(q)] for q in keys]

    def observe(x, q):
        touch(x, "observe")
        return table["b"][int(q)]

    value = {"nested": []}
    report = task.run(
        [row(1, value, "b")],
        target="target",
        choices=choices,
        known=lambda x: touch(x, "known"),
        generate=generate,
        predict=predict,
        observe=observe,
        probes={"0": 1, "1": 1},
        max_reads=2,
    )
    assert report["ok"] and report["totals"]["reads"] == 2
    assert [stage for stage, _ in seen] == (
        ["choices", "known"] + ["generate"] * 3 + ["predict"] * 3 + ["observe"] * 2
    )
    assert all(not previous for _, previous in seen)
    assert value == {"nested": []}


@pytest.mark.parametrize("by_label", [False, True])
def test_iterators_reusing_nested_storage_are_snapshotted_at_yield(tmp_path, by_label):
    task = session(tmp_path)
    shared = {"input": [[]], "expected": []}

    def records():
        for n in (1, 2):
            shared["id"] = n
            shared["input"][0][:] = [n]
            shared["expected"][:] = [n]
            yield shared

    def verify(original, answer):
        return "pass" if original["expected"].pop() == answer[0] else "wrong"

    mode = {"target": "expected"} if by_label else {"verify": verify}
    report = task.run(
        records(),
        generate=lambda x, c, n: Draft(json.dumps(x[0]), 1),
        decode="json",
        **mode,
    )
    assert report["verified"] == 2
    assert [task.recall(k) for k in ("1", "2")] == ["[1]", "[2]"]
    assert shared["expected"] == [2]


def test_uncopyable_verifier_data_fails_before_any_attempt(tmp_path):
    task = session(tmp_path)

    class LiveResource:
        def __deepcopy__(self, memo):
            raise TypeError("resource cannot be copied")

    records = [row(1, "one", "one"), dict(row(2, "two", "two"), unused=LiveResource())]
    with pytest.raises(ValueError, match="row 2"):
        task.run(records, generate=echo, verify=lambda r, y: "pass")
    assert task.progress()["attempts"] == 0
    # A target check only needs the selected inputs and the target fingerprint.
    assert task.run(records, generate=echo, target="target")["verified"] == 2
