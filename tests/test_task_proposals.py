"""Exercise installed public APIs, including multi-step evidence and delayed grading."""

from copy import deepcopy
import json

import pytest

from origami import Draft, Evolve


def open_task(tmp_path, filename="review.sqlite"):
    return Evolve.task(tmp_path / filename, scope="dispatch/rev-1")


def draft(value, choice, remaining):
    return Draft(choice, 1)


# An omitted class predicts the same cheap reading as the first option.
VALUES = {
    "dock": {"stripe": 0, "stamp": 1},
    "hub": {"stripe": 1, "stamp": 2},
    "depot": {"stripe": 0, "stamp": 3},
}


def dispatch(queries):
    def observe(x, key):
        queries.append(key)
        return x[key]

    return dict(
        generate=draft,
        choices=["dock", "hub"],
        probes={"stripe": 1, "stamp": 2},
        predict=lambda x, c, qs: [VALUES[c][q] for q in qs],
        observe=observe,
        family="dispatch",
        budget=2,
        max_reads=1,
    )


@pytest.mark.parametrize("audit", [False, True])
@pytest.mark.parametrize("reuse", ["observation", "prediction", "both"])
def test_shared_nested_returns_preserve_trace_after_reopening(tmp_path, audit, reuse):
    buf = [[]]
    table = [[[]], [[]]]
    truth = {"x": 1, "y": 0}
    options = {"A": {"x": 0, "y": 0}, "B": truth, "C": {"x": 1, "y": 1}}

    def predict(x, c, keys):
        for i, k in enumerate(keys):
            table[i][0][:] = [options[c][k]]
        return deepcopy(table) if reuse == "observation" else table

    def observe(x, k):
        buf[0][:] = [truth[k]]
        return deepcopy(buf) if reuse == "prediction" else buf

    def check(row, value):
        buf[0][:] = [42]
        return "pass" if value == "B" else "bad"

    call = open_task(tmp_path).run(
        [dict(id="case", input="raw")],
        generate=draft,
        verify=check,
        choices=list(options),
        probes={"x": 1, "y": 1},
        max_reads=2,
        budget=2,
        audit=audit,
        predict=predict,
        observe=observe,
    )
    book = open_task(tmp_path)
    assert call["passed"] == 1 and call["verified"] == int(not audit)
    assert book.recall("case") == (None if audit else "B")
    entry = book.history()[0]
    assert entry == call["results"][0] and entry["cost"]["reads"] == 2
    assert [t["value"] for t in entry["observations"]] == [[[1]], [[0]]]
    assert all(t["predictions"]["B"] == t["value"] for t in entry["observations"])


def test_reused_choice_buffer_cannot_change_plan(tmp_path):
    choices = ["dock", "hub"]

    def known(x):
        choices.clear()
        return "dock"

    result = open_task(tmp_path).run(
        [dict(id="one", input={}, target="dock")],
        target="target",
        generate=draft,
        choices=lambda x: choices,
        known=known,
    )
    assert result["ok"]


def test_grade_typed_json_after_reopen_has_no_learning_or_new_calls(tmp_path):
    task = open_task(tmp_path)
    calls = []

    def generate(x, c, n):
        calls.append(x)
        return Draft(x, 2)

    batch = task.propose(
        [
            dict(id=1, input='{"private":"rare output"}', topic="test"),
            dict(id=2, input="true", topic="test"),
            dict(id=3, input="{}", topic="test"),
        ],
        generate=generate,
        group="topic",
        decode="json",
        total_tokens=4,
    )
    truth = {"1": {"private": "rare output"}, "2": 1, "3": {}}
    book = open_task(tmp_path)
    before = book.progress()
    assert calls == ['{"private":"rare output"}', "true"]
    assert book.recall("1") is None and before["active"] == 0
    assert "rare output" not in json.dumps(book.history())
    assert batch["totals"]["checks"] == 0
    score = book.grade(json.loads(json.dumps(batch)), truth)
    assert (
        score["correct"],
        score["wrong"],
        score["deferred"],
        score["unattempted"],
    ) == (1, 1, 0, 1)
    assert score["total"] == 3 and score["candidate_coverage"] == 0.5
    assert score["accuracy"] == 1 / 3 and score["accuracy_when_answered"] == 0.5
    assert (
        score == book.grade(batch, truth)
        and before == book.progress()
        and len(calls) == 2
    )
    with pytest.raises(KeyError):
        book.training_rows({"1": "cannot teach"})
    with pytest.raises(ValueError, match="group"):
        book.run(
            [dict(id=4, input=1, target="x", topic="test")],
            group="topic",
            target="target",
            generate=draft,
        )
    page = tmp_path / "workbench.html"
    book.workbench(page)
    assert (
        "Sealed predictions" in page.read_text()
        and "rare output" not in page.read_text()
    )


def test_seal_rejects_tampering_wrong_book_and_reference_mismatch(tmp_path):
    t = open_task(tmp_path)
    batch = t.propose([dict(id=i, input={}) for i in (1, 2)], generate=draft)
    truth = {"1": "answer", "2": "answer"}
    for mutate in (
        lambda x: x["items"].pop(),
        lambda x: x["items"].reverse(),
        lambda x: x["items"][0].update(answer="edited"),
        lambda x: x["items"][1]["candidates"].update(answer="edited"),
        lambda x: x["totals"].update(tokens=0),
        lambda x: x.update(unattempted=["extra"]),
        lambda x: x.update(scope="changed"),
        lambda x: x.pop("seal"),
    ):
        fake = deepcopy(batch)
        mutate(fake)
        with pytest.raises(ValueError):
            t.grade(fake, truth)
    for bad in (
        {"1": "answer"},
        dict(truth, extra="answer"),
        {1: "answer", 2: "answer"},
    ):
        with pytest.raises(ValueError):
            t.grade(batch, bad)
        with pytest.raises(ValueError):
            t.grade(batch, truth, subgroups=bad)
    with pytest.raises(ValueError):
        open_task(tmp_path, "other.sqlite").grade(batch, truth)
    for arg in (
        dict(audit=False),
        dict(verify=lambda *_: "pass"),
        dict(target="hidden"),
    ):
        with pytest.raises(ValueError):
            t.propose([dict(id="other", input={})], generate=draft, **arg)


def test_custom_grading_is_type_checked_and_independent(tmp_path):
    t = open_task(tmp_path)
    b = t.propose(
        [dict(id="one", input=VALUES["hub"])], decode=str.lower, **dispatch([])
    )
    truth = {"one": {"options": ["dock"]}}

    def verify(ref, answer):
        return "pass" if answer == ref["options"].pop() else "bad"

    with pytest.raises(ValueError, match="decoder"):
        t.grade(b, truth, verify=verify)
    with pytest.raises(ValueError):
        t.grade(b, truth, verify=lambda *_: True, decode=str.lower)
    r = t.grade(b, truth, verify=verify, decode=str.lower)
    assert r["wrong"] == 1 and r["candidate_hits"] == 1 and r["selection_misses"] == 1
    assert truth == {"one": {"options": ["dock"]}}


def test_collision_replans_before_read_and_reports_absent_class(tmp_path):
    t = open_task(tmp_path)
    queries = []
    r = t.propose([dict(id="a", input=VALUES["depot"])], **dispatch(queries))
    score = t.grade(r, {"a": "depot"}, subgroups={"a": "depot"})
    assert score["blind_spots"] == ["depot"] and score["wrong"] == 1
    assert queries == ["stripe"]

    def rivals(x, initial):
        assert initial == ("dock", "hub")
        x.clear()
        return list(VALUES)

    prompts = [dict(id="b", input=VALUES["depot"]), dict(id="c", input=VALUES["hub"])]
    fixed = t.propose(prompts, expand=rivals, **dispatch(queries))
    assert queries == ["stripe", "stamp", "stamp"]
    assert fixed["totals"]["units"] == 4 and fixed["totals"]["calls"] == 6
    assert fixed["totals"]["predictions"] == 12
    truth = {"b": "depot", "c": "hub"}
    score = t.grade(fixed, truth, subgroups=truth)
    assert score["correct"] == 2 and score["recovered_candidates"] == 1
    assert score["initial_hits"] == 1 and score["candidate_hits"] == 2
    assert not score["blind_spots"] and not score["zero_correct"]
    assert score["by_group"]["depot"]["initial_hits"] == 0
    assert score["results"][0]["expansion"] == "collision"
    rec = next(x for x in t.history() if x.get("key") == "b")
    assert rec["expansion"]["collisions"] == [["dock", "depot"]]
    assert rec["expansion"]["provisional_question"] == "stripe"
    assert rec["observation"]["key"] == "stamp"


def test_expansion_respects_read_and_generation_limits(tmp_path):
    t = open_task(tmp_path)
    for k, kw, status in [
        ("cheap", dict(budget=1), "indistinguishable"),
        ("empty", dict(budget=0), "no_affordable_evidence"),
        ("stop", dict(max_reads=0), "read_limit"),
        ("tokens", dict(total_tokens=2), "tokens_exhausted"),
    ]:
        queries = []
        args = dispatch(queries)
        args.update(kw)
        b = t.propose([dict(id=k, input=VALUES["depot"])], expand=["depot"], **args)
        assert b["items"][0]["answer"] is None and b["items"][0]["diagnosis"] == status
        assert queries == (["stripe"] if k == "cheap" else [])
        assert t.grade(b, {k: "depot"})["deferred"] == 1
        assert b["totals"]["tokens"] <= kw.get("total_tokens", 3)
    assert t.progress()["active"] == 0


def test_valid_alternative_and_empty_shortlist_fallback(tmp_path):
    task = open_task(tmp_path)
    for i, initial in enumerate(([], ["dock"], ["dock", "hub"])):
        args = dispatch([])
        args.update(choices=initial, probes={"stamp": 2})
        r = task.run(
            [dict(id=i, input=VALUES["depot"], target="depot")],
            target="target",
            expand=list(VALUES),
            **args,
        )
        assert r["verified"] == 1 and task.recall(str(i)) == "depot"
        assert r["totals"]["predictions"] == 3
        assert (
            r["results"][0]["expansion"]["trigger"]
            == ["empty_shortlist", "single_candidate", "covered"][i]
        )


def test_no_fallback_to_unchecked_or_missing_alternative(tmp_path):
    t = open_task(tmp_path)
    for k, kw in enumerate(
        (
            dict(policy="first"),
            dict(known=lambda x: "dock"),
            dict(expand=["q"] * 2),
            dict(expand=list("abcdefg")),
        )
    ):
        args = dict(dispatch([]), expand=["depot"])
        args.update(kw)
        with pytest.raises(ValueError):
            t.propose([dict(id=k, input=VALUES["dock"])], **args)
    assert not t.history()
    args = dispatch([])
    args["generate"] = lambda x, c, n: Draft(c if c != "depot" else "", 1)
    b = t.propose([dict(id="q", input=VALUES["dock"])], expand=["depot"], **args)
    assert (
        b["items"][0]["diagnosis"] == "incomplete_candidates"
        and not b["totals"]["reads"]
    )
    assert t.grade(b, {"q": "dock"})["deferred"] == 1


def test_zero_budget_keeps_full_denominator(tmp_path):
    t = open_task(tmp_path)
    b = t.propose([dict(id="item", input={})], total_tokens=0, generate=draft)
    report = t.grade(b, {"item": "ok"})
    assert report["total"] == report["unattempted"] == 1
    assert (
        report["candidate_coverage"] is None
        and report["accuracy_when_answered"] is None
    )
    assert report["blind_spots"] == []


def test_unattempted_blind_rows_cannot_be_reassigned_to_practice(tmp_path):
    t = open_task(tmp_path)
    b = t.propose(
        [dict(id="one", input="x", route="group")],
        group="route",
        generate=draft,
        total_tokens=0,
    )
    assert t.grade(b, {"one": "yes"})["unattempted"] == 1
    for key, group in [("one", "changed"), ("other", "group")]:
        with pytest.raises(ValueError, match="reserved"):
            t.run(
                [dict(id=key, input="x", route=group, answer="yes")],
                group="route",
                target="answer",
                generate=draft,
            )
    # A new audit attempt is permitted.
    assert (
        t.propose(
            [dict(id="one", input="x", route="group")], group="route", generate=draft
        )["items"][0]["answer"]
        == "answer"
    )
    assert t.progress()["proposed"] == t.progress()["blind_attempts"] == 1


def test_invalid_returned_values_still_defer_and_bill_failed_reads(tmp_path):
    t = open_task(tmp_path)
    args = dispatch([])
    args["observe"] = lambda *_: [float("nan")]
    b = t.propose([dict(id="a", input={})], **args)
    assert b["totals"]["reads"] == 1 and b["totals"]["units"] == 1
    assert b["items"][0]["diagnosis"] == "investigation_error"
    assert t.grade(b, {"a": "dock"})["selection_misses"] == 1
    args["predict"] = lambda x, c, qs: [{"not": "supported"} for _ in qs]
    b = t.propose([dict(id="b", input={})], **args)
    assert b["totals"]["reads"] == 0
    assert b["items"][0]["diagnosis"] == "investigation_error"


def test_indistinguishable_shortlist_can_recover_unexpected_rival(tmp_path):
    t = open_task(tmp_path)
    args = dispatch([])
    args.update(choices=["dock", "depot"], expand=["hub"], probes={"stripe": 1})
    b = t.propose([dict(id="new", input=VALUES["hub"])], **args)
    assert b["items"][0]["expansion"]["trigger"] == "insufficient_split"
    assert b["items"][0]["answer"] == "hub"
    score = t.grade(b, {"new": "hub"}, subgroups={"new": "late"})
    assert score["initial_blind_spots"] == ["late"] and score["blind_spots"] == []
    assert score["initial_coverage"] == 0 and score["candidate_coverage"] == 1


def test_offline_proposal_walkthrough():
    from pathlib import Path
    from runpy import run_path

    run_path(
        str(Path(__file__).resolve().parents[1] / "examples/blind_tasks.py"),
        run_name="__main__",
    )


def test_practice_pair_cannot_reuse_stopped_blind_group(tmp_path):
    t = open_task(tmp_path)
    t.propose(
        [dict(id="one", input="x", route="group")],
        group="route",
        generate=draft,
        total_tokens=0,
    )
    t.run(
        [dict(id=x, input=x, result=x) for x in ("a", "b")],
        generate=lambda x, c, n: Draft(x, 1),
        target="result",
    )
    with pytest.raises(ValueError, match="audit"):
        t.training_rows(
            {"a": "first", "b": "second"}, pairs={"a": "group", "b": "group"}
        )


def test_ranked_adapter_charges_one_response_per_row_at_exact_limit(tmp_path):
    t = open_task(tmp_path)
    calls = []
    options = dispatch([])

    def rank(x, remaining):
        calls.append(remaining)
        x.clear()
        return Draft("dock hub depot", 3, 0.5, prompt_tokens=4, model_calls=1)

    def unpack(text):
        return {key: key for key in text.split()}

    options.update(generate=t.ranked(rank, split=unpack), expand=["depot"])
    b = t.propose(
        [dict(id=k, input=VALUES["depot"]) for k in ("x", "y", "z")],
        total_tokens=6,
        token_limit=3,
        **options,
    )
    assert calls == [3, 3] and b["unattempted"] == ["z"]
    assert all(i["answer"] == "depot" for i in b["items"])
    s = t.grade(b, dict.fromkeys("xyz", "depot"))
    assert s["correct"] == 2 and calls == [3, 3]
    c = s["totals"]
    assert c["candidates"] == 6 and c["calls"] == c["model_calls"] == 2
    assert c["generated_tokens"] == 6 and c["prompt_tokens"] == 8
    assert c["generated_seconds"] == 1.0 and c["reads"] == c["units"] / 2 == 2
    assert t.progress()["totals"] == c
    assert "dock hub depot" not in json.dumps(t.history())


def test_malformed_rank_keeps_usage_and_defers_before_observation(tmp_path):
    task = open_task(tmp_path)
    for i, split in enumerate(
        (lambda _: [], lambda _: {"dock": "d"}, lambda _: {"dock": "d", "hub": ""})
    ):
        kw = dispatch([])
        kw.update(
            generate=task.ranked(
                lambda x, n: Draft("one", 2, model_calls=2), split=split
            )
        )
        b = task.propose([dict(input={}, id=i)], **kw)
        assert b["items"][0]["diagnosis"] == "ranking_error"
        assert b["totals"]["model_calls"] == b["totals"]["tokens"] == 2
        assert b["totals"]["reads"] == b["totals"]["candidates"] == 0
        assert b["totals"]["calls"] == 1 and not b["stop"]
    with pytest.raises(TypeError):
        task.ranked(lambda *_: None, split=None)


def test_cached_rank_is_replay_without_second_generation(tmp_path):
    t = open_task(tmp_path)
    args = dispatch([])
    args["generate"] = t.ranked(
        lambda x, n: Draft("cached", 8, prompt_tokens=42, cached=True),
        split=lambda _: {"dock": "dock", "hub": "hub"},
    )
    b = t.propose([dict(input=VALUES["hub"], id=1)], **args)
    assert b["items"][0]["answer"] == "hub"
    c = b["totals"]
    assert c["calls"] == c["cache_hits"] == 1 and c["candidates"] == 2
    assert c["cached_tokens"] == 8 and c["tokens"] == 8
    assert c["model_calls"] == c["prompt_tokens"] == c["generated_tokens"] == 0
    x = t.propose([dict(input={}, id=2)], generate=draft)["totals"]
    assert x["model_calls"] is None and x["unmetered_calls"] == 1
    y = t.propose(
        [dict(input={}, id=3)], generate=lambda *_: Draft("x", 1, model_calls=3)
    )["totals"]
    assert y["model_calls"] == 3
    z = t.progress()["totals"]
    assert z["model_calls"] is None and z["reported_model_calls"] == 3


def test_host_observations_consume_the_same_read_and_unit_caps(tmp_path):
    t = open_task(tmp_path)
    questions = []
    args = dispatch(questions)
    args.update(
        generate=t.ranked(
            lambda *_: Draft("both", 1, model_calls=1, host_reads=1, host_units=2),
            split=lambda _: {"dock": "dock", "hub": "hub"},
        ),
        budget=4,
        max_reads=2,
    )
    b = t.propose(
        [dict(input=VALUES["hub"], id=i) for i in (1, 2)], total_units=5, **args
    )
    assert [r["answer"] for r in b["items"]] == ["hub", None]
    assert questions == ["stripe"]
    c = b["totals"]
    assert c["reads"] == 3 and c["host_reads"] == 2
    assert c["units"] == 5 and c["host_units"] == 4
    args["max_reads"] = 1
    b = t.propose([dict(input=VALUES["hub"], id=3)], **args)
    assert b["items"][0]["diagnosis"] == "read_limit" and questions == ["stripe"]
    assert b["totals"]["reads"] == b["totals"]["host_reads"] == 1


def test_host_overrun_stops_before_admission_and_bills_actual_usage(tmp_path):
    t = open_task(tmp_path)
    b = t.run(
        [dict(input="x", id=i, target="ok") for i in (1, 2)],
        generate=lambda *_: Draft("ok", 0, host_reads=1, host_units=3, model_calls=0),
        target="target",
        total_units=2,
    )
    assert b["stop"] == "unreliable_usage" and b["unattempted"] == ["2"]
    assert b["totals"]["units"] == 3 and b["totals"]["checks"] == 0
    assert b["results"][0]["diagnosis"] == "host_overrun"
    assert not t.recall("1")


@pytest.mark.parametrize(
    "kw",
    [
        dict(model_calls=True),
        dict(model_calls=-1),
        dict(model_calls=1, cached=True),
        dict(host_reads=1),
        dict(host_units=1),
        dict(host_reads=-1, host_units=-1),
    ],
)
def test_reject_untrustworthy_physical_receipts(tmp_path, kw):
    t = open_task(tmp_path)
    b = t.propose(
        [dict(id=1, input={}), dict(id=2, input={})],
        generate=lambda *_: Draft("x", 1, **kw),
        total_units=4,
    )
    assert b["stop"] == "unreliable_usage" and b["unattempted"] == ["2"]
    assert b["totals"]["model_calls"] is None and b["totals"]["unreported_calls"] == 1
    assert b["items"][0]["answer"] is None


@pytest.mark.parametrize("bad", ["dock", "hub", "depot"])
def test_broken_json_does_not_hide_siblings_in_the_same_paid_rank(tmp_path, bad):
    t = open_task(tmp_path)
    options = dispatch([])
    texts = {k: "!" if k == bad else json.dumps(k) for k in VALUES}
    options.update(
        generate=t.ranked(
            lambda *_: Draft("|".join(texts.values()), 3, model_calls=1),
            split=lambda s: dict(zip(VALUES, s.split("|"))),
        ),
        expand=["depot"],
        decode="json",
    )
    b = t.propose([dict(id="1", input={})], **options)
    item = b["items"][0]
    assert item["answer"] is None and item["diagnosis"] == "invalid_json"
    assert set(item["candidates"]) == set(VALUES) - {bad}
    assert item["cost"]["model_calls"] == 1 and item["cost"]["reads"] == 0
    assert t.history()[0]["invalid_choices"] == [bad]
    target = "depot" if bad != "depot" else "dock"
    report = t.grade(b, {"1": target})
    assert report["candidate_hits"] == report["selection_misses"] == 1
    assert report["deferred"] == 1 and not t.recall("1")


def test_invalid_custom_text_defers_without_interrupting_batch_grading(tmp_path):
    t = open_task(tmp_path)
    b = t.propose(
        [dict(id="x", input="!"), dict(id="y", input="3")],
        generate=lambda x, *_: Draft(x, 1, model_calls=0),
        decode=int,
    )
    invalid, valid = b["items"]
    assert invalid["answer"] is None and invalid["diagnosis"] == "invalid_output"
    assert invalid["invalid_choices"] == ["answer"] and not invalid["candidates"]
    assert valid["answer"] == "3" and valid["invalid_choices"] == []
    refs = {"x": 3, "y": 3}
    before = t.progress()

    def unavailable(*args):
        raise ValueError("reference service error")

    with pytest.raises(ValueError, match="reference service error"):
        t.grade(b, refs, decode=int, verify=unavailable)
    r = t.grade(b, refs, decode=int)
    assert r["correct"] == r["deferred"] == r["candidate_hits"] == 1
    assert t.progress() == before and before["active"] == 0


@pytest.mark.parametrize("bad", ["dock", "hub", "depot"])
def test_custom_rank_decoder_rejects_bad_sibling_before_measurement(tmp_path, bad):
    t = open_task(tmp_path)
    args = dispatch([])
    texts = {k: "!" if k == bad else str(i) for i, k in enumerate(VALUES)}
    args.update(
        generate=t.ranked(
            lambda *_: Draft("|".join(texts.values()), 3, model_calls=1),
            split=lambda s: dict(zip(VALUES, s.split("|"))),
        ),
        expand=["depot"],
        decode=int,
    )
    b = t.propose([dict(id="1", input={})], **args)
    item = b["items"][0]
    assert item["answer"] is None and item["invalid_choices"] == [bad]
    assert set(item["candidates"]) == set(VALUES) - {bad}
    assert item["diagnosis"] == "invalid_output"
    assert item["cost"]["model_calls"] == 1 and not item["cost"]["reads"]
    result = t.grade(b, {"1": 2 if bad != "depot" else 0}, decode=int)
    assert result["candidate_hits"] == result["selection_misses"] == 1
