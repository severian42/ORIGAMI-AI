"""CPU tests for the contract. MLX verification lives under benchmarks/v03."""

import json
import numpy as np
import pytest
import origami as api
from origami.integrated.data import rows, render, distinct
from origami.integrated.views import readout
from origami.integrated.runtime import byte_limit, resolve
from origami.integrated.chat import extractive, chat
from origami.integrated.training import batches, pair_indices, collate
from origami.integrated.commands import register


class Fake:
    setup = 0.0
    kind = "smollm3"
    adapter = None

    def scores(self, texts):
        # Mimic a position-independent reader of the explicitly linked note.
        self.requests = texts
        out = []
        for text in texts:
            if "landed in Rome" in text:
                wanted = "Rome"
            else:
                wanted = "Oslo"
            options = [
                l[3:] for l in text.splitlines() if len(l) >= 3 and l[1:3] == ". "
            ]
            j = options.index(wanted) if wanted in options else 0
            out.append(np.eye(8)[j] * 6)
        work = dict(
            positions=sum(map(len, texts)),
            padded=len(texts) * max(map(len, texts)),
            passes=len(texts),
            seconds=0.0,
        )
        return np.array(out), np.ones((len(out), 5)), work

    def encode(self, s):
        return list(s)

    def complete(self, text, max_tokens):
        return dict(text="Rome", prompt_tokens=len(text), generated=2)

    max_length = 4096


def tasks(tag="a"):
    base = dict(
        prompt=f"Where did courier {tag} land?",
        choices=["Oslo", "Rome", "Paris"],
        group=tag,
        skill="transfer",
    )
    docs = [
        f"Courier {tag} took the Kite.",
        "The Kite landed in Rome.",
        "The Fox was delayed.",
    ]
    return [
        dict(**base, id=tag + "1", documents=docs, answer=1),
        dict(**base, id=tag + "2", documents=docs[::-1], answer=1),
        dict(
            **base,
            id=tag + "3",
            documents=["The Kite landed in Oslo.", docs[2], docs[0]],
            answer=0,
        ),
    ]


def test_inputs():
    assert rows(dict(prompt="a", completion="b"))[0]["answer"] == "b"
    assert rows(dict(prompt="a", choices=["x", "y"], answer="y"))[0]["answer"] == 1
    with pytest.raises(ValueError):
        distinct(rows(tasks()), rows(tasks()[1:]))
    assert rows(tasks(), labels=False)[0]["group"] == "a"
    with pytest.raises(ValueError):
        rows([])
    for bad in [
        dict(choices=["x", "x"]),
        dict(answer=9),
        dict(answer=True),
        dict(prompt=""),
        dict(documents="text"),
    ]:
        with pytest.raises(ValueError):
            rows([{**tasks()[0], **bad}])
    with pytest.raises(ValueError):
        rows(tasks() * 2)


def test_memory(tmp_path):
    mem = api.memory(
        ["Northwind is led by Sara.", "Ava lives in Cork.", "Sara lives in Lima."]
    )
    assert mem.documents[0].startswith("Northwind")
    docs = mem.retrieve("Where does Northwind leader live?", 2)
    assert [r["id"] for r in docs] == [0, 2]
    assert docs[1]["path"] == [0, 2]
    assert len(mem.retrieve("notpresent")) == 3
    mem.add("The new policy is online.")
    assert mem.retrieve("policy", 1)[0]["id"] == 3
    for method in ["bm25", "expand", "relational", "graph", "broken", "full"]:
        assert len({r["id"] for r in mem.retrieve("Northwind", 10, method)}) == 4
    mem.save(tmp_path / "m")
    assert api.Memory.load(tmp_path / "m").documents == mem.documents
    with pytest.raises(FileExistsError):
        mem.save(tmp_path / "m")
    with pytest.raises(TypeError):
        api.Memory("a")
    with pytest.raises(ValueError):
        mem.add(" ")
    with pytest.raises(ValueError):
        mem.retrieve("q", 1, "bad")


def test_alignment():
    m = api.Model(Fake())
    p = api.Policy("full", 3, 3)
    x = tasks("abc")
    t, c = api.measure(m, x, policy=p)
    assert c["passes"] == 9
    assert np.array(t[0]["logits"]).argmax(1).tolist() == [1] * 3
    assert "answer" not in t[0]
    for rule in ("mean", "prob", "robust", "native"):
        assert readout(t[0], rule).argmax() == 1
    for opts in ([1, 9], [0, 20], [2, 0]):
        with pytest.raises(ValueError):
            api.Policy("full", *opts)


def test_groups(tmp_path):
    m = api.Model(Fake())
    base = m.analyze(tasks(), policy=api.Policy("full", 3, 1))
    rep = api.analyze(
        m, tasks(), capabilities=["transfer"], policy=api.Policy("full", 3, 3)
    )
    assert rep.overall["preserved"] == rep.overall["responsive"] == 1
    assert rep.overall["complete"] == 1 and rep.overall["groups"] == 1
    rep.save(tmp_path / "r")
    assert api.Report.load(tmp_path / "r").overall == rep.overall
    assert api.verify(base, rep)["ci95"] == [0, 0]
    assert api.diagnosis(rep)["unstable"] == 0
    with pytest.raises(ValueError):
        api.verify(base, m.analyze(tasks("b")))
    with pytest.raises(ValueError):
        m.analyze(tasks(), capabilities=["missing"])
    with pytest.raises(ValueError):
        api.recommend([base, rep], protect=["other"])
    with pytest.raises(FileExistsError):
        rep.save(tmp_path / "r")


def test_workflow(tmp_path):
    m = api.Model(Fake())
    w = api.Workflow(m, policies=[api.Policy("full", 3, 1), api.Policy("none", 2, 1)])
    with pytest.raises(ValueError):
        w.check(tasks())
    w.calibrate(tasks("train"))
    with pytest.raises(ValueError):
        w.check(tasks("train"))
    result = w.check(tasks("test"), all_policies=True, out=tmp_path / "out")
    assert (tmp_path / "out/check.json").exists()
    assert result["effect"]["complete_gain"] == 0
    m.memory.add("different")
    with pytest.raises(ValueError):
        w.check(tasks("test"))
    assert m.predict(tasks("more"), budget=0)["chosen"] is None
    with pytest.raises(ValueError):
        m.use_plan(dict(chosen=None))
    assert api.predict(m, tasks("pilot"))["acquisition_positions"] > 0


def test_answer_and_generation():
    m = api.Model(Fake()).enable_relational_inference(compute_budget=1.5)
    assert api.infer(m, "Hello") == "Rome"
    assert (
        api.infer(m, "Hello", choices=["Oslo", "Rome"], abstain=True)["index"] is None
    )
    assert (
        m.answer("Q", ["Oslo", "Rome"], documents=["ROMEO"], extract=True)["source"]
        == "model"
    )
    assert (
        m.answer("Q", ["Oslo", "Rome"], documents=["ROME"], extract=True)["source"]
        == "unique_mention"
    )
    assert (
        m.answer("Q", ["Oslo", "Rome"], documents=["Rome or Oslo"], extract=True)[
            "source"
        ]
        == "model"
    )
    assert (
        m.generate("Q", documents=["somewhere"], return_details=True)["check"]
        == "budget"
    )
    with pytest.raises(ValueError):
        m.enable_relational_inference(compute_budget=0.5)
    with pytest.raises(ValueError):
        chat("lfm3", "<|im_start|>")
    assert "<think>" in chat("smollm3", "Q")
    assert byte_limit("12GB") == 12_000_000_000
    with pytest.raises(ValueError):
        byte_limit("1.0M")


def test_batches():
    a = tasks("a") + tasks("b")
    seq = list(batches(a, 4, 4, 123))
    assert seq == list(batches(a, 4, 4, 123)) and all(len(x) == 3 for x in seq)
    with pytest.raises(ValueError):
        list(batches(a, 2, 2, 123))
    assert pair_indices(a, False) == ([0, 0, 3, 3], [1, 2, 4, 5], [1, 2, 4, 5])
    assert pair_indices(a, True)[2] != pair_indices(a, False)[2]

    class Engine:
        mx = np

    x, w, at, y = collate(Engine(), [([5, 6, 7], [7, 8]), ([2], [9])])
    assert x.shape == (2, 32) and at.tolist() == [1, 2, 0]
    assert w.tolist() == [0, 0, 1] and y.tolist() == [7, 8, 9]


def test_dispatch(monkeypatch):
    monkeypatch.setattr(api.Trainer, "train", lambda self, data, **kw: kw["steps"])
    assert api.train(api.Model(Fake()), [], out="none", steps=3) == 3


def test_dashboard_escaping(tmp_path):
    case = tasks("x</script><script>alert(1)</script>")
    m = api.Model(Fake())
    rep = m.analyze(case)
    path = api.dashboard(rep, rep, tmp_path / "view.html")
    doc = path.read_text()
    assert doc.count("</script>") == 1
    assert "<script>alert(1)" not in doc and "textContent" in doc


def test_cli_report(monkeypatch, tmp_path):
    from origami.cli import main

    rep = api.Model(Fake()).analyze(tasks())
    rep.save(tmp_path / "r.json")
    main(
        [
            "compare",
            str(tmp_path / "r.json"),
            str(tmp_path / "r.json"),
            "--html",
            str(tmp_path / "v.html"),
        ]
    )
    assert (tmp_path / "v.html").exists()


def test_rotation_diagnostics_export(tmp_path):
    m = api.Model(Fake())
    pol = api.Policy("full", 3, 2)
    rep = m.analyze(tasks("fresh"), policy=pol)
    assert isinstance(api.diagnosis(rep)["rescues_by_rotation"], int)
    json.dumps(api.diagnosis(rep))
    study = api.Workflow(m, policies=[pol])
    study.calibrate(tasks("pilot"))
    study.check(tasks("fresh"), out=tmp_path / "report")
    assert (
        json.loads((tmp_path / "report/check.json").read_text())["diagnosis"][
            "unstable"
        ]
        == 0
    )
