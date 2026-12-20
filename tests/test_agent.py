"""Behavioral controls for the one-request local self-audit loop."""

import json
import numpy as np
import pytest

from origami.portable.agent import _contrast, _decision
from origami.portable.runtime import Runtime
from origami.portable.session import Session


class Probe:
    depth, width, context = 8, 6, 1024
    fingerprint, device, dtype, kind = "fixed", "cpu", "float", "synthetic"
    damaged = False
    poison = False
    same = False

    def encode(self, s):
        return list(s.encode())

    def decode(self, ids):
        return bytes(ids).decode()

    def run(self, ids, depths, edit, steps, *, positions=None):
        text = self.decode(ids)
        order = 1 if "A. North" in text else -1
        v = np.array([1.0, 0.08 * order, 0, 0, 0, 0])
        if "Question: ..." not in text:
            v[2] = order * 0.17
        if "Recheck the problem." in text:
            score = -order
        else:
            score = 1.4 + 0.2 * order
        z = np.zeros(256)
        z[65] = score
        if self.damaged:
            z[34] = 1
        if edit is not None:
            assert 0 < np.linalg.norm(edit[1]) <= 0.16001
            z[65] += 0.1
            self.damaged = self.poison
        h = {
            i: (v + edit[1] if edit is not None and i > edit[0] else v)[None]
            for i in depths
        }
        answer = "South" if self.same or text.startswith("Give") else "North"
        return h, z, self.encode(answer) if steps else []


def test_contrast_removes_order_only_and_keeps_task():
    # Disjoint, orthogonal option and task perturbations.
    s = np.array([[[1.0, 0.1, 0.1]], [[1.0, -0.1, -0.1]]])
    n = s.copy()
    n[:, :, 2] = 0
    _, projected, raw, mag, retained = _contrast(s, n)
    assert abs(projected[1]) < 0.1 and abs(raw[1]) > 0.5
    assert mag[0] > 0 and 0 < retained[0] < 1
    assert np.isclose(np.linalg.norm(projected), 1)
    assert abs(np.dot(projected, s[0, 0])) < 1e-8
    assert np.ptp(_decision(np.zeros(2), np.array([-100.0, 500.0]))) <= 0.400001


def test_recovery_and_model_veto():
    with Runtime(Session(Probe())) as bot:
        first = bot.reflect("Where?", ["South", "North"], review=False)
        assert (
            first.action == "revise"
            and first.draft == "South"
            and first.answer == "North"
        )
        assert first.trace["restored"] and first.trace["drift"][-1] > 0
        assert first.work["prefills"] == 6 and first.work["edits"] == 1
        again = bot.reflect("Where?", ["South", "North"], compare=True)
        assert again.trace["review"]["accepted"] is False
        assert again.answer == "South" and again.work["prefills"] == 13
        assert again.trace["primary_work"]["prefills"] == 6
        assert bot.cache_bytes == 0
        assert json.dumps(again.trace, allow_nan=False)
        r = bot.reflect("Where?", review=False)
        assert r.trace["proposed"] and r.trace["candidates"] == ["South", "North"]
        assert r.answer == "North" and r.work["prefills"] == 8
    with pytest.raises(RuntimeError):
        bot.reflect("Where?")


def test_agreement_and_nonrestoration():
    b = Probe()
    b.same = True
    m = Session(b)
    r = m.reflect("Where?")
    assert r.action == "preserve" and r.work["edits"] == 0 and r.work["prefills"] == 2
    b.poison = True
    with pytest.raises(ArithmeticError, match="replay"):
        m.reflect("Where?", ["North", "South"])


@pytest.mark.parametrize(
    "choices", [["a"], ["b", " B"], ["a", "b\nA"], ["a"] * 5, "ab", [None, "b"]]
)
def test_bad_request_costs_nothing(choices):
    m = Session(Probe())
    with pytest.raises(ValueError):
        m.reflect("?", choices)
    assert m.work["prefills"] == 0


def test_cli_batch(monkeypatch, capsys):
    from origami.portable import agent_cli
    from io import StringIO

    monkeypatch.setattr(
        agent_cli, "autonomous", lambda *a, **kw: Runtime(Session(Probe()))
    )
    monkeypatch.setattr(
        "sys.stdin",
        StringIO(
            '{"id":42,"question":"Where?","choices":["South","North"]}\n{"bad":true}\n'
        ),
    )
    agent_cli.main(["model", "--batch", "--no-review"])
    a, b = map(json.loads, capsys.readouterr().out.splitlines())
    assert a["id"] == 42 and a["answer"] == "North"
    assert "error" in b


def test_real_torch_backbone_unchanged(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from origami import from_torch

    torch.manual_seed(304)
    tok = Tokenizer(
        models.WordLevel(
            {
                w: i
                for i, w in enumerate(
                    [
                        "<unk>",
                        "A",
                        "B",
                        "C",
                        "D",
                        "East",
                        "West",
                        ":",
                        "Question",
                        "Answer",
                        ".",
                        "Choices",
                        "Left",
                        "?",
                    ]
                )
            },
            unk_token="<unk>",
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>"
    )
    cfg = transformers.LlamaConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=16,
    )
    model = transformers.LlamaForCausalLM(cfg).eval()
    params = [p.detach().clone() for p in model.parameters()]
    with from_torch(model, tokenizer) as runtime:
        r = runtime.reflect("Left?", ["East", "West"], compare=True)
        assert r.trace["restored"] and r.trace["drift"][-1] > 0
        assert r.work["edits"] == 3
        from origami import load_evidence, Receiver

        r = runtime.audit("Left?", ["East", "West"])
        assert r.verify()["level"] == "causal"
        assert r.verify(Receiver("East"))["receiver"]["status"] == "measured"
        assert r.inspect()["audit_work"]["prefills"] == 11
        assert (
            "Propagation through" in r.visualize()
            and "Receiver target" in r.visualize()
        )
        saved = load_evidence(r.export_evidence(tmp_path / "raw"))
        assert saved.verify() == r.verify()
        controls = runtime.replay_audit(saved)
        assert controls == saved.verify()["controls"]
        assert (
            controls["cancel"]
            == controls["reverse_transplant"]
            == controls["reverse_cancel"]
            == controls["reverse_direct"]
            == 0
        )
        assert (
            saved.verify()["overhead_verified"] and saved.verify()["reverse_verified"]
        )
        # A faulty exporter may produce internally consistent file digests.
        import shutil, hashlib

        for key in (
            "reverse_logits",
            "prefills",
            "interventions",
            "prompt_tokens",
            "parameter_checks",
            "passes",
            "total_seconds",
            "reverse_direct",
            "reverse_transplant",
            "reverse_cancel",
            "unused",
            "impossible",
        ):
            copy = tmp_path / key
            shutil.copytree(tmp_path / "raw", copy)
            f = copy / "record.json"
            record = json.loads(f.read_text())
            if key == "unused":
                np.save(copy / "state-unused.npy", np.ones(4))
            elif key == "impossible":
                record["meta"]["result"]["trace"]["primary_seconds"] = -100
                f.write_text(json.dumps(record))
            elif key.startswith("reverse"):
                a = copy / (
                    ("state-" if key == "reverse_logits" else "control-") + key + ".npy"
                )
                z = np.load(a)
                z[record["meta"]["labels"][0]] += 1
                np.save(a, z)
            else:
                record["extra"][key] = [] if key == "passes" else 0
                f.write_text(json.dumps(record))
            manifest = copy / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        x.name: hashlib.sha256(x.read_bytes()).hexdigest()
                        for x in copy.iterdir()
                        if x != manifest
                    }
                )
            )
            with pytest.raises(ValueError):
                load_evidence(copy)
        assert not any(m._forward_pre_hooks for m in model.modules())
        m, a, c = r._evidence
        for key in ["delta4", "z5", "edit_after", "clean_path"]:
            data = a[key].copy()
            a[key].flat[0] += 2
            with pytest.raises(ValueError):
                r.verify()
            a[key] = data
        c["cancel"][0] += 1
        with pytest.raises(ValueError):
            r.verify()
        assert not any(m._forward_hooks for m in model.modules())
    assert all(torch.equal(p, q) for p, q in zip(params, model.parameters()))
    assert not any(m._forward_hooks for m in model.modules())


def test_trace_report_and_skipped(tmp_path):
    import origami
    from origami.cli import main

    with Runtime(Session(Probe())) as bot:
        r = bot.reflect("test </script><script>alert(1)</script>", ["South", "North"])
        assert r.verify()["level"] == "trace"
        assert r.verify(origami.Receiver("North"))["receiver"]["status"] == "reported"
        assert r.inspect()["sites"] and r.inspect()["work"]["edits"] == 1
        assert "</script><script>alert" not in r.visualize()
        p = r.export_evidence(tmp_path / "case")
        assert origami.load_evidence(p).verify() == r.verify()
        main(["evidence", "view", str(p), "--html", str(tmp_path / "x.html")])
        with pytest.raises(FileExistsError):
            r.visualize(tmp_path / "x.html")
        with pytest.raises(FileExistsError):
            r.export_evidence(p)
        (p / "record.json").write_text("bad")
        with pytest.raises(ValueError, match="manifest"):
            origami.load_evidence(p)
        r.trace["final_scores"][0] += 3
        with pytest.raises(ValueError):
            r.verify()
        bot.session._backend.same = True
        skipped = bot.reflect("Which?")
        assert skipped.verify()["level"] == "skipped"
        assert (
            origami.load_evidence(skipped.export_evidence(tmp_path / "skip")).verify()[
                "level"
            ]
            == "skipped"
        )
        with pytest.raises(ValueError):
            bot.audit("Which?")
        with pytest.raises(ValueError):
            bot.reflect("Which?", audit=True, compare=True)


class TransferProbe(Probe):
    """Artificial positive control. One orthogonal component causes a transportable effect."""

    def run(self, ids, depths, edit, steps, *, positions=None):
        h, z, tokens = super().run(ids, depths, edit, steps, positions=positions)
        text = self.decode(ids)
        z[:] = 0.0
        first = 65 if "A. North" in text else 66
        z[first] = -0.01
        if edit is not None:
            if "stable" not in text:
                z[first] = float(edit[1][2]) * 4
            if "counterexample" in text:
                z[first] *= -1
        return h, z, tokens


def test_protected_transfer_and_falsification():
    from origami import Receiver

    with Runtime(Session(TransferProbe())) as bot:

        def attempt(test="Different?", protected="stable?", target="North", gain=0.05):
            return bot.control(
                "First?",
                ["North", "South"],
                Receiver(target, gain),
                verify_on=test,
                protect=[protected],
            )

        accepted = attempt()
        assert accepted.action == "verified" and len(accepted.trials) == 18
        assert len(accepted.checks) == 3 and all(x["passed"] for x in accepted.checks)
        assert accepted.selected["strength"] == 0.04 and accepted.work["edits"] == 24
        assert "Paired slope" in accepted.visualize()
        assert attempt("counterexample?").action == "preserve"
        assert attempt(protected="unrelated?").action == "preserve"
        assert attempt(gain=9).reason == "no_measured_solution"
        assert attempt(target="South").selected["strength"] == -0.04
        with pytest.raises(ValueError):
            attempt(" FIRST?  ")
        with pytest.raises(ValueError):
            Receiver("North", float("nan"))
        with pytest.raises(ValueError):
            bot.control("x", ["a", "b"], Receiver("a"), verify_on="y", strengths=[0.17])
