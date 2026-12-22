"""A real donor can fail several blocks before a responsive readout."""

import json
import numpy as np
import pytest
from origami.portable import Session
from origami.portable.inverse import solve


class Toy:
    depth, width, context = 8, 4, 32
    fingerprint, device, dtype, kind = "one", "cpu", "float", "synthetic"
    labels = ("no", "yes", "other")

    def encode(self, s):
        return [["old", "new", "keep"].index(s)]

    def run(self, ids, depths, edit, steps):
        from origami.portable.sensitivity import Replacement

        x = np.eye(4)[ids[0]]
        h = {k: np.stack([x, x]) for k in depths}
        if edit is not None:
            layer, change = edit
            if isinstance(change, Replacement):
                y = change.value
            else:
                y = (x + change) / np.linalg.norm(x + change)
            if layer >= 6:
                x = y
            self.changed = True
        scores = x[:3] * 2
        if (
            getattr(self, "leak", False)
            and getattr(self, "changed", False)
            and edit is None
        ):
            scores[2] += 0.1
        return h, scores, []


def test_sensitivity_and_restore():
    m = Session(Toy())
    r = m.sensitivity("old", "new", target="yes")
    assert [s["sensitive"] for s in r.sites] == [False, False, True, True]
    assert r.sites[-1]["donor"]["winner"] == "yes"
    assert r.restored and r.work["prefills"] == m.work["prefills"]
    assert r.action == "responsive"
    json.dumps(r.inspect(), allow_nan=False)
    assert m.sensitivity("old", "new", target="other").action == "inconclusive"


def test_low_level_profile():
    m = Session(Toy())
    d = m.learn([("old", "new")])
    with pytest.raises(ValueError, match="checkpoint"):
        solve(m._capture(["old"]), [("old", [d])], "e" * 64, m.layers, m.width, 0.05)
    with pytest.raises(ValueError) as exc:
        m.reconstruct("new", d)
    assert len(exc.value.diagnostics) == 3
    assert {v["status"] for v in exc.value.diagnostics} == {"outward"}
    assert all(v["status"] == "ok" for v in m.reconstruct("old", d).diagnostics)


def test_leak_fails_closed():
    backend = Toy()
    backend.leak = True
    s = Session(backend)
    with pytest.raises(RuntimeError, match="Restore"):
        s.sensitivity("old", "new", target="yes")
    with pytest.raises(RuntimeError, match="closed"):
        s.measure("old", "new")


def test_ignore_last_write_cannot_pass():
    class NoWrite(Toy):
        def run(self, ids, depths, edit, steps):
            return super().run(
                ids, depths, None if edit and edit[0] == 8 else edit, steps
            )

    report = Session(NoWrite()).sensitivity("old", "new", target="yes")
    assert report.reason == "final_donor_mismatch" and report.action == "inconclusive"


def test_diags_for_mixed_paths_and_disagreement():
    from origami import ReconstructionError

    m = Session(Toy())
    d = m.learn([("old", "new")])
    target = m.reconstruct("old", d, also=[("keep", d), ("old", d.reverse())])
    for r in target.diagnostics:
        assert [q["first_failure"] for q in r["paths"]] == [None, "tangent", "outward"]
        assert r["support"] == r["unique_support"] == 1
    with pytest.raises(ReconstructionError) as e:
        m.reconstruct("old", d, also=[("old", m.learn([("old", "keep")]))])
    assert all(v["status"] == "inconsistent" for v in e.value.diagnostics)
    with pytest.raises(ValueError, match="checkpoint"):
        solve({}, [("x", [d])], m.profile, (1, 2, 3), 4, 0.1)
    with pytest.raises(ValueError, match="shape"):
        solve({"x": np.zeros((3, 1, 1))}, [("x", [d])], m.profile, m.layers, 4, 0.1)


class Transfer(Toy):
    def encode(self, s):
        if s == "verify":
            return [3]
        return super().encode(s)

    def run(self, ids, depths, edit, steps):
        return super().run([0] if ids == [3] else ids, depths, edit, steps)


def test_bound_transfer_and_interference():
    m = Session(Transfer())
    d = m.learn([("old", "new")])
    settings = dict(
        target="yes", relation=d, verify_on="verify", protect=["keep"], strength=0.8
    )
    yes = m.sensitivity("old", "new", **settings, max_interference=2)
    assert yes.action == "local_control"
    assert [r["eligible"] for r in yes.controls] == [False, False, True]
    assert yes.work["prefills"] == 41
    no = m.sensitivity("old", "new", **settings, max_interference=0)
    assert no.action == "preserve"
    assert no.controls[2]["verification"]["passed"]
    assert not no.controls[2]["protected"][0]["passed"]
    assert not any(v["eligible"] for v in no.controls)
    back = m.sensitivity("old", "new", **dict(settings, relation=d.reverse()))
    assert back.action == "preserve" and back.diagnostics[0]["status"] == "outward"


@pytest.mark.parametrize(
    "bad",
    [
        dict(protect=[]),
        dict(verify_on="old"),
        dict(verify_on=None),
        dict(min_gain=float("nan")),
        dict(strength=0.99),
        dict(max_interference=-1),
        dict(target="oops"),
    ],
)
def test_invalid_panel_before_work(bad):
    m = Session(Transfer())
    d = m.learn([("old", "new")])
    before = m.work
    with pytest.raises(ValueError):
        m.sensitivity(
            "old",
            "new",
            **dict(
                dict(target="yes", relation=d, verify_on="verify", protect=["keep"]),
                **bad,
            ),
        )
    assert before == m.work


def test_receiver_lab_contract():
    from origami.workbench.app import validate, page
    from origami.workbench.sensitivity import CLASSIFIER, DECODER

    data = dict(model="classifier", inputs=dict(receiver=CLASSIFIER))
    with pytest.raises(ValueError):
        validate(data, None)
    validate(data, None, classifier=True)
    validate(dict(model="smollm2", inputs=dict(receiver=DECODER)), None)
    for wrong in (
        dict(choices=None),
        dict(control={}),
        dict(strength=True),
        dict(foo="other"),
    ):
        with pytest.raises(ValueError):
            validate(
                dict(model="smollm2", inputs=dict(receiver=dict(DECODER, **wrong))),
                None,
            )
    html = page()
    assert "Receiver lab" in html and "/*RECEIVER*/" not in html
    assert "receivers" in html and 'id="rxReport"' in html


def test_workbench_js_rejects_null_and_replays_on_cpu():
    """Exercise the shipped JS with Node's default runtime, no third-party DOM."""
    from importlib.resources import files
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Optional JavaScript runtime")
    source = files("origami.workbench").joinpath("receiver.js").read_text()
    js = (
        """
const assert=require('node:assert/strict');
const nodes={};
const $=id=>nodes[id]??=(Object.create(null));
const text=(id,t)=>$(id).textContent=t;
let snippet;
const dialog=code=>snippet=code;
"""
        + source
        + """
$("rxMode").value="grammar";
rxTasks.set("grammar",{source:"The cats",donor:"The cat",target:" is",choices:[" are"," is"],min_gain:.05,max_interference:.1,strength:.25});
$("rxLearn").checked=true;
for(const value of ['null','{}','{"pairs":[],"verify_on":"a","protect":["b"]}']){
  $("rxPlan").value=value;
  assert.throws(rxSpec,/Direction test needs/);
  $("rxCode").onclick();
  assert.equal(snippet,undefined);
}
$("rxLearn").checked=false;
$("rxCode").onclick();
assert(snippet.includes('device="cpu"'));
assert.equal(rxSpec().control,null);
"""
    )
    subprocess.run([node], input=js, text=True, check=True, timeout=15)
