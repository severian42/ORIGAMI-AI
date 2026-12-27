import hashlib, json
import numpy as np
import pytest
from origami import Diagnosis, DiagnosisPolicy


def permit(*_):
    return True


def empty(**kw):
    return DiagnosisPolicy(
        **dict(
            dict(
                receiver="demo",
                probes={"a": 1, "b": 1},
                repairs={"odd": [], "even": []},
            ),
            **kw,
        )
    )


X = [[0, 0], [0, 1], [1, 0], [1, 1]] * 2
Y = [[a != b, a == b] for a, b in X]


def learn(policy, **kw):
    policy.fit(["case"] * 8, X, Y, groups=[str(i) for i in range(8)], **kw)
    return policy


def decide(p, context="case", obs=(0, 1)):
    return p.diagnose(context, observe=dict(zip(("a", "b"), obs)).get, authorize=permit)


def test_interaction_and_controls():
    a = learn(empty())
    b = learn(empty(), mode="greedy")
    for x in X:
        r = decide(a, obs=x)
        assert isinstance(r, Diagnosis) and r.spent == 2 and r.support == 2
        assert r.repair == ("odd" if x[0] != x[1] else "even")
        assert decide(b, obs=x).spent == 0
    assert decide(learn(empty(budget=1))).spent == 0
    assert decide(learn(empty(), price=0.26)).spent == 0
    assert decide(learn(empty(), mode="fixed", schedule=["b", "a"])).probes == (
        "b",
        "a",
    )
    assert decide(learn(empty(), minimum=0.6)).spent == 2


def test_conditional_path_and_prerequisites():
    p = empty(repairs={"approve": [], "refer": ["a", "b"]})
    y = [bool(a and b) for a, b in X]
    p.fit(["case"] * 8, X, [[not t, t] for t in y], groups=[str(i) for i in range(8)])
    assert decide(p).probes == ("a",)
    assert decide(p, obs=(1, 1)).repair == "refer"
    p = learn(
        empty(repairs={"odd": ["a", "b"], "even": ["a", "b"]}, probes={"a": 1, "b": 2})
    )
    assert decide(p).repair is None
    assert decide(learn(empty(probes={"a": 1, "b": 2}, budget=3))).spent == 3


def test_unavailable_unseen_and_low_support():
    p = learn(empty())
    assert decide(p, "unknown").spent == 0
    for obs in [(None, 1), (2, 1)]:
        r = decide(p, obs=obs)
        assert r.repair is None and r.spent == 1
    for val in (True, -1, 32, 0.1):
        with pytest.raises(ValueError):
            decide(p, obs=(val, 0))
    p.fit(["case"] * 8, X, Y, groups=["same"] * 8)
    assert decide(p).repair is None


@pytest.mark.parametrize(
    "verdict,action",
    [
        (True, "preserve"),
        (None, "investigate"),
        (1, "investigate"),
        (np.bool_(False), "investigate"),
    ],
)
def test_no_access(verdict, action):
    def trap(*_):
        raise AssertionError("accessed")

    r = empty().repair(
        3,
        context=trap,
        observe=trap,
        attempt=trap,
        verify=lambda _: verdict,
        authorize=permit,
    )
    assert r["action"] == action and r["answer"] == (3 if verdict is True else None)


@pytest.mark.parametrize("denied", ["request", "context", "probe", "repair", "return"])
def test_guards(denied):
    audit = []

    def guard(stage, name):
        audit.append(stage)
        return stage != denied

    def callback(value):
        assert denied not in audit
        return value

    with pytest.raises(PermissionError):
        learn(empty()).repair(
            0,
            context=lambda: callback("case"),
            observe=lambda k: callback(1),
            attempt=lambda k: callback(1),
            verify=lambda x: callback(bool(x)),
            authorize=guard,
        )
    assert audit[-1] == denied


def test_sandbox_gate():
    for accept in [True, False, None, 1]:
        checks = []

        def verify(x):
            checks.append(x)
            return False if x == "original" else accept

        res = learn(empty()).repair(
            "original",
            context=lambda: "case",
            observe=lambda k: 0,
            attempt=lambda k: k,
            verify=verify,
            authorize=permit,
        )
        assert checks == ["original", "even"]
        assert res["answer"] == ("even" if accept is True else None)


def test_binding(tmp_path):
    f = tmp_path / "policy"
    p = learn(empty())
    sha = p.save(f)
    q = empty()
    q.load(f, sha256=sha)
    assert decide(p) == decide(q)
    for k in [
        dict(receiver="other"),
        dict(probes={"b": 1, "a": 1}),
        dict(budget=0),
        dict(repairs={"odd": ["b"], "even": []}),
    ]:
        with pytest.raises(ValueError):
            empty(**k).load(f, sha256=sha)
    obj = json.loads(f.read_text())
    obj["roots"]["case"][1] = 1
    f.write_text(json.dumps(obj))
    for digest in (sha, hashlib.sha256(f.read_bytes()).hexdigest()):
        with pytest.raises(ValueError):
            p.load(f, sha256=digest)


def test_invalid_inputs():
    for kw in [
        dict(probes={"a": 0}),
        dict(repairs={"ok": ["a", "a"]}),
        dict(budget=True),
        dict(probes={"a": 1, "A": 2}),
    ]:
        with pytest.raises(ValueError):
            empty(**kw)
    with pytest.raises(RuntimeError):
        decide(empty())
    for kw in [
        dict(mode="fixed", schedule=["b", "b"]),
        dict(price=float("nan")),
        dict(mode="online"),
        dict(min_groups=0),
    ]:
        with pytest.raises(ValueError):
            learn(empty(), **kw)
    with pytest.raises(ValueError):
        empty().fit(["case"] * 8, X, np.array(Y, int), groups=["a"] * 8)
