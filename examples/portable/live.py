"""Use invented language pairs and a separate decision check. No downloads."""

from origami import from_pretrained, Transform
from tempfile import TemporaryDirectory
from pathlib import Path
import sys, json


def prompt(item, color):
    return f"The {item} is painted {color}. The color of the {item} is"


def run(name, device="auto"):
    with from_pretrained(name, device=device) as m:
        examples = [
            (prompt(item, "red"), prompt(item, "blue"))
            for item in ("door", "box", "bench")
        ]
        relation = m.learn(
            examples, protect=[(prompt("truck", "green"), prompt("truck", "yellow"))]
        )
        with TemporaryDirectory() as d:
            f = Path(d) / "change.origami"
            relation.save(f)
            assert Transform.load(f) == relation
        q = prompt("boat", "red")
        out = dict(model=m.info, measurement=m.measure(*examples[0]))
        # Construct the endpoint before inspecting any choices.
        try:
            endpoint = m.reconstruct(q, relation)
        except ValueError as exc:
            out["endpoint"] = {"abstained": str(exc)}
        else:
            candidates = [prompt("boat", c) for c in ("green", "blue", "white")]
            out["endpoint"] = dict(
                match=vars(m.match(endpoint, candidates)),
                continuation=m.generate(q, target=endpoint, max_new_tokens=4),
            )
        # Self-reconstruction checks the analytic identity only. It is not transfer.
        a, b = examples[0]
        exact = m.reconstruct(a, m.learn([(a, b)]))
        out["identity"] = vars(m.match(exact, [a, b], min_gap=0))
        assert (
            out["identity"]["answer"] == b and out["identity"]["order"][0][1] > 0.9999
        )
        out["rank"] = vars(
            m.rank(
                q,
                [prompt("boat", c) for c in ("green", "blue", "white")],
                relation=relation,
            )
        )
        out["audit"] = m.audit(q, relation)
        assert (
            out["audit"]["restored"]
            and out["audit"]["repeatable"]
            and out["audit"]["max_logit_change"] > 0
        )
        controls = ["The capital of France is", "Two plus two equals"]
        checks = [(prompt(item, "red"), " blue", " red") for item in ("car", "house")]
        policy = m.select(
            relation, checks, protected=controls, strengths=(0.15, 0.3, 0.5)
        )
        out["policy"] = dict(
            action=policy.action,
            reason=policy.reason,
            trials=policy.trials,
            reads=policy.reads,
        )
        margin = m.select(relation, checks, protected=controls, goal="margin")
        out["margin"] = dict(action=margin.action, trials=margin.trials)
        rejected = m.select(
            relation, checks, protected=controls, max_js=0.0, goal="margin"
        )
        assert rejected.action == "preserve"
        out["strict"] = dict(
            action=rejected.action, reason=rejected.reason, trials=rejected.trials
        )
        out["unmodified"] = m.generate(q, max_new_tokens=4)
        out["manual"] = m.generate(q, relation=relation, max_new_tokens=4)
        out["adaptive"] = m.generate(q, plan=policy, max_new_tokens=4)
        assert m.generate(q, max_new_tokens=4) == out["unmodified"]
        assert policy.action != "preserve" or out["unmodified"] == out["adaptive"]
        out["work"] = m.work
        return out


if __name__ == "__main__":
    print(json.dumps(run(*sys.argv[1:]), indent=2))
