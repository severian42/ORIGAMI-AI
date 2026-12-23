"""Local LFM3-Omni lesson. Never install generated rules in your checkout."""

import argparse
import json
from pathlib import Path
from origami.evolve import GitVerifier, RSI, omni_prompt

EXISTING = "*.tmp"
NAMES = {
    "teach": "log cache stage bin build bundle csv output work",
    "practice": "bak target data idx release reports raw dist debug",
    "calibrate": "aux assets temp map objects files",
    "validate": "trace vendor scratch err coverage jobs",
    "test": "pdf public logs zip private runs tar artifacts results png packages exports sql notebooks snapshots",
}


def request(kind, name, variant, unseen):
    if kind == 0:
        subject = f"files ending in .{name}"
        pattern = "*." + name
    elif kind == 1:
        subject = f"directories named {name}"
        pattern = name + "/"
    else:
        subject = f"everything under the top-level folder {name}"
        suffix = " except its keep.txt file" if variant else " without exceptions"
        if unseen:
            suffix = (
                " but keep its direct child keep.txt visible"
                if variant
                else ", including keep.txt"
            )
        return subject + suffix, (
            f"/{name}/*\n!/{name}/keep.txt" if variant else f"/{name}/"
        )
    if unseen:
        location = "only at the top level" if variant else "at every depth"
    else:
        location = (
            "in the repository root only" if variant else "anywhere in the repository"
        )
    return subject + " " + location, ("/" if variant else "") + pattern


def contract(kind, name, variant, hidden):
    # Specify desired outcomes directly. No pattern matching or candidate answer here.
    token = "unseen" if hidden else "demo"
    deep = "lib/tests/" if hidden else "src/"
    p = {
        token + ".tmp": True,
        deep + token + ".tmp": True,
        "README.md": False,
        deep + "source.py": False,
    }
    if kind == 0:
        leaf = token + "." + name
        p.update(
            {
                leaf: True,
                deep + leaf: not variant,
                leaf + "x": False,
                deep + leaf + ".txt": False,
            }
        )
    elif kind == 1:
        p.update(
            {
                name + "/" + token: True,
                deep + name + "/" + token: not variant,
                "other/" + name: False,
                name + "x/" + token: False,
                name + "/" + deep + token: True,
            }
        )
    else:
        p.update(
            {
                name + "/keep.txt": not variant,
                name + "/" + token: True,
                name + "/" + deep + "keep.txt": True,
                deep + name + "/" + token: False,
                deep + name + "/keep.txt": False,
                name + "2/" + token: False,
            }
        )
    if kind != 0:
        # Hypothetical file in an alternate checkout where the directory is absent.
        p[name] = False
    if hidden:
        p.update(
            {
                "docs/guide.md": False,
                "tests/main.py": False,
                "LICENSE": False,
                "a/b/c/prior.tmp": True,
            }
        )
    return p


VARIED = {
    "teach": "log cache stage bin build bundle csv output work raw dist debug bak target data map objects files idx release reports aux assets temp err coverage jobs pdf public logs zip private runs png packages exports",
    "practice": "db resources inbox dat code sandbox yaml html journal gz graphics saves",
    "calibrate": "tif previews media msi tempdir deploy",
    "validate": "rb backups local ico scripts results rst source project",
    "test": "wav tools downloads mp4 models images ts modules archive ini fonts sessions doc components storage",
}


def varied_request(kind, name, variant, form):
    if form == 0:
        return request(kind, name, variant, False)[0]
    if form == 1:
        return request(kind, name, variant, True)[0]
    if kind == 2:
        base = "the contents of the root directory " + name
        if form == 2:
            return base + (
                " except for keep.txt directly inside it"
                if variant
                else " including all its files"
            )
        return base + (
            " but leave keep.txt directly inside it visible"
            if variant
            else " with no exceptions"
        )
    what = f"files ending in .{name}" if kind == 0 else f"directories named {name}"
    if form == 2:
        return what + (
            " at the repository root and nowhere else"
            if variant
            else " anywhere in this tree"
        )
    return what + (" at the root only" if variant else " at any depth")


def make(varied=False):
    probes = {}

    def pairs(split):
        rows = []
        for i, name in enumerate((VARIED if varied else NAMES)[split].split()):
            for variant in (False, True):
                intent, gold = request(i % 3, name, variant, split == "test")
                if varied:
                    form = 3 if split == "test" else i // 3 % 3
                    intent = varied_request(i % 3, name, variant, form)
                q = omni_prompt(
                    "Return only the raw .gitignore lines to append, no markdown. Preserve existing *.tmp exclusions. Ignore "
                    + intent
                    + "."
                )
                rows.append(dict(prompt=q, answer=gold, pair=f"{split}-{name}"))
                probes[q] = contract(i % 3, name, variant, split == "test")
        return rows

    def old(start):
        return [
            dict(
                prompt=omni_prompt(
                    f"What is the filename without extension in src/app{i}/{word}.py? One word only."
                ),
                answer=word,
                pair=f"stem{i}",
            )
            for i in range(start, start + 6)
            for word in ("main", "server")
        ]

    lesson = dict(
        lessons=pairs("teach"),
        discover=pairs("practice"),
        calibration=pairs("calibrate"),
        anchors=old(1),
        validation=dict(target=pairs("validate"), stem=old(20)),
        test=dict(target=pairs("test"), stem=old(40)),
        settings=dict(
            rounds=3,
            steps=16,
            lr=0.0005,
            candidates=3,
            rank=8,
            depth=4,
            batch=8,
            tokens=16,
            stop="eos",
            scoped=True,
            step_projection=True,
            rehearsal="uniform",
            preserve_target=True,
        ),
    )
    if varied:
        lesson["settings"].update(rehearsal="adaptive", rounds=4, steps=24)
    return RSI(lesson), probes


def score(rows, probes, field):
    groups = {}
    correct = invalid = extra = missing = 0
    checks = []
    with GitVerifier(probes, existing=EXISTING) as judge:
        for row in rows:
            if row["panel"] != "target":
                continue
            q = row["prompt"]
            observed = judge.probe(q, row[field])
            expected = {k for k, y in probes[q].items() if y}
            if observed is None:
                invalid += 1
            else:
                extra += len(observed - expected)
                missing += len(expected - observed)
            hit = observed == expected
            groups.setdefault(row["pair"], []).append(hit)
            correct += hit
            checks.append(
                dict(
                    pair=row["pair"],
                    ok=hit,
                    observed=sorted(observed) if observed is not None else None,
                )
            )
    return dict(
        correct=correct,
        n=len(checks),
        pairs=sum(len(v) == 2 and all(v) for v in groups.values()),
        invalid=invalid,
        false_ignores=extra,
        missed=missing,
        git_calls=judge.executions,
        git_seconds=judge.seconds,
        checks=checks,
    )


def run(model, out, method, seed, varied=False):
    task, probes = make(varied)
    data = task.lesson()
    practice = {
        r["prompt"]: probes[r["prompt"]]
        for k in ("lessons", "discover")
        for r in data[k]
    }
    test = {r["prompt"]: probes[r["prompt"]] for r in data["test"]["target"]}
    with GitVerifier(practice, existing=EXISTING) as judge:
        result = task.run(
            model,
            out=out,
            backend="mlx",
            mode="supervised" if method == "supervised" else "search",
            settings=dict(seed=seed),
            verify=judge if method == "git" else None,
            records=True,
            progress=lambda event: print(
                event["stage"], event.get("round"), flush=True
            ),
        )
    receipt = task.verify_run(out)
    rows = [
        json.loads(line)
        for line in (out / "predictions.jsonl").read_text().splitlines()
    ]
    scores = {key: score(rows, test, key) for key in ("original", "deployed")}
    # "deployed" is the audited branch even for a blocked run. Require BOTH gates.
    base = scores["original"]
    trial = scores["deployed"]
    lost = sum(
        a["ok"] and not b["ok"]
        for a, b in zip(base["checks"], trial["checks"], strict=True)
    )
    recommend = (
        result["accepted"]
        and not lost
        and trial["correct"] > base["correct"]
        and trial["pairs"] > base["pairs"]
        and not trial["invalid"]
    )
    report = dict(
        eligible=bool(recommend),
        lost=lost,
        varied=varied,
        method=method,
        seed=seed,
        receipt=receipt,
        status=result["status"],
        practice=dict(
            calls=judge.calls,
            executions=judge.executions,
            seconds=judge.seconds,
            passed=judge.passed,
        ),
        scores=scores,
    )
    (out / "git.json").write_text(json.dumps(report, indent=2))
    print(
        "Eligible for human review" if recommend else "Use original",
        result["status"],
        result["reasons"],
        {k: v["correct"] for k, v in scores.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--method", choices=("git", "exact", "supervised"), default="git")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--varied", action="store_true", help="Use the second, larger paired curriculum"
    )
    args = p.parse_args()
    run(**vars(args))
