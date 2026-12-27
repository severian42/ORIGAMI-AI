"""Data import, independent score replay and minimal, model-bound serving bundles."""

from __future__ import annotations
import hashlib
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from .episodes import assess, history_choice, predict, value, EXPERTS
from .job import FROZEN, _commit, _eligible, _load, _mount, _open, _key, _writer, _name


def compile_rows(rows, verifiers, settings):
    """Bounded ingestion of adjacent pairs from a stream or a Dataset."""
    skills = {}
    protected = []
    for r in rows:
        if not isinstance(r, dict) or set(r) != {
            "skill",
            "role",
            "prompt",
            "answer",
            "group",
        }:
            raise ValueError("Supply exactly skill, role, prompt, answer, group")
        key, part = r["skill"], r["role"]
        if part == "protected" and key is None:
            records = protected
        else:
            if (
                not _name(key)
                or key not in verifiers
                or part not in ("teach", "practice", "dev", "test")
            ):
                raise ValueError("Unknown skill or role")
            if key not in skills:
                if len(skills) >= 64:
                    raise ValueError("Too many skills")
                skills[key] = dict(
                    name=key,
                    verifier=verifiers[key],
                    teach=[],
                    practice=[],
                    dev=[],
                    test=[],
                )
            records = skills[key][part]
        if len(records) >= 8192:
            raise ValueError("Split row limit exceeded")
        records.append({k: r[k] for k in ("group", "prompt", "answer")})
    if set(skills) != set(verifiers):
        raise ValueError("Missing requested skill")
    return dict(
        schema="origami.job/1",
        settings=settings or {},
        skills=list(skills.values()),
        protected=protected,
    )


def check_file(folder, arm):
    if not re.fullmatch("[a-f0-9]{64}", arm["binding"]):
        raise ValueError("Invalid adapter id")
    f = folder / (arm["binding"] + ".safetensors")
    h = hashlib.sha256()
    if f.is_symlink() or f.stat().st_size > 2**31:
        raise ValueError("Invalid branch")
    with f.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    if arm["sha256"] != h.hexdigest():
        raise ValueError("Changed branch")
    return f


def replay(job, root, j, d):
    """Re-evaluate development curves, choices, held-out eligibility and forced harm."""
    cfg = job.settings
    if sorted(job.verifiers) != j["binding"]["custom"] or len(d["protected"]) != len(
        job.spec["protected"]
    ):
        raise ValueError("Different verifier set or protection scope")
    truth = [r["answer"].strip() for r in job.spec["protected"]]
    good = [a == y for a, y in zip(d["protected"], truth)]
    if sum(good) != d["protected_correct"]:
        raise ValueError("Protected baseline changed")
    approved = {}
    prior = {}
    history = list(j.get("previous", []))
    for s, event, row in zip(job.spec["skills"], j["events"], d["skills"], strict=True):
        name = s["name"]
        custom = job.verifiers.get(name)
        if event["name"] != s["name"] or set(row["arms"]) != (
            set(event["arms"])
            if cfg["mode"] in ("study", "benchmark")
            else {"preserve", event["selected"]}
        ):
            raise ValueError("Missing arm")
        if name != event["name"] or history_choice(history) != (
            event["history_choice"],
            event["estimates"],
        ):
            raise ValueError("Prior decision cannot be reproduced")
        if "review_budget" in cfg:
            from .continual import verify_event

            verify_event(s, event, history, cfg, custom)
        history.append(event)
        for k, arm in event["arms"].items():
            dev = arm["dev"]
            if assess(s, s["dev"], dev["outputs"], custom) != dev:
                raise ValueError("Development score changed")
            if k not in FROZEN:
                check_file(root / "branches", arm)
                pilot = arm.get("forecast") if "review_budget" in cfg else None
                rounds = cfg["rounds"] - int(bool(pilot))
                charged = pilot["work"]["updates"] if pilot else 0
                if (
                    len(arm["rounds"]) != rounds
                    or arm["work"]["updates"] != cfg["steps"] * rounds + charged
                ):
                    raise ValueError("Incomplete round budget")
                previous = None
                for t in arm["rounds"]:
                    for field in ("proposed", "kept"):
                        x = t[field]
                        if assess(s, s["dev"], x["outputs"], custom) != x:
                            raise ValueError("Round score changed")
                    if t["promoted"]:
                        if (
                            t["proposed"] != t["kept"]
                            or t["relative_norm"] > cfg["max_norm"]
                        ):
                            raise ValueError("Bad round promotion")
                    elif previous and previous != t["kept"]:
                        raise ValueError("Bad round rollback")
                    previous = t["kept"]
                if dev != previous:
                    raise ValueError("Wrong retained development score")
                for step in arm["rounds"]:
                    if k in ("recursive", "contrast", "warm") or "review_budget" in cfg:
                        for i, text in step["new"]:
                            if (
                                step["review"]["attempts"][i] != text
                                or not assess(s, [s["practice"][i]], [text], custom)[
                                    "correct"
                                ]
                            ):
                                raise ValueError("Unverified practice row")
        arms = event["arms"]
        # JSON objects are serialized in sorted order. The order at selection is explicit.
        order = event.get("order", [*FROZEN, *EXPERTS, "static", "warm"])
        valid = [k for k in order if k in arms and _eligible(arms[k]["dev"], cfg)]
        selected = max(["preserve", *valid], key=lambda k: value(arms[k]["dev"]))
        if "review_budget" in cfg:
            selected = event["decisions"]["full"]["choice"]
        if selected != row["selected"]:
            raise ValueError("Different development winner")
        a = row["arms"][selected]
        b = row["arms"]["preserve"]
        losses = sum(
            ok and x != y
            for ok, x, y in zip(good, row["forced_protected"], truth, strict=True)
        )
        if row["forced_lost"] != losses or set(row["prior"]) != set(prior):
            raise ValueError("Unreproducible protection audit")
        for key, (earlier, original) in prior.items():
            saved = row["prior"][key]
            forced = assess(
                earlier, earlier["test"], saved["outputs"], job.verifiers.get(key)
            )
            lost = sum(x and not y for x, y in zip(original["flags"], forced["flags"]))
            if (saved["before"], saved["forced"], saved["lost"]) != (
                original["correct"],
                forced["correct"],
                lost,
            ):
                raise ValueError("Changed stress score")
        ok = (
            _eligible(a, cfg)
            and a["correct"] > b["correct"]
            and a["both"] >= b["both"]
            and any(good)
            and all(k in approved for k in s.get("depends", []))
        )
        limit = cfg["max_forced_loss"]
        if (
            limit is not None
            and losses + sum(r["lost"] for r in row["prior"].values()) > limit
        ):
            ok = False
        if "review_budget" in cfg:
            from .continual import harm

            ok = (
                ok
                and harm(s, a) <= cfg["max_harm"]
                and sum(x and not y for x, y in zip(b["flags"], a["flags"]))
                <= cfg["max_lost"]
            )
        if "incumbent" in s:
            from .continual import compare_incumbent

            extra = compare_incumbent(s, a, cfg, custom)
            if any(row[k] != v for k, v in extra.items()):
                raise ValueError("Changed incumbent")
            ok = ok and extra["beats_incumbent"]
        if ok:
            approved[name] = selected
            prior[name] = (s, a)
        if bool(row["reasons"]) == ok or row["accepted"] != ok:
            raise ValueError("Release gates disagree")
    if approved != d["released"] or d["status"] != (
        "accepted" if approved else "blocked"
    ):
        raise ValueError("Invalid released set")


def check_prompts(prompts):
    if (
        not isinstance(prompts, (list, tuple))
        or not 1 <= len(prompts) <= 8192
        or not all(isinstance(q, str) and q.strip() for q in prompts)
    ):
        raise ValueError("Supply a nonempty list of prompts")


def package(job, out, dest):
    path = Path(dest)
    root = Path(out)
    with _writer(root):
        d = job.verify(root)
        j = _load(root / "journal.json")
        disabled = job.disabled(out)
        routes = {}
        curves = list(j.get("previous", []))
        for s, event in zip(job.spec["skills"], j["events"], strict=True):
            curves.append(
                dict(
                    arms={
                        k: dict(
                            rounds=[
                                dict(
                                    kept={
                                        q: r["kept"][q]
                                        for q in ("n", "correct", "both")
                                    }
                                )
                                for r in a["rounds"]
                            ]
                        )
                        for k, a in event["arms"].items()
                        if k in EXPERTS
                    },
                    transfer=None,
                )
            )
            name = s["name"]
            if name in disabled or name not in d["released"]:
                continue
            choice = event["selected"]
            limit = {"prompt": 4, "calibrate": 256}.get(choice, 0)
            config = dict(
                name=name, teach=s["teach"][:limit], depends=s.get("depends", [])
            )
            weights = {}
            if choice not in FROZEN:
                weights[choice] = {
                    k: event["arms"][choice][k] for k in ("binding", "sha256", "id")
                }
            routes[name] = dict(config=config, selected=choice, arms=weights)
        if not routes:
            raise ValueError("No enabled verified skills")
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        for r in routes.values():
            for arm in r["arms"].values():
                f = check_file(root / "branches", arm)
                shutil.copyfile(f, path / f.name)
                check_file(path, arm)
        if _load(root / "journal.json")["phase"] != "done":
            raise ValueError("Audit has not completed")
        _commit(
            path / "bundle.json",
            dict(
                schema="origami.bundle/1",
                binding=d["binding"],
                settings=job.settings,
                routes=routes,
                decision=_key(d),
                curves=curves,
            ),
        )
        return list(routes)


def read_bundle(root):
    b = _load(root / "bundle.json")
    if b.get("schema") != "origami.bundle/1" or not b["routes"]:
        raise ValueError("Invalid serving bundle")
    for name, r in b["routes"].items():
        if (
            name != r["config"]["name"]
            or not _name(name)
            or not set(r["config"]["depends"]) <= set(b["routes"])
        ):
            raise ValueError("Invalid route")
        if r["selected"] not in (*FROZEN, *EXPERTS, "warm", "static", "full") or set(
            r["arms"]
        ) != ({r["selected"]} if r["selected"] not in FROZEN else set()):
            raise ValueError("Invalid method")
        for arm in r["arms"].values():
            check_file(root, arm)
    return b


@contextmanager
def load_bundle(model, directory, *additional):
    root = Path(directory)
    b = read_bundle(root)
    locations = {name: root for name in b["routes"]}
    for more in additional:
        part = read_bundle(Path(more))
        if any(
            b["binding"][k] != part["binding"][k] for k in ("base", "backend")
        ) or any(
            b["settings"][k] != part["settings"][k]
            for k in (
                "context",
                "depth",
                "rank",
                "stop",
                "tokens",
                "batch",
                "seed",
                "rounds",
                "steps",
                "lr",
            )
        ):
            raise ValueError("Incompatible route bundles")
        for name, r in part["routes"].items():
            if name in locations:
                raise ValueError("Duplicate route")
            locations[name] = Path(more)
            b["routes"][name] = r
    with _open(model, b["binding"]["backend"], b["settings"]) as net:
        if net.profile != b["binding"]["base"]:
            raise ValueError("Different model")

        def run(name, prompts):
            check_prompts(prompts)
            if name is None:
                from .episodes import generate

                return generate(net, prompts, original=True)
            if name not in b["routes"]:
                raise ValueError("No such enabled route")
            route = b["routes"][name]
            _mount(net, locations[name], route, route["selected"])
            return predict(
                net,
                route["config"],
                [dict(prompt=p) for p in prompts],
                route["selected"],
            )

        yield run
