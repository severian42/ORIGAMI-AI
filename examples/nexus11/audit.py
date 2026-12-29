"""Recompute the desk oracle from rendered text and replay every decision independently."""

import argparse, datetime as dt, hashlib, json, re, operator
from pathlib import Path
import numpy as np


def verdict(skill, p):
    nums = list(map(int, re.findall(r"\d+", p)))[1:]

    def grab(pat):
        return re.search(pat, p).group(1)

    if skill == "guard":
        return nums[0] == nums[1]
    if skill == "preference":
        return grab(r"override is (\w+)") == grab(r"Is (\w+) the applicable")
    if skill == "document":
        versions = {int(k): v for k, v in re.findall(r"Revision (\d+) shows (\w+)", p)}
        return versions[max(versions)] == grab(r"specify (\w+)")
    if skill == "tool":
        return grab(r"--mode (\w+)") == "apply"
    if skill == "code":
        div, zero, x = nums
        assert zero == 0
        return x // div * div != x
    if skill == "sql":
        qty, limit = nums
        return (operator.ge if ">=" in p else operator.gt)(qty, limit)
    if skill == "invoice":
        n, rate, delivery, total = nums
        return total - delivery == n * rate
    if skill == "schedule":
        t, u = [dt.datetime.strptime(x, "%H:%M") for x in re.findall(r"\d+:\d+", p)]
        return (u - t).total_seconds() >= 300
    if skill == "exception":
        through, day = nums
        active = (
            grab(r"temporarily use (\w+)") if day <= through else grab(r"channel (\w+)")
        )
        return active == grab(r"go to (\w+)")
    if skill == "composition":
        rooms = dict(re.findall(r"(\w+) goes to desk (\d+)", p))
        day = nums[-2]
        choice = (
            grab(r"Default (\w+)") if day > nums[0] else grab(r"Override with (\w+)")
        )
        return int(rooms[choice]) == nums[-1]
    if skill == "dispatch":
        tickets = dict(re.findall(r"Ticket (\d+): (\w+)", p))
        return (tickets[str(nums[-1])] == "signed") == ("ready for release" in p)
    if skill == "transfer":
        rooms = dict(re.findall(r"(\w+) is room (\d+)", p))
        amendments = {
            int(k): v for k, v in re.findall(r"Amendment (\d+) assigns (\w+)", p)
        }
        return int(rooms[amendments[max(amendments)]]) == nums[-1]
    raise ValueError(skill)


def main(root, out, clinc):
    inputs = json.loads((root / "inputs.lock").read_text())
    assert hashlib.sha256(clinc.read_bytes()).hexdigest() == inputs[clinc.name]
    labels = dict(json.loads(clinc.read_text())["test"])
    target = ["book_flight", "schedule_meeting", "order", "schedule_maintenance"]
    train, test = [
        json.loads((root / f"{k}.json").read_text()) for k in ("training", "test")
    ]

    def oracle(g, p):
        if g["skill"].startswith("intent"):
            request = p.split("Customer request: ")[1].split("\nDoes the user")[0]
            return labels[request] == target[int(g["skill"][-1])]
        return verdict(g["skill"], p)

    for g in train + test:
        for c in g["cases"]:
            assert oracle(g, c["prompt"]) == (c["answer"] == "yes"), g["group"]
    with np.load(out / "features.npz", allow_pickle=False) as h:
        table = dict(zip(h["keys"], zip(h["x"], h["s"]), strict=True))

    def unpack(groups):
        cases = [c for g in groups for c in g["cases"]]
        x, z = [
            np.stack(a).astype("d")
            for a in zip(
                *(
                    table[hashlib.sha256(c["prompt"].encode()).hexdigest()]
                    for c in cases
                )
            )
        ]
        return (
            x / np.linalg.norm(x, axis=1, keepdims=True),
            z[:, 1] - z[:, 0],
            np.array([1 if c["answer"] == "yes" else -1 for c in cases]),
        )

    x, base, y = unpack(test)
    shield, b, sign = unpack([g for g in train if g["role"] in ("check", "protect")])
    skills = np.repeat(
        [g["skill"] for g in train if g["role"] in ("check", "protect")], 2
    )
    weights = np.load(out / "fit/states.npy", allow_pickle=False)
    logs = json.loads((out / "fit/decisions.json").read_text())
    stats = json.loads((out / "result.json").read_text())["arms"]
    names = list(dict.fromkeys(g["skill"] for g in test))
    with np.load(out / "predictions.npz", allow_pickle=False) as archive:
        for m, name in enumerate(
            ("adaptive", "fixed", "fresh", "reset", "plain", "full", "restart")
        ):
            w = weights[:, :, m, :]
            z = base + np.einsum("bd,ijd->ijb", x, w, optimize=True)
            np.testing.assert_allclose(z, archive[name], atol=1e-9)
            total = 0
            losses = 0
            for i in range(20):
                seen = ["guard"]
                for j in range(10):
                    row = logs[10 * i + j]
                    k = row["skill"]
                    old = np.isin(skills, seen if name != "fresh" else ["guard"])
                    before = (
                        np.zeros_like(w[0, 0])
                        if j == 0 or name == "fresh"
                        else weights[i, j - 1, 0 if name == "restart" else m]
                    )
                    if row["logs"][name]["decision"] == "consolidate":
                        check = lambda u: (shield @ u + b) * sign > 0
                        hit, prev = check(w[i, j]), check(before)
                        assert not (prev & ~hit & old).any()
                        new = skills == k
                        assert hit[new].sum() >= prev[new].sum()
                        assert (
                            hit[new].reshape(-1, 2).all(1).sum()
                            > prev[new].reshape(-1, 2).all(1).sum()
                        )
                    else:
                        np.testing.assert_array_equal(w[i, j], before)
                    task = names.index(k) * 32
                    matches = z[i, j] * y > 0
                    total += int(matches[task : task + 32].reshape(-1, 2).all(1).sum())
                    if j:
                        for prev_skill in seen[1:]:
                            start = 32 * names.index(prev_skill)
                            losses += int(
                                ((z[i, j - 1] * y > 0) & ~matches)[
                                    start : start + 32
                                ].sum()
                            )
                    seen.append(k)
            assert (
                stats[name]["arrival_pairs"] == total
                and losses == stats[name]["old_transitions_lost"]
            )
    print(
        "All 1232 labels, 1400 decisions, margins, vetoes, arrival scores and regression counts checked."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    a = argparse.ArgumentParser()
    for k in ("root", "out", "clinc"):
        a.add_argument(k, type=Path)
    args = a.parse_args()
    main(args.root, args.out, args.clinc)
