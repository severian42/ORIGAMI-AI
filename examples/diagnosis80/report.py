"""Grade a frozen replay. Ground truth is used here and inside the live checker only."""

from evaluate import Path, sys, read, sha, save, evaluate, scope_gold, TAGS, np
from origami import DiagnosisPolicy


def load(out, tag):
    folder = out / tag
    if read(out / "lock.json")[tag] != sha(folder / "freeze.json"):
        raise ValueError("Selection changed")
    record = read(folder / "freeze.json")
    if sha(folder / "predictions.npz") != record["sha"]:
        raise ValueError("Predictions changed")
    with np.load(folder / "predictions.npz") as f:
        data = dict(f)
    pol = DiagnosisPolicy(**record["schema"])
    pol.load(folder / "adaptive.json", sha256=record["policies"]["adaptive"]["digest"])
    return record, data, pol


def score(root, out, tag):
    record, data, pol = load(out, tag)
    banking = tag.startswith("bank-")
    if banking:
        groups = data["gold"] = np.array(read(root / "bank/test.json"))
    else:
        data["gold"], groups = scope_gold(root / "panel", "new")
    n = len(groups)
    groups = np.unique(groups, return_inverse=True)[1]
    wins = {}
    stats = {}
    y = data["gold"]
    for k, r in data.items():
        if not k.startswith("pred_"):
            continue
        name = k[5:]
        hit, f, c = evaluate(data, r)
        wins[name] = hit & f
        trial = r[:, 0] >= 0
        repaired = int((f & hit).sum())
        uses = {
            p: int((f & (r[:, 1:] == j + 1).any(1)).sum())
            for j, p in enumerate(pol.probes)
        }
        if c.max() > 2 or int(c[f].sum()) != sum(uses.values()):
            raise ValueError("Path budget")
        bits = np.where(r[:, 1:] > 0, 1 << (r[:, 1:] - 1).clip(0), 0).sum(1)
        a = r[:, 0]
        for j, need in enumerate(record["schema"]["repairs"].values()):
            req = sum(1 << pol.probes.index(v) for v in need)
            if np.any((a == j) & (bits & req != req)):
                raise ValueError("Unobserved repair")
        info = dict(
            repaired=repaired,
            after=int((~f).sum() + repaired),
            rejected=int((f & trial & ~hit).sum()),
            deferred=int((f & ~trial).sum()),
            unsafe_losses=int((~f & trial & ~hit).sum()),
            slots=int(c[f].sum()),
            usage=uses,
            depth=np.bincount(c[f], minlength=3).tolist(),
        )
        if not banking:
            terminal = np.where(trial, data["need"][np.arange(n), a], 0)
            present = (data["obs"] > 0) @ (1 << np.arange(len(pol.probes)))
            info["pairs_after_failure"] = sum(
                int(b).bit_count() for b in ((bits & present) | terminal)[f]
            )
        stats[name] = info
    unit = groups.max() + 1
    samples = np.random.default_rng(8010).integers(unit, size=(10000, unit))
    denom = np.bincount(groups, weights=f)[samples].sum(1)
    for name, w in wins.items():
        gain = wins["adaptive"] & ~w
        loss = w & ~wins["adaptive"]
        delta = np.bincount(groups, weights=gain.astype(int) - loss)[samples].sum(1)
        stats[name].update(
            extra=int(gain.sum()),
            missed=int(loss.sum()),
            interval_pp=np.round(
                100 * np.quantile(delta[denom > 0] / denom[denom > 0], [0.025, 0.975]),
                3,
            ).tolist(),
        )
    ok = data["choices"] == y[:, None]
    result = dict(
        items=n,
        units=int(unit),
        before=int((~f).sum()),
        failures=int(f.sum()),
        any_repair=int((f & ok.any(1)).sum()),
        rival=record["rival"],
        arms=stats,
    )
    if banking:
        result["four_sources"] = int((f & (data["full"] == y)).sum())

    # Cases with identical allowed context whose successful action sets are disjoint.
    def conflicts(state):
        buckets = {}
        for i in np.flatnonzero(f & ok.any(1)):
            mask = int(ok[i] @ (1 << np.arange(ok.shape[1])))
            b = buckets.setdefault(state(i), {})
            if mask not in b:
                b[mask] = int(i)
        return [
            [i, j]
            for b in buckets.values()
            for (a, i) in b.items()
            for (d, j) in b.items()
            if i < j and a & d == 0
        ]

    ctx = lambda i: data["context"][i]
    narrow = conflicts(ctx)
    full = conflicts(lambda i: (ctx(i), *data["obs"][i]))
    result["witness"] = dict(
        contexts=len(narrow), full=len(full), examples=narrow[:3], unresolved=full[:3]
    )
    return result


if __name__ == "__main__":
    root, out, dest = map(Path, sys.argv[1:])
    results = {tag: score(root, out, tag) for tag in TAGS}
    save(dest, results)
    for tag, r in results.items():
        print(
            tag,
            r["before"],
            r["failures"],
            r["any_repair"],
            r.get("four_sources"),
            r["witness"]["full"],
        )
        print(
            {
                k: (
                    a["repaired"],
                    a["slots"],
                    a.get("pairs_after_failure", a["usage"].get("intent")),
                )
                for k, a in r["arms"].items()
            }
        )
        print(
            "vs rival",
            r["rival"],
            r["arms"][r["rival"]]["interval_pp"],
            "vs zero",
            r["arms"]["zero"]["interval_pp"],
        )
