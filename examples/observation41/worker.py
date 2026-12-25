"""Learner process. The harness sends only prices, policy, budget, and scalar or joint replies."""

import json, sys, time
import numpy as np
from origami.evolve import discover_observations
from origami.evolve.observations import _Access, _discover
from origami.evolve.system_models import _table, _execute, _separate, _Stop
from origami.evolve.identification import _draw

ABC = tuple("uvw")


def reset(w):
    return 1 + len(w) // 10


def send(x):
    print(json.dumps(x, allow_nan=False, separators=(",", ":")), flush=True)


def request(word, ports=None):
    send([word, ports])
    return json.loads(input())


def direct(amount, early):
    """Learn from the trusted task alone. Spend spare units on counterexamples."""
    start = time.perf_counter()
    m = _Access(ABC, (), (), None, request, 64, reset, amount)
    rng = np.random.default_rng(41)
    hold = (
        _draw(rng, 3, set(), 4, 12, 8)
        + _draw(rng, 3, set(), 16, 28, 8)
        + _draw(rng, 3, set(), 29, 64, 4)
        + _draw(rng, 3, set(), 64, 64, 4)
    )
    if len(set(hold)) != 24:
        raise ValueError("duplicate")
    reserve = sum(m.cost(w, None) for w in hold)
    m.cap -= reserve
    cache = {}

    def get(w):
        if w in hold:
            raise _Stop("audit overlap")
        if w not in cache:
            cache[w] = m.read(w, None)
        return cache[w]

    def price(w):
        return 0 if w in cache else m.cost(w, None)

    p = None
    reasons = []
    m.phase = "direct"
    try:
        suffixes = [()]
        while True:
            p = _table(3, suffixes, get, 20)
            conflict = next(
                (w for w, y in cache.items() if _execute(p, w)[0] != y), None
            )
            if conflict is None:
                probes = [(a,) * n for n in range(2, 9) for a in range(3)]
                probes += _draw(rng, 3, set(cache).union(hold), 4, 13, 256)
                start_count = len(cache)
                for w in probes:
                    if early and len(cache) - start_count >= 16:
                        break
                    if price(w) > m.cap - m.spent:
                        break
                    if w not in hold and _execute(p, w)[0] != get(w):
                        conflict = w
                        break
            if conflict is None:
                break
            suffixes.append(_separate(p, conflict, get, price, True))
        p["task"] = p["output"][:]
        m.phase = "audit"
        m.cap = amount
        labels = [m.read(w, None) for w in hold]
        if len(set(labels)) < 2 or any(
            _execute(p, w)[0] != y for w, y in zip(hold, labels)
        ):
            raise _Stop("task verification")
    except _Stop as ex:
        reasons.append(str(ex))
        p = None
    return dict(
        policy="early" if early else "direct",
        spent=m.spent,
        observations=m.log,
        model=p,
        seconds=time.perf_counter() - start,
        accepted=p is not None,
        reasons=reasons,
        target_calls=len(m.log),
    )


def run(cfg):
    policy = cfg["policy"]
    if policy in ("direct", "early"):
        return direct(cfg["budget"], policy == "early")
    kwargs = dict(seed=41, target=request, budget=cfg["budget"], cost=reset)
    ports = dict(zip("abcdefgh", cfg["fees"]))
    args = (ABC, ports, request)
    if policy in ("joint", "single", "pair", "offset"):
        model = discover_observations(
            *args, **kwargs, max_order={"single": 1, "pair": 2}.get(policy, 3)
        )
    else:
        model = _discover(*args, **kwargs, policy=policy)
    model.verify()
    return model.report


if __name__ == "__main__":
    for line in sys.stdin:
        send(run(json.loads(line)))
