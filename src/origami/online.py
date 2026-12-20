"""Windowed 4-source research controller. Forecasts before training, no test access."""

from itertools import combinations
import time
import numpy as np
from .core import apportion, allocations

BALANCED = [2] * 4
DESIGN = [[1 + 4 * (j == i) for j in range(4)] for i in range(4)]
DESIGN += [[1 + 2 * (j in ij) for j in range(4)] for ij in combinations(range(4), 2)]
ACTIONS = np.array([[1 + n for n in a] for a in allocations(4, 4)])
POLICIES = (
    "balanced",
    "proportional",
    "static",
    "random",
    "weak",
    "generic",
    "additive",
    "pair",
    "shuffle",
    "explore",
    "blind",
    "replay",
)


def utility(x):
    return 0.75 * x.mean(axis=-1) + 0.25 * x.min(axis=-1)


def features(a, pair):
    z = np.asarray(a, dtype=float) / 4 - 0.5
    columns = [np.ones(len(z)), *z[:, :3].T]
    if pair:
        columns.extend(4 * z[:, i] * z[:, j] for i, j in combinations(range(4), 2))
    return np.column_stack(columns)


def plan(session, policy, current, static=None):
    hist = session.history
    n = len(hist)
    if policy not in POLICIES or len(session.task.sizes) != 4:
        raise ValueError("Use a supported policy and four training sources")
    rng = np.random.default_rng([session.seed, 717, n])
    order = np.random.default_rng([session.seed, 708, n // 11]).permutation(11)
    explore = (DESIGN + [BALANCED])[order[n % 11]]
    if policy in ("static", "replay"):
        action = static
    elif policy == "proportional":
        action = apportion(session.task.sizes, 8)
    elif policy == "balanced":
        action = BALANCED
    elif policy == "random":
        action = ACTIONS[rng.integers(len(ACTIONS))]
    elif policy == "explore" or n < 11 or n % 5 == 0:
        action = explore
    else:
        action = None
    if n == 0:
        return dict(counts=list(map(int, action)), forecasts={}, rank=0)
    a = np.array([h["counts"] for h in hist])
    y = np.array([h["gain"] for h in hist])
    states = np.array([h["before"] for h in hist])
    if policy == "shuffle":
        y = np.array(
            [
                np.random.default_rng([session.seed, 84, i]).permutation(v)
                for i, v in enumerate(y)
            ]
        )
    if policy == "blind":
        a = a[np.random.default_rng([session.seed, 90, n]).permutation(n)]
    design = features(a, True)
    rank = int(np.linalg.matrix_rank(design))
    condition = float(np.linalg.cond(design)) if rank == 10 else None
    decay = 0.92 ** np.arange(n - 1, -1, -1)

    def predict(pair, targets):
        f = features(a, pair)
        # Smooth common progress and current capability level alongside the actions.
        context = np.column_stack([1 / (1 + np.arange(n)), states - states[0]])
        x = np.column_stack([f, context])
        penalty = np.full(x.shape[1], 0.45)
        penalty[0] = 0.01
        coef = np.linalg.solve(
            (x.T * decay) @ x + np.diag(penalty), (x.T * decay) @ targets
        )
        return (
            features(ACTIONS, pair) @ coef[: f.shape[1]]
            + np.r_[1 / (1 + n), current - states[0]] @ coef[f.shape[1] :]
        )

    add = predict(False, y)
    pair = predict(True, y) if rank == 10 and condition < 100 else add
    scalar = predict(rank == 10 and condition < 100, utility(y))
    b = np.flatnonzero((ACTIONS == BALANCED).all(axis=1))[0]
    if action is None:
        pred = add if policy == "additive" else pair
        if policy == "generic":
            scores = scalar
        elif policy == "weak":
            scores = add[:, np.argmax(current)]
        else:
            scores = utility(states[0] - current + pred)
        # Penalize distance from the reference, especially with little evidence.
        scores = scores - 0.12 * np.std(scores) * np.linalg.norm(
            ACTIONS - BALANCED, axis=1
        )
        action = ACTIONS[scores.argmax()]
    action = list(map(int, action))
    matches = np.flatnonzero((ACTIONS == action).all(axis=1))
    forecasts = {}
    if len(matches):
        i = matches[0]
        forecasts = dict(
            additive=add[i].tolist(),
            pair=pair[i].tolist(),
            progress=np.average(y, axis=0, weights=decay).tolist(),
        )
    # Geometry of fitted responses to four single-source boosts.
    rows = [np.flatnonzero((ACTIONS == a0).all(axis=1))[0] for a0 in DESIGN[:4]]
    effects = pair[rows] - pair[b]
    d = np.sqrt(np.mean((effects[:, None] - effects[None, :]) ** 2, axis=-1))
    return dict(
        counts=action,
        forecasts=forecasts,
        rank=rank,
        condition=condition,
        distances=d.tolist(),
        effects=effects.tolist(),
        pair_active=pair is not add,
    )


def advance(session, policy, steps=3, static=None, record=None):
    start = time.perf_counter()
    if session.history:
        if (
            session.history[-1]["policy"] != policy
            or session.history[-1]["steps"] != steps
        ):
            raise ValueError("Policy and window length must match the checkpoint")
        before = session.history[-1]["after"]
    else:
        before = session.measure()
    metric = "label" if session.language else "loss"
    state = np.array(before[metric])
    t = time.perf_counter()
    plan0 = plan(session, policy, state, static)
    decision_s = time.perf_counter() - t
    if record:
        record(dict(event="prediction", step=session.step, **plan0))
    work = session.window(plan0["counts"], steps)
    after = session.measure()
    row = dict(
        **work,
        policy=policy,
        steps=steps,
        before=state.tolist(),
        after=after,
        gain=(state - after[metric]).tolist(),
        plan=plan0,
        decision_s=decision_s,
        seconds=time.perf_counter() - start
    )
    if not session.history:
        row["initial"] = before
    session.history.append(row)
    if record:
        record(dict(event="outcome", **row))
    return row
