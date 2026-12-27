"""Local validation of two separate mechanisms. No arithmetic in the adapter."""

import itertools, json, sys, time
from pathlib import Path
import numpy as np
from origami import InvariantConsolidator, RelationalTransport

DEVELOP = [
    "Math: {} # {} = ",
    "What is {} # {}?\nAnswer: ",
    "The result of {} # {} is ",
    "Cost: {} # {} = ",
]
TEST = [
    "Invoice: {} # {} = ",
    "Compute {} # {}.\nAnswer: ",
    "{} # {} equals ",
    "Problem: {} # {}\nSolution: ",
]
LATE = [
    "The two numbers are {} and {}. Their sum is ",
    "The two numbers are {} and {}. Their product is ",
]
WORDS = [
    "The two flags are{} and{}. The first flag is",
    "The two flags are{} and{}. The second flag is",
]
THREE = ["Total: {} + {} + {} = ", "What is {} + {} + {}?\nAnswer: "]
ARMS = (
    "internal",
    "text",
    "one",
    "blank",
    "reverse",
    "narrow",
    "fixed",
    "random",
    "late",
)
clock = time.perf_counter


def dump(dest, item):
    with dest.open("x") as f:
        json.dump(item, f, allow_nan=False)


def system(r, arm, words=False):
    params = dict(codes=(" red", " blue"), blank=" gray") if words else {}
    sites = {
        "one": (2,),
        "late": (len(r._layer.m.layers) - 2, len(r._layer.m.layers) - 1),
    }.get(arm, (1, 2))
    port = RelationalTransport(
        r, **params, sites=sites, cap=0.25 if arm == "narrow" else 0.5
    )
    t = clock()
    contexts = (
        ("Value:", "Input:", "Score:", "ID:", "Number:", "Amount:") if words else None
    )
    report = port.fit(contexts) if words else port.fit()
    if arm == "random":
        rng = np.random.default_rng(6909)
        for j, v in port._steps.items():
            port._steps[j] = v[:, rng.permutation(v.shape[1])]
    if arm == "fixed":
        # Blind use of the raw second-layer contrast at the same two write norms.
        raw = RelationalTransport(r, **params, sites=(2,), cap=0.5)
        if words:
            raw.fit(contexts)
        else:
            raw.fit()
        norms = lambda v: np.linalg.norm(v, axis=1, keepdims=True)
        port._steps[2] = (
            raw._steps[2]
            * norms(port._steps[2])
            / np.maximum(norms(raw._steps[2]), 1e-10)
        )
    report["seconds"] = clock() - t
    report["sizes"] = {
        k: np.linalg.norm(v, axis=1).tolist() for k, v in port._steps.items()
    }
    return port, report


def read(port, rows, arm):
    route = arm if arm in ("text", "blank", "reverse") else "internal"
    return port._read(rows, route)


def census(r, dev):
    # Conditional mapping, freshly executed by each model on every input combination.
    main = DEVELOP if dev else TEST
    groups = {"main": [form.replace("#", op) for form in main for op in "+*"]}
    if not dev:
        groups.update(late=LATE, words=WORDS, three=THREE)
    output = {}
    for family, templates in groups.items():
        output[family] = {}
        for arm in ARMS:
            port, fit = system(r, arm, family == "words")
            facts = list(itertools.product("AB", repeat=templates[0].count("{}")))
            rows = [(q, p) for q in templates for p in facts]
            t = clock()
            info, h = read(port, rows, arm)
            info.update(seconds=clock() - t, fit=fit)
            if arm == "internal":
                # Model reads one statement at a time when deployed.
                singles = [read(port, [row], arm)[0]["answers"][0] for row in rows]
                info["single"] = singles
            if arm == "text":
                reference = h.copy()
            if arm == "internal":
                internal = h.copy()
            if len(facts) == 4:
                z = h.astype(float).reshape(-1, 4, h.shape[-1])
                info["interaction"] = (
                    np.linalg.norm(z[:, 0] - z[:, 1] - z[:, 2] + z[:, 3], axis=-1)
                    / np.linalg.norm(z, axis=-1).mean(1)
                ).tolist()
            output[family][arm] = info
        unit = lambda h: h / np.maximum(1e-9, np.linalg.norm(h, axis=-1, keepdims=True))
        output[family]["internal"]["text_cosine"] = (
            (unit(internal) * unit(reference)).sum(1).tolist()
        )
    return output


def flatten(groups):
    return [t for g in groups for p in g for t in p]


def teach(r, lessons):
    book = {
        t: "AB"[i]
        for g in lessons
        for p in g["pairs"] + g["checks"]
        for i, t in enumerate(p)
    }

    def verify(t, a):
        return book[t] == a

    return [r.teach(g["pairs"], checks=g["checks"], verify=verify) for g in lessons]


def solve_reference(r, lessons, audit, ridge):
    # Conventional classifier. All teaching rows, no check labels or veto.
    x = []
    for g in lessons:
        texts = flatten([g["pairs"]])
        x.append(r._layer.capture(r._r._tokens(texts)).x)
    x = np.vstack(x)
    alpha = np.linalg.solve(
        x @ x.T + ridge * np.eye(len(x)), np.tile([1.0, -1.0], len(x) // 2)
    )
    w = x.T @ alpha
    return (r._layer.capture(r._r._tokens(flatten(audit))).x @ w).tolist()


def process(model, name, root, out, dev, backend):
    start = clock()
    ridge = 0.08 if name == "qwen" else 0.35
    with InvariantConsolidator(model, backend=backend, anchor="pin", ridge=ridge) as r:
        init = clock() - start
        t = clock()
        # Local logit and activation positive controls before opening course files.
        port, fit = system(r, "internal")
        tokens = [r._r._net.tok.encode(v, add_special_tokens=False) for v in "013"]
        if any(len(t) != 1 for t in tokens):
            raise ValueError("Need a one-token numeral")
        reference = [("Math: {} + {} = ", ("A", "B"))]
        stable = port.read(reference, mode="blank")
        base, latent = read(port, reference, "internal")
        if base["answers"] != ["4"] or stable != port.read(reference, mode="blank"):
            raise RuntimeError("Positive control or restoration failure")
        assert port.compose(reference[0][0], ["One", "Two"])["action"] == "abstain"
        warmed = clock() - t
        census_rows = census(r, dev)
        dump(
            out / (name + "-routes.json"),
            dict(load=init, warm=warmed, routes=census_rows),
        )
        engines = {arm: system(r, arm)[0] for arm in ARMS}
        for family, i in itertools.product(
            ("bank", "clinc"), [0] if dev else range(1, 5)
        ):
            group = family + str(i)
            for order in [1, -1]:
                key = f"{name}-{group}-{order}"
                assert r.version == 0
                lessons = json.loads((root / (group + ".json")).read_text())[::order]
                t = clock()
                history = teach(r, lessons)
                train_time = clock() - t
                # Disjoint audit opened after the last update.
                audit = json.loads((root / (group + "-audit.json")).read_text())[
                    ::order
                ]
                seen = set(r._history[-1]["seen"])
                qs = flatten(audit)
                start = clock()
                tape = r._layer.capture(r._r._tokens(qs, seen))
                scores = []
                controls = []
                for v in range(5):
                    amp = np.clip(tape.x @ r._weights(v), -1, 1)
                    scores.append(r._layer.read(tape, amp)[0].tolist())
                    controls.append(amp.tolist())
                audit_time = clock() - start
                start = clock()
                direct = solve_reference(r, lessons, audit, ridge)
                direct_time = clock() - start
                start = clock()
                retrieved = r.predict(qs, trace=True)
                source_time = clock() - start
                if scores[-1] != retrieved["margins"] or None in retrieved["answers"]:
                    raise RuntimeError("Inconsistent or tied source")
                inputs = np.array(retrieved["answers"]).reshape(4, 8, 2)
                # Every new lesson is composed with its predecessor in a full 2x2 crossing.
                rows = []
                for stage, k, a, b in itertools.product(
                    range(1, 4), range(8), range(2), range(2)
                ):
                    template = (DEVELOP if dev else TEST)[k % 4]
                    operands = [str(inputs[stage - 1, k, a]), str(inputs[stage, k, b])]
                    rows.extend([(template.replace("#", op), operands) for op in "+*"])
                native = {}
                cycle = list(ARMS)
                offset = (i * 2 + order) % len(cycle)
                for arm in cycle[offset:] + cycle[:offset]:
                    start = clock()
                    traces = [
                        read(engines[arm], rows[j : j + 32], arm)[0]
                        for j in range(0, len(rows), 32)
                    ]
                    native[arm] = dict(seconds=clock() - start, traces=traces)
                if stable != port.read(reference, mode="blank"):
                    raise RuntimeError("Base changed")
                if (
                    i == 1
                    and order == 1
                    and any(h["action"] == "learn" for h in history)
                ):
                    r.save_receiver(out / (key + ".safetensors"))
                while r.version:
                    r.rollback()
                dump(
                    out / (key + ".json"),
                    dict(
                        group=group,
                        order=order,
                        fit=train_time,
                        history=history,
                        audit=audit_time,
                        direct_time=direct_time,
                        direct=direct,
                        source_time=source_time,
                        scores=scores,
                        controls=controls,
                        native=native,
                    ),
                )
                print(
                    key,
                    round(train_time, 3),
                    round(source_time, 3),
                    sum(h["action"] == "learn" for h in history),
                    flush=True,
                )


if __name__ == "__main__":
    _, phase, folder, output, qwen, smol, *extra = sys.argv
    if phase not in ("dev", "test") or not __debug__:
        raise ValueError("Choose dev or test and keep assertions enabled")
    out = Path(output)
    out.mkdir(exist_ok=False)
    for tag, model in [("qwen", qwen), ("smol", smol)]:
        process(
            model, tag, Path(folder), out, phase == "dev", extra[0] if extra else "mlx"
        )
