"""Separate NumPy reconstruction. No inference runtime, model or tokenizer calls."""

import numpy as np


def require(test, message):
    if not test:
        raise ValueError(message)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def centered(v):
    return v - v.mean(axis=-1, keepdims=True)


def derive(H, blank):
    # Independent thin SVD rather than the production Gram linear solve.
    residuals = []
    lengths = []
    fractions = []
    for h, n in zip(H.transpose(1, 0, 2), blank.transpose(1, 0, 2)):
        x = unit(h)
        a = x[0]

        def tangent(v):
            return v - np.outer(v @ a, a)

        d = tangent(x[0] - x).mean(axis=0)
        null = unit(n)
        B = tangent(null - null.mean(0))
        _, s, V = np.linalg.svd(B, full_matrices=False)
        ridge = max(1e-9, 0.02 * np.sum(s * s))
        r = d - ((V @ d) * (s * s / (s * s + ridge))) @ V
        residuals.append(r)
        lengths.append(np.linalg.norm(r))
        fractions.append(lengths[-1] / max(1e-8, np.linalg.norm(d)))
    score = (
        np.minimum(1, np.array(lengths) / 0.025)
        * fractions
        * np.array([0.55, 0.775, 1.0])
    )
    idx = int(np.argmax(score))
    delta = unit(residuals[idx]) * min(0.16, 1.5 * lengths[idx])
    return idx, delta, lengths, fractions


def verify(m, A):
    def close(actual, expected, msg, tol=2e-6):
        x, y = np.asarray(actual), np.asarray(expected)
        require(x.shape == y.shape and np.allclose(x, y, atol=tol, rtol=0), msg)

    def exact(x, y, msg):
        require(np.array_equal(x, y), msg)

    calls = m["calls"]
    info = m["info"]
    r = m["result"]
    t = r["trace"]
    opts = m["options"]
    k = len(opts)
    i = 2 * k
    require(
        2 <= k <= 4
        and opts == t["candidates"]
        and bool(m.get("draft_calls")) == t["proposed"],
        "candidate set",
    )
    require(
        m["before"] == m["after"] and m["before"][0] > 0, "changed parameter digest"
    )
    require(all(np.isfinite(A[n]).all() for n in A), "non-finite capture")
    D = info["depth"]
    layers = [D // 4, D // 2, 3 * D // 4]
    require(list(info["layers"]) == layers and t["depths"] == layers, "sites")
    require(len(calls) in (i + 2, i + 4) and 4 <= D <= 2048, "call coverage")
    expected = {"native", "untapped_after", f"delta{i}"}
    expected.update(f"z{n}" for n in range(len(calls)))
    expected.update(f"h{n}" for n in range(i + 1))
    expected.update(
        f"{op}_{kind}"
        for op in ("clean", "edit", "reverse")
        for kind in ("before", "after", "logits", "path")
    )
    require(set(A) == expected, "unexpected or missing state tensor")
    width = info["width"]
    vocab = len(A["z0"])
    require(
        type(m["review"]) is bool and t["receiver_depth"] == D, "review flag or depth"
    )
    require(
        type(width) is int and 0 < width <= 65536 and 0 < vocab <= 2000000,
        "layer or vocabulary size",
    )
    require(
        A["native"].shape == (vocab,) and A["reverse_logits"].shape == (vocab,),
        "reference shape",
    )
    require(A["reverse_path"].shape == (D, width), "opposite direction path")
    for j, c in enumerate(calls):
        require(A[f"z{j}"].shape == (vocab,), "vocabulary")
        if j <= i:
            require(A[f"h{j}"].shape == (4, width), "site shape")
        require(
            c["ids"] and all(type(n) is int and n >= 0 for n in c["ids"]), "input IDs"
        )
        require(c["depths"] == (layers + [D] if j <= i else []), "observations")
        if j != i:
            require(c["site"] is None, "unexpected edit")
    for j in [i, i + 1]:
        require(calls[0]["ids"] == calls[j]["ids"], "token mismatch")
    idx, v, mag, ret = derive(
        *(
            np.array([A[f"h{j}"][:3] for j in range(a, a + k)], dtype=float)
            for a in (0, k)
        )
    )
    close(mag, t["profile"], "magnitude")
    require(all(type(v) is int for v in m["labels"]), "invalid labels")
    close(ret, t["retained"], "retained")
    site = layers[idx]
    require(site == calls[i]["site"] == t["layer"] and t["edited"], "site")
    delta = A[f"delta{i}"].astype(float)
    close(delta, v, "SVD direction")
    require(np.linalg.norm(delta - v) < 2e-6, "direction L2 error")
    g = np.linalg.norm(delta)
    close(g, t["strength"], "gain")
    require(0 < g <= 0.1600001, "strength")
    z = A["z0"]
    ze = A[f"z{i}"]
    for key in ["clean_logits", "untapped_after", f"z{i+1}"]:
        exact(A[key], z, key)
    exact(A["edit_logits"], ze, "instrumented replay")
    require(
        t["restored"] and not np.array_equal(z, ze), "restoration or no output effect"
    )
    require(
        A["clean_before"].ndim == 2
        and 1 <= len(A["clean_before"]) <= len(calls[0]["ids"]),
        "boundary size",
    )
    exact(A["clean_before"], A["clean_after"], "identity")
    exact(A["clean_before"], A["edit_before"], "pre-edit changed")
    exact(A["clean_before"], A["reverse_before"], "reverse pre-edit changed")
    for run, j in [("clean", 0), ("edit", i)]:
        path = A[run + "_path"]
        require(path.shape == (D, info["width"]), "shape")
        exact(path[np.array(layers + [D]) - 1], A[f"h{j}"], "path mismatch")
    exact(A["clean_path"][site - 1], A["clean_before"][-1], "clean boundary")
    require(
        A["edit_before"].ndim == 2 and A["edit_before"].shape[1] == width,
        "boundary shape",
    )
    x = A["edit_before"][-1].astype(float)
    require(abs(float(unit(x) @ unit(v))) < 1e-6, "non-tangent")
    error = 0.0
    for tag, sign in [("edit", 1), ("reverse", -1)]:
        exact(A[tag + "_path"][:site], A["clean_path"][:site], "upstream change")
        exact(A[tag + "_before"][:-1], A[tag + "_after"][:-1], "changed prefix")
        exact(A[tag + "_before"][-1], A[tag + "_path"][site - 1], "site capture")
        actual = A[tag + "_after"][-1].astype(float)
        expected = unit(unit(x) + sign * v) * np.linalg.norm(x)
        error = max(error, np.linalg.norm(actual - expected) / np.linalg.norm(x))
    require(
        error < (0.00001 if info["dtype"] == "torch.float32" else 0.005), "edit formula"
    )
    y = A["edit_after"][-1].astype(float)
    require(np.linalg.norm(y - x) > 0, "no actual change")
    movement = np.linalg.norm(
        unit(A["edit_path"].astype(float)) - unit(A["clean_path"].astype(float)), axis=1
    )
    close(movement[np.array(layers + [D]) - 1], t["drift"], "drift")
    require(movement[-1] > 0, "no downstream effect")
    ids = m["labels"]
    require(len(set(ids)) == k and all(0 <= a < len(z) for a in ids), "label ids")

    def scores(offset):
        return centered(
            np.stack(
                [np.roll(A[f"z{offset+j}"][ids].astype(float), j) for j in range(k)]
            )
        )

    S = scores(0)
    N = scores(k)
    close(S.mean(0), t["balanced"], "order mean")
    cal = S.mean(0) - 0.35 * N.mean(0)
    effect = centered((ze[ids].astype(float) - z[ids]))
    vote = cal + 0.4 * effect / max(1.0, float(np.ptp(effect)))
    for v0, key in [
        (S, "scores"),
        (N, "null_scores"),
        (cal, "calibrated"),
        (effect, "effect"),
        (vote, "final_scores"),
    ]:
        close(v0, t[key], key)
    base = int(np.argmax(S[0]))
    win = int(np.argmax(vote))
    require(
        t["base"] == base
        and t["winner"] == win
        and r["draft"] == opts[0 if t["proposed"] else base]
        and t["edited_choice"] == np.argmax(ze[ids]),
        "choices",
    )
    tie = np.diff(np.sort(vote)[-2:])[0] < 1e-7
    first = 0 if t["proposed"] else base
    review = m["review"] and win != first and not tie
    require(
        len(calls) == i + 2 + 2 * int(review) and review == ("review" in t),
        "review status",
    )
    drafts = m.get("draft_calls", [])
    require(len(drafts) == (2 if t["proposed"] else 0), "draft reads")
    require(
        r["work"]["prefills"] == len(calls) + len(drafts)
        and r["work"]["prompt_tokens"] == sum(len(c["ids"]) for c in calls + drafts)
        and r["work"]["generated_tokens"] == sum(len(c["tokens"]) for c in drafts)
        and r["work"]["edits"] == 1,
        "work",
    )
    answer = "" if tie else opts[win]
    if review:
        require(
            t["review"]["signal"] == "observed"
            and t["review"]["proposal"] == opts[win],
            "review input",
        )
        close(
            t["review"]["relative_shift"], effect[win] - effect[first], "review shift"
        )
        a, b = ids[:2]
        margins = [
            float(A[f"z{i+2}"][b]) - float(A[f"z{i+2}"][a]),
            float(A[f"z{i+3}"][a]) - float(A[f"z{i+3}"][b]),
        ]
        close(margins, t["review"]["margins"], "review score")
        require((sum(margins) > 1e-7) == t["review"]["accepted"], "review vote")
        if sum(margins) <= 1e-7:
            answer = opts[first]
    require(
        answer == r["answer"]
        and r["action"]
        == ("abstain" if tie else "preserve" if answer == opts[first] else "revise"),
        "final answer",
    )
    return dict(
        site=site,
        depth=D,
        gain=float(g),
        step=float(np.linalg.norm(x - y) / np.linalg.norm(x)),
        norm_error=float(abs(np.linalg.norm(y) / np.linalg.norm(x) - 1)),
        edit_error=float(error),
        direction_error=float(np.linalg.norm(v - delta)),
        drift=float(movement[-1]),
        coordinate_count=int(np.count_nonzero(x != y)),
        logit_count=int(np.count_nonzero(z != ze)),
        native_max=float(np.max(abs(A["native"] - z))),
        native_label_delta=(A["native"][ids] - z[ids]).tolist(),
        native_label_agrees=bool(np.argmax(A["native"][ids]) == base),
        labels_moved=bool(np.ptp(effect) > 0),
        restored=True,
        review=review,
        answer=answer,
    )
