"""Offline passage experiment. Keep reference answers separate until scoring."""

import sys, json, time
from pathlib import Path
import numpy as np
from origami.portable.document import observe, rank, protect
from origami.portable.document_profile import PROFILE
from origami.portable.spans import clean, norm, features

MODELS = ("smollm2", "qwen2.5", "qwen3", "smol", "lfm")


def inputs(root, split):
    return list(
        map(json.loads, (root / (split + ".input.jsonl")).read_text().splitlines())
    )


def collect(root, split, model):
    import origami

    out = root / (model + ".raw" + split)
    out.mkdir()
    t = time.perf_counter()
    with origami.autonomous(model) as bot, (root / (out.name + ".log")).open("x") as fp:
        print(
            json.dumps(
                dict(model=model, load=time.perf_counter() - t, info=bot.session.info)
            ),
            file=fp,
            flush=True,
        )
        for j, r in enumerate(inputs(root, split)):
            o = observe(bot.session, r["passage"], r["question"])
            np.savez(
                out / (str(j) + ".npz"),
                **{k: o.pop(k) for k in ("trace", "affinity", "scores")},
            )
            print(json.dumps(dict(j=j, id=r["id"], **o)), file=fp, flush=True)


def stream(root, split, model):
    src = root / (model + ".raw" + split)
    meta, *rows = map(json.loads, (root / (src.name + ".log")).read_text().splitlines())
    for j, (r, o) in enumerate(zip(inputs(root, split), rows, strict=True)):
        if r["id"] != o["id"] or j != o["j"]:
            raise ValueError("Mismatched example")
        with np.load(src / (str(j) + ".npz"), allow_pickle=False) as a:
            o.update(a)
        yield r, o


def calibrate(root):
    from document_fit import fit, target

    labels = list(map(json.loads, (root / "fit.key.jsonl").read_text().splitlines()))
    samples = []
    for model in MODELS:
        for (r, o), k in zip(stream(root, "fit", model), labels, strict=True):
            if k["id"] != r["id"]:
                raise ValueError("Label mismatch")
            loc, names, x = features(r["passage"], r["question"], o)
            samples.append((x, target(loc, k["answers"])))
    (root / "profile.json").write_text(json.dumps(fit(samples, names), indent=2))


def predict(root):
    with (root / "predictions.jsonl").open("x") as out:
        for model in MODELS:
            for r, o in stream(root, "held", model):
                p, q = r["passage"], r["question"]
                t = time.perf_counter()
                loc, names, x = features(p, q, o)
                elapsed = time.perf_counter() - t
                ans = {"native": clean(o["answer"])}
                # Longest prefix of the draft found verbatim as a contiguous quote.
                words = ans["native"].split()
                while words and " ".join(words).lower() not in p.lower():
                    words.pop()
                ans["grounded"] = " ".join(words)
                details = {}
                for policy in PROFILE["weights"]:
                    t = time.perf_counter()
                    value = rank(p, o, loc, names, x, policy)
                    sec = time.perf_counter() - t
                    if value.text and p[value.start : value.end] != value.text:
                        raise AssertionError("Offset")
                    ans[policy] = value.text
                    l, h = value.control["top"]
                    ans[policy + "_forced"] = p[l:h]
                    details[policy] = dict(
                        **value.control, action=value.action, seconds=sec
                    )
                for method in ("protect", "protect_cosine"):
                    ret = protect(
                        p, o, loc, names, x, ordinary=method == "protect_cosine"
                    )
                    ans[method] = ret.text
                    details[method] = dict(**ret.control, action=ret.action)
                _, _, shuffled = features(p, q, o, shift=True)
                ans["shifted"] = rank(p, o, loc, names, shuffled, "relational").text
                mask = np.array([n.startswith("rel.") for n in names])
                x[:, mask] = shuffled[:, mask]
                ans["shift_rel"] = rank(p, o, loc, names, x, "relational").text
                print(
                    json.dumps(
                        dict(
                            model=model,
                            id=r["id"],
                            answers=ans,
                            details=details,
                            work=o["work"],
                            feature_seconds=elapsed,
                        )
                    ),
                    file=out,
                )


if __name__ == "__main__":
    op, root, *args = sys.argv[1:]
    {"collect": collect, "predict": predict, "fit": calibrate}[op](Path(root), *args)
