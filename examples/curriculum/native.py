"""Supplemental SmolLM3 control. Repeat only the public panel with native no-think formatting."""

from pathlib import Path
import argparse, time, re
import numpy as np
from transformers import AutoTokenizer
from prepare import KEYPAD, load, read, write, digest
from assess import decide, restore, BASE, score
from curriculum_run import Bank, cfg, SEEDS, STEPS, RATES, Evolve


def run(a):
    t = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(
        a.model, local_files_only=True, trust_remote_code=False
    )
    template = tok.apply_chat_template(
        [
            {"role": "system", "content": KEYPAD},
            {"role": "user", "content": "QUERY_CONTENT"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    # Pin the template clock to the day of this run.
    template = re.sub("Today Date: [^\\n]+", "Today Date: 24 December 2026", template)
    if template.count("QUERY_CONTENT") != 1 or "/no_think" not in template:
        raise ValueError("Unexpected SmolLM3 template")
    d = read(a.out / "test.json")
    lock = read(a.out / "lock.json")
    if (
        lock != decide(a.out)
        or d["inputs"] != digest(a.data / "manifest.json")
        or d["lock"] != digest(a.out / "lock.json")
    ):
        raise ValueError("Different trials")
    with Evolve(
        a.model,
        backend="mlx",
        config=cfg("staged", 33, RATES[0], STEPS),
        max_weight_gb=8,
    ) as e:
        bank = Bank(e)
        states = {BASE: e.fold.params}
        for seed in SEEDS:
            branch = restore(e, a, seed, lock["best"].values())
            states.update(
                {
                    f"{m}.{seed}": branch[k]
                    for m, k in lock["best"].items()
                    if m in ("shuffle", "staged", "intrinsic", "path")
                }
            )
        rows = []
        for panel in ("public1", "public2", "public3"):
            for r in load(a.data, panel):
                text = template.replace("QUERY_CONTENT", r["text"])
                q = e.tok.encode(text, add_special_tokens=False)
                if (
                    q != tok.encode(text, add_special_tokens=False)
                    or not 0 < len(q) < e.cfg.max_length
                ):
                    raise ValueError("Tokenization mismatch")
                rows.append((q, d["digits"][r["answer"]]))
        answers = [y[0] for q, y in rows]
        if answers != d["expected"][400:700]:
            raise ValueError("Different evaluation set")
        ids = [v[0] for v in d["digits"].values()]
        top, _, _ = score(e, bank, states, rows, ids, [])
        results = {
            k: [int((v == answers).sum()), int(np.isin(v, ids).sum())]
            for k, v in zip(states, top)
        }
        write(
            a.out / "native.json",
            dict(
                template=template,
                test=digest(a.out / "test.json"),
                top={k: v.tolist() for k, v in zip(states, top)},
                results=results,
                seconds=time.perf_counter() - t,
                checks=bank.checks,
                positions=bank.positions,
            ),
        )
        print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args(namespace=argparse.Namespace(arch="s3")))
