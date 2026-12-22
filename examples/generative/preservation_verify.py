"""Independently decode the proposed and committed weights at every threatened step.

Uses a second training run. Does not include this diagnostic in normal fit timing.
"""

import argparse, json
from pathlib import Path
from unittest.mock import patch
import torch
from origami.learning import GenerationSettings, GenerativeTrainer, Preservation
from origami.learning.preservation import Preflight
from cases import training
from preserve_cases import protection


def verify(model, source, output, device):
    ref = json.loads(source.read_text())
    cfg = GenerationSettings(**ref["settings"])
    guard = protection()
    prompts = [r for rows in guard.values() for r in rows]
    baseline = [s for ss in ref["old_base"].values() for s in ss]
    anchors = [
        r for r, s in zip(prompts, baseline, strict=True) if s == r["answer"].strip()
    ]
    checks = []
    with GenerativeTrainer(model, device=device) as trainer:

        def generate(net, index):
            # Group by exact length. No padding, teacher forcing, or cached ORIGAMI logits.
            tok = trainer.tok
            batches = {}
            for i in index:
                q = tok.encode(anchors[i]["prompt"], add_special_tokens=False)
                batches.setdefault(len(q), []).append((i, q))
            actual = {}
            with torch.inference_mode():
                for width, group in batches.items():
                    ids = torch.tensor([q for i, q in group], device=trainer.device)
                    result = net.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        max_new_tokens=cfg.tokens,
                        do_sample=False,
                        num_beams=1,
                        pad_token_id=tok.eos_token_id,
                    )
                    for (i, q), seq in zip(
                        group, result[:, width:].tolist(), strict=True
                    ):
                        done = tok.eos_token_id in seq
                        if done:
                            seq = seq[: seq.index(tok.eos_token_id)]
                        text = tok.decode(seq, clean_up_tokenization_spaces=False)
                        actual[i] = (
                            text.split("\n", 1)[0].strip()
                            if done or "\n" in text
                            else None
                        )
            return actual

        regular = Preflight.step

        def instrument(g):
            regular(g)
            r = g.steps[-1]
            # The accepted model is now fixed. Regenerate every risk or predicted risk and
            # one control, plus a complete independent panel at four checkpoint steps.
            index = {
                i
                for i, (a, b) in enumerate(zip(r["full"], r["forecast"]))
                if min(a, b) <= 0
            }
            index.add(min(range(len(anchors)), key=lambda i: r["current"][i]))
            if len(g.steps) % cfg.check_every == 0:
                index.update(range(len(anchors)))
            assert index == set(raw)
            index = sorted(index)
            # Unmodified proposals were sampled at the full shadow read, even when vetoed.
            trainer.net.eval()
            actual = generate(trainer.net, index)
            for i in index:
                checks.append(
                    dict(
                        step=len(g.steps),
                        path=i,
                        forecast=r["forecast"][i],
                        full=r["full"][i],
                        action=r["action"],
                        original=anchors[i]["answer"].strip(),
                        proposal=raw[i],
                        accepted=actual[i],
                    )
                )

        original = Preflight.read
        raw = {}
        forecast = Preflight.forecast
        warning = set()

        def predict(g, *args, **kwargs):
            res = forecast(g, *args, **kwargs)
            warning.clear()
            warning.update(i for i, v in enumerate(res[0]) if v <= 0)
            return res

        def read(g):
            res = original(g)
            if g.passes > 1 and (g.passes - 1) % 3 == 2:
                # The forecast is already constructed. Observe only, without feeding results back.
                with torch.no_grad():
                    m = g.scores(res[0])
                index = set(i for i, v in enumerate(m) if v <= 0)
                index.update(warning)
                index.add(int(g.old.argmin()))
                if (len(g.steps) + 1) % cfg.check_every == 0:
                    index.update(range(len(anchors)))
                raw.clear()
                raw.update(generate(g.tx.copy, sorted(index)))
            return res

        train, mon, replay = training()
        with (
            patch.object(Preflight, "forecast", predict),
            patch.object(Preflight, "step", instrument),
            patch.object(Preflight, "read", read),
        ):
            rep = trainer.fit(
                train,
                mon,
                replay=replay,
                settings=cfg,
                preservation=Preservation(),
                protect=guard,
            )
    # Compare every simulated path and every action, ignoring timing only.
    shifts = []
    action_changes = crossing_changes = 0
    for got, expected in zip(
        rep["preservation"]["steps"], ref["preservation"]["steps"], strict=True
    ):
        action_changes += got["action"] != expected["action"]
        for k in ("current", "preview", "forecast", "full", "alternative"):
            for x, y in zip(got[k], expected[k], strict=True):
                shifts.append(abs(x - y))
                crossing_changes += (x <= 0) != (y <= 0)
    report = dict(
        selected=rep["selected"],
        max_shift=max(shifts),
        action_changes=action_changes,
        crossing_changes=crossing_changes,
        checks=checks,
        wrong_proposal=sum(row["proposal"] != row["original"] for row in checks),
        wrong_accepted=sum(row["accepted"] != row["original"] for row in checks),
    )
    with output.open("x") as f:
        json.dump(report, f, indent=1)
    print(len(checks), report["wrong_proposal"], report["wrong_accepted"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    verify(a.model, a.folder / "42-predictive.json", a.folder / "direct.json", a.device)
