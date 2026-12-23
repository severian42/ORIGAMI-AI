"""Local sentiment adaptation using one trusted label for two answer orders.

Run without flags to check the fixture without downloading or training anything.
See docs/DECISION_GUIDE.md for the data contract.
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict

from origami import DecisionGuide, Evolve, EvolveConfig
from origami.evolve import omni_lesson, omni_prompt

CHOICES = {"A": "Negative", "B": "Positive"}


def fixture():
    # Synthetic smoke test. Each sentence has its own stable ID and one split.
    bank = {
        "seed": [
            ("The plot went nowhere.", "The story was gripping."),
            ("A lifeless cast.", "Wonderful performances."),
            ("I nearly fell asleep.", "I was glued to the screen."),
            ("Too long and too loud.", "Perfectly paced."),
        ],
        "calibration": [
            ("The soundtrack hurt my ears.", "Such a memorable score."),
            ("A waste of my time.", "Time well spent."),
            ("It missed every opportunity.", "Every scene landed."),
            ("I want my money back.", "Worth every penny."),
            ("Not even close to funny.", "We laughed all evening."),
            ("It felt like a chore.", "It was a joy to watch."),
        ],
        "practice": [
            ("The jokes fell flat.", "I laughed until I cried."),
            ("An ending best forgotten.", "The finale was a triumph."),
            ("Two hours I will never get back.", "I wish it had lasted longer."),
            ("I left before the credits.", "I went back to see it again."),
            ("Great cast, dreadful script.", "Slow start, but it won me over."),
            ("Even the trailer was better.", "Better than the hype suggested."),
            (
                "It managed to make space travel boring.",
                "The chase took my breath away.",
            ),
            ("Its charm wore off quickly.", "A delight from start to finish."),
        ],
        "validation": [
            ("There is no reason to see this.", "It deserves a bigger audience."),
            ("The actors looked embarrassed.", "The leads sparkled together."),
            ("So dull I checked my phone.", "I forgot all about my phone."),
            ("It never found a rhythm.", "The direction was masterful."),
        ],
        "test": [
            ("My advice is to skip it.", "Go see it on the biggest screen available."),
            ("Painfully predictable.", "A refreshing surprise."),
            ("Nothing could save this mess.", "A small miracle of a film."),
            ("We walked out halfway through.", "We gave it a standing ovation."),
        ],
    }
    for split, pairs in bank.items():
        for i, phrases in enumerate(pairs):
            for label, state in zip(CHOICES, phrases, strict=True):
                yield dict(
                    id=f"{split}-{2*i+list(CHOICES).index(label)}",
                    split=split,
                    text=state,
                    label=label,
                )


def chat(text, family, *, target=False):
    if family == "lfm":
        return omni_prompt(text)
    system = (
        "You classify sentiment. Respond with exactly one letter, A or B."
        if target
        else "You are a helpful assistant."
    )
    return (
        f"<|begin_of_text|><|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def make_lesson(records, family):
    if family not in ("lfm", "smol"):
        raise ValueError("Choose lfm or smol")
    labels, states, seen, ids = {}, {}, set(), set()
    groups = defaultdict(list)
    for row in records:
        key, split, text, label = (row[k] for k in ("id", "split", "text", "label"))
        if (
            split not in ("seed", "practice", "calibration", "validation", "test")
            or label not in CHOICES
        ):
            raise ValueError("Unknown split or label")
        if not isinstance(key, str) or not key.strip() or len(key) > 100 or key in ids:
            raise ValueError("Use unique short IDs")
        if (
            not isinstance(text, str)
            or not text.strip()
            or any(t in text for t in ("<|", "<think>", "</think>"))
        ):
            raise ValueError("Use plain nonempty text")
        norm = " ".join(text.casefold().split())
        if norm in seen:
            raise ValueError("Duplicate review across or within splits")
        seen.add(norm)
        ids.add(key)
        if split == "practice":
            states[key] = text
            labels[key] = label
        for i, (x, y) in enumerate(
            [("negative", "positive"), ("positive", "negative")]
        ):
            task = (
                f"Sentiment? A = {x}, B = {y}. Answer only A or B."
                if family == "lfm"
                else f"Choose the sentiment. A = {x}, B = {y}. Respond with a single letter. No explanation."
            )
            q = chat(f"Movie review: {text}\n{task}", family, target=True)
            answer = label if not i else {"A": "B", "B": "A"}[label]
            groups[split].append(dict(prompt=q, pair=key, answer=answer))

    if (
        not all(groups[s] for s in ("seed", "practice", "validation", "test"))
        or len(groups["calibration"]) < 12
    ):
        raise ValueError(
            "Supply all five splits including at least six calibration reviews"
        )
    d = omni_lesson()
    for part in ("validation", "test"):
        d[part]["target"] = groups[part]
    if family == "smol":
        for rows in [
            d["anchors"],
            *[d[p][s] for p in ("validation", "test") for s in ("copy", "math")],
        ]:
            for r in rows:
                message = r["prompt"].split("user\n", 1)[1].split("<|im_end|>", 1)[0]
                r["prompt"] = chat(message, family)
    # Only confirmed endpoint pairs are sent to the trainer.
    answers = {
        r["prompt"]: r["answer"] for s in ("seed", "practice") for r in groups[s]
    }
    job = dict(
        questions=[r["prompt"] for r in groups["practice"]],
        discovery_pairs=[r["pair"] for r in groups["practice"]],
        validation=d["validation"],
        lessons=groups["seed"],
        anchors=d["anchors"],
        calibration=groups["calibration"],
    )
    return job, d["test"], states, labels, answers


def planning_rows(job, answers, n):
    """Reserve whole independent practice pairs before inspecting outcomes."""
    groups = {}
    for key, prompt in zip(job["discovery_pairs"], job["questions"], strict=True):
        groups.setdefault(key, []).append(
            dict(prompt=prompt, pair=key, answer=answers[prompt])
        )
    if not 2 <= n <= 64 or n >= len(groups):
        raise ValueError("Reserve 2–64 reference pairs and leave candidates to rank")
    refs = list(groups.values())[:n]
    pool = list(groups.values())[n:]
    return [x for pair in pool for x in pair], [x for pair in refs for x in pair]


def alternate_test(rows, family):
    """Use the same unseen test text once more with a different question."""
    out = []
    for i, row in enumerate(rows):
        # Always take the original text, including internal newlines.
        task = "\nSentiment? " if family == "lfm" else "\nChoose the sentiment. "
        text = row["prompt"].split("Movie review: ", 1)[1].rsplit(task, 1)[0]
        x, y = ("negative", "positive") if i % 2 == 0 else ("positive", "negative")
        prompt = chat(
            f"Classify the tone. A) {x} B) {y}\n{text}\nReply with the letter only.",
            family,
            target=True,
        )
        out.append(dict(row, prompt=prompt))
    return {"reworded": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, help="Local JSONL of reviewed examples")
    ap.add_argument("--model", type=Path, help="Local student checkpoint folder")
    ap.add_argument("--family", choices=["lfm", "smol"], default="lfm")
    ap.add_argument("--d1", type=Path, help="Local d1-omni-600M folder")
    ap.add_argument(
        "--interference", type=float, default=0.0, help="Paired offset penalty (0–2)"
    )
    ap.add_argument(
        "--counterfactual", type=float, default=0.2, help="Paired signal weight (0–2)"
    )
    ap.add_argument("--baseline", choices=["random", "uncertainty", "inconsistency"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--budget", type=int, default=4, help="Maximum reviews per round")
    ap.add_argument(
        "--plan",
        choices=["relational", "alignment", "uncertainty", "random"],
        help="Choose among previously verified pairs",
    )
    ap.add_argument(
        "--references",
        type=int,
        default=4,
        help="First N practice pairs reserved for forecasting only",
    )
    ap.add_argument(
        "--preview", action="store_true", help="Forecast and stop before fitting"
    )
    ap.add_argument("--backend", choices=["mlx", "hf"], default="mlx")
    args = ap.parse_args()
    if args.backend == "hf" and args.family == "lfm":
        ap.error("The LFM3-Omni example uses MLX. Use --family smol with --backend hf.")
    if args.preview and (not args.plan or args.out or not args.model):
        ap.error("Use --preview with --model and --plan, without --out")
    if args.data:
        with args.data.open(encoding="utf-8") as f:
            parts = make_lesson((json.loads(line) for line in f), args.family)
    else:
        parts = make_lesson(fixture(), args.family)
    job, tests, states, labels, answers = parts
    if args.model is None:
        if args.d1 or args.baseline or args.out or args.plan:
            ap.error("Supply --model and --out for a training run")
        print(
            f"Checked {len(job['lessons'])//2} seed reviews and {len(states)} practice reviews. No training requested."
        )
        return
    if (not args.preview and (not args.out or args.out.exists())) or sum(
        map(bool, (args.d1, args.baseline, args.plan))
    ) != 1:
        ap.error(
            "Use a fresh --out directory unless previewing. Choose exactly one of --d1, --baseline or --plan"
        )
    scores = None
    if args.d1:
        from origami.evolve.d1 import D1Scorer

        reader = D1Scorer(args.d1)
        scores = reader.score_pairs(
            states, "What is the sentiment of this movie review?", CHOICES
        )
        print("D1 work", reader.work)
        del reader
    guide = (
        None
        if args.plan
        else DecisionGuide(
            review=labels.__getitem__,
            budget=args.budget,
            scores=scores,
            strategy=args.baseline or "opposition",
        )
    )
    cfg = EvolveConfig(
        rounds=1 if args.plan else 2,
        steps=12,
        candidates=0,
        tokens=5,
        stop="eos",
        scoped=True,
        lr=0.0002 if args.family == "lfm" else 0.00012,
        step_projection=True,
        counterfactual=args.counterfactual,
        interference=args.interference,
        rehearsal="paired",
    )

    def verify(q, a):
        return answers.get(q) == a

    with Evolve(
        str(args.model), backend=args.backend, max_weight_gb=8, config=cfg
    ) as e:
        transfer = None
        if args.plan or cfg.interference:
            transfer = alternate_test(tests["target"], args.family)
        if args.plan:
            pool, refs = planning_rows(job, answers, args.references)
            plan = e.plan_corrections(pool, refs, verify=verify, budget=args.budget)
            print(
                f"Scored {len(plan.forecasts)} practice pairs in {plan.seconds:.2f}s. Optimizer updates so far: {e.work['updates']}"
            )
            for policy in ("relational", "alignment", "uncertainty", "random"):
                print(policy, plan.estimate(policy))
            planned = plan.job(args.plan)
            guide = planned.pop("guide")
            job.update(planned)
            e.preflight(**job, tests=tests, guide=guide, transfer=transfer)
            if args.preview:
                print("Stopped before training. No adapter or report written.")
                return
            if plan.estimate(args.plan)["score"] <= 0:
                print("Predicted net benefit nonpositive. Kept original model.")
                return
        else:
            e.preflight(**job, tests=tests, guide=guide, transfer=transfer)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        e.fit(**job, guide=guide, verify=verify)
        report = e.audit(tests, transfer=transfer)
        if transfer:
            print("Transfer", report["transfer"])
        e.save_report(args.out / "report.json")
        for step in report["rounds"]:
            if "preservation" in step.get("training", {}):
                print("Training margins", step["training"]["preservation"])
            print(
                step["round"],
                step["review"],
                "retained" if step["promoted"] else step["reasons"],
            )
        print("Audit", report["audit"])
        if report["accepted"]:
            e.export(args.out / "skill.safetensors")
            print("Saved verified adapter")
        else:
            print("Kept original model", report["reasons"])


if __name__ == "__main__":
    main()
