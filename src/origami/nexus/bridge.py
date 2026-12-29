"""Explicit handoff to Evolve training. Evaluation is supplied separately."""

from .experience import authorize, bounded, compile_experience, key, clean
from .exposure import identities


def generative_course(learner, model, *, test, settings=None, rounds=None, render=None):
    """Transfer accepted evidence to a text course with a fresh, disjoint confirmation set.

    A decision gate is already exposed. It cannot become the test set. No
    promotion, adapter or score transfers between response formats.
    """
    from ..unified import Verify

    if not learner._exposure.complete:
        raise ValueError("Legacy journal lacks complete exposure history")
    records = []
    skills = set()
    for event in learner._events:
        admitted = event["receipt"]["decision"]
        for g in event["rows"]:
            if admitted == "protect":
                records.append(dict(g, skill=None, role="protected"))
            elif admitted == "consolidate" and g["role"] in (
                "teach",
                "practice",
                "dev",
            ):
                records.append(g)
                skills.add(g["skill"])
    if not skills:
        raise ValueError("No approved decisions to transfer")
    fresh = bounded(test, 2048)
    if any(g.get("role") != "test" for g in fresh):
        raise ValueError("Explicit new test groups required")
    if {g["skill"] for g in fresh} != skills:
        raise ValueError("Provide fresh tests for each and only approved skills")
    # Include rejected lessons and previous gates when checking for overlap.
    rows = compile_experience(
        [g for e in learner._events for g in e["rows"]]
        + [dict(g, role="check") for g in fresh]
    )
    if len(rows) != sum(len(e["rows"]) for e in learner._events) + len(fresh):
        raise ValueError("Ambiguous transfer")
    learner._expose("course", identities(rows[-len(fresh) :]))
    authorize(rows, learner.verify)
    records.extend(dict(g, role="test") for g in rows[-len(fresh) :])
    checker = learner.verify
    if render is not None:
        mapping = {}
        rendered = set()

        def encode(c):
            raw = c["prompt"]
            prompt = clean(render(raw))
            token = key(prompt)
            if (
                token in rendered
                or prompt != render(raw)
                or (token != key(raw) and token in learner._exposure.keys)
            ):
                raise ValueError(
                    "Duplicate, previously exposed or unstable rendered input"
                )
            rendered.add(token)
            mapping[prompt] = raw
            return dict(c, prompt=prompt)

        records = [dict(g, cases=[encode(c) for c in g["cases"]]) for g in records]
        new = rendered - learner._exposure.keys
        if new:
            learner._expose("course_render", new)
        original = checker

        def checker(prompt, answer):
            return original(mapping[prompt], answer)

    return model.course(
        records,
        verifier=Verify(check=checker, version=learner.version),
        rounds=rounds,
        settings=settings,
    )


def estimate(experience, *, budget, adapt=None):
    """Upper bounds for one lesson. Verifier calls assume provided corrections."""
    rows = compile_experience(experience, adapt=adapt)
    n = len(rows)
    count = lambda role: sum(g["role"] == role for g in rows)
    protection = count("protect")
    if len({g["skill"] for g in rows}) != 1 or (protection and protection != n):
        raise ValueError("Supply one lesson or one protection panel")
    can_read = 2 * n <= budget.reads
    if protection:
        action = "protect" if can_read else "abstain"
    elif (
        count("teach")
        and count("dev")
        and count("check")
        and budget.rounds
        and can_read
    ):
        action = "train"
    elif not count("dev") and not count("check") and n <= 128:
        action = "store"
    else:
        action = "abstain"
    rounds = budget.rounds if action == "train" else 0
    return dict(
        action=action,
        reads=2 * n if action in ("protect", "train") else 0,
        checks=4 * n if action != "abstain" else 0,
        solves=rounds,
        training_rows=sum(
            3
            * (
                count("teach")
                + min(count("practice"), r * budget.reviews)
                + budget.rehearsal
            )
            for r in range(1, rounds + 1)
        ),
    )


def check_format(learner, pilot, *, formats, generate, min_pairs):
    """Select formatting by predeclared priority on separate qualification-free probes."""
    if (
        learner._frozen
        or not callable(generate)
        or not isinstance(formats, dict)
        or not 1 <= len(formats) <= 8
    ):
        raise ValueError("Use an active session and one to eight prompt formats")
    raw = bounded(pilot, 64)
    if not all(g.get("role") == "pilot" for g in raw):
        raise ValueError("Use separate pilot groups only")
    rows = compile_experience([dict(g, role="check") for g in raw])
    if type(min_pairs) != int or not 1 <= min_pairs <= len(rows):
        raise ValueError("Set a reachable positive complete-pair floor")
    prompts = [c for g in rows for c in g["cases"]]
    if len(prompts) * len(formats) > learner.budget.reads:
        raise ValueError("Format pilot exceeds the read budget")
    submitted = identities(rows)
    learner._expose("pilot", submitted)
    authorize(rows, learner.verify)
    plan = []
    for name, render in formats.items():
        clean(name)
        texts = [clean(render(c["prompt"])) for c in prompts]
        ids = {key(p) for p in texts}
        if (
            (ids - submitted) & learner._exposure.keys
            or len(ids) != len(texts)
            or texts != [render(c["prompt"]) for c in prompts]
        ):
            raise ValueError("Duplicate, previously exposed or unstable pilot")
        plan.append((name, texts))
    rendered = {key(p) for _, texts in plan for p in texts} - learner._exposure.keys
    if rendered:
        learner._expose("pilot_render", rendered)
    scores = {}
    for name, texts in plan:
        guesses = [generate(p) for p in texts]
        ok = [
            isinstance(answer, str) and answer == c["answer"]
            for answer, c in zip(guesses, prompts, strict=True)
        ]
        scores[name] = dict(
            pairs=sum(all(ok[j : j + 2]) for j in range(0, len(ok), 2)), correct=sum(ok)
        )
    best = max(scores, key=lambda k: (scores[k]["pairs"], scores[k]["correct"]))
    return dict(
        selected=best if scores[best]["pairs"] >= min_pairs else None,
        scores=scores,
        reads=len(prompts) * len(formats),
    )
