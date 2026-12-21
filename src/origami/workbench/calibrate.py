"""Shared input contract for the binary decision lab."""

SAMPLE = {
    "template": "Community film listings. Does everyone see captions or subtitles on the main screen? Devices alone do not count. Answer Yes or No.\nListing: {text}\nAnswer:",
    "choices": [" Yes", " No"],
    "pairs": [
        [
            "Captions on the movie for everyone.",
            "Caption glasses at the booth. No text on the film.",
        ],
        ["Open captions. No receiver needed.", "Captions only on personal receivers."],
        ["Subtitles printed on the film.", "No subtitles on this print."],
    ],
    "checks": [
        ["Shorts night - OPEN CAPTIONED, always on the big screen.", " Yes"],
        ["No printed words on the screen. Reserve a caption headset.", " No"],
    ],
    "confirm": [
        ["English subtitles are embedded in the movie.", " Yes"],
        ["Hearing loop working. Captions will not appear over the movie.", " No"],
    ],
    "protected": ["Two plus two equals", "The capital of France is"],
    "probe": "Captions on your phone, never on the screen.",
    "strengths": [0.1, 0.25, 0.5],
    "max_js": 0.02,
    "min_margin": 0.0,
    "min_mass": 0.0,
    "batch": [],
}


def prepare(spec):
    from ..portable.session import _finite
    from ..portable.calibration import _choices

    if type(spec) != dict or set(spec) not in (set(SAMPLE), set(SAMPLE) - {"batch"}):
        raise ValueError("Incomplete calibration settings")

    def check(s, limit=512):
        if (
            not isinstance(s, str)
            or not s.strip()
            or len(s) > limit
            or "<|" in s
            or "\0" in s
            or "\r" in s
        ):
            raise ValueError(f"Use nonempty plain text up to {limit} characters")

    template = spec["template"]
    check(template)
    if template.count("{text}") != 1:
        raise ValueError("Use {text} exactly once in the question")

    def prompt(s):
        check(s)
        return template.replace("{text}", s)

    for group, lo, hi in (
        ("pairs", 1, 6),
        ("checks", 2, 8),
        ("confirm", 2, 8),
        ("protected", 1, 8),
        ("strengths", 1, 4),
    ):
        rows = spec[group]
        if type(rows) != list or not lo <= len(rows) <= hi:
            raise ValueError(f"Use {lo}–{hi} entries for {group}")
        if group in ("pairs", "checks", "confirm") and any(
            type(r) != list or len(r) != 2 for r in rows
        ):
            raise ValueError("Complete both columns in each row")
    for s in spec["protected"]:
        check(s)
    for v in spec["strengths"]:
        _finite(v, 1e-6, 0.8)
    _finite(spec["max_js"], 0, 1)
    _finite(spec["min_margin"], 0, 1e6)
    _finite(spec["min_mass"], 0, 1)
    choices = _choices(spec["choices"])
    for c in choices:
        check(c, 40)
        if "\n" in c:
            raise ValueError("Use single-line answer tokens")
    pairs = [[prompt(x), prompt(y)] for x, y in spec["pairs"]]

    def labeled(group):
        rows = [[prompt(x), y] for x, y in spec[group]]
        if not all(isinstance(y, str) for _, y in rows) or {y for _, y in rows} != set(
            choices
        ):
            raise ValueError(f"Include both expected answers in {group}")
        return rows

    args = dict(
        pairs=pairs,
        checks=labeled("checks"),
        confirm=labeled("confirm"),
        choices=choices,
        protected=spec["protected"],
        strengths=spec["strengths"],
        max_js=spec["max_js"],
        min_margin=spec["min_margin"],
        min_mass=spec["min_mass"],
    )
    batch = spec.get("batch", [])
    if (
        type(batch) != list
        or len(batch) > 64
        or any(
            type(row) != list or len(row) != 2 or row[1] not in choices for row in batch
        )
    ):
        raise ValueError("Use up to 64 evaluation cases with an exact expected choice")
    probe = prompt(spec["probe"])
    texts = (
        [s for row in pairs for s in row]
        + [s for s, _ in args["checks"] + args["confirm"]]
        + spec["protected"]
        + [probe]
        + [prompt(x) for x, y in batch]
    )
    if batch:
        used = set(texts[: -len(batch)])
        for i, item in enumerate(texts[-len(batch) :], 1):
            if item in used:
                raise ValueError(
                    f"Batch case {i} repeats a prompt. Use a fresh case distinct from the probe and all other rows."
                )
            used.add(item)
    if len(set(texts)) != len(texts):
        raise ValueError(
            "Use a different prompt for every example, check, protected prompt and probe"
        )
    return args, probe, texts


def run_calibration(model, spec):
    from ..portable.calibration import _encode, _batch

    args, probe, texts = prepare(spec)
    batch = [
        [spec["template"].replace("{text}", x), y] for x, y in spec.get("batch", [])
    ]
    ids = [tuple(model._ids(s)) for s in texts]
    if len(set(ids)) != len(ids):
        raise ValueError(
            "Prompts overlap after tokenization. Check the batch, probe and calibration rows."
        )
    _encode(model, probe, args["choices"])
    if batch:
        _batch(model, batch, args["choices"], ())
    result = model.calibrate(**args)
    data = dict(report=result.report, decision=result.predict(probe, allow_edit=True))
    if batch:
        data["batch"] = result.evaluate(batch, allow_edit=True)
    return data
