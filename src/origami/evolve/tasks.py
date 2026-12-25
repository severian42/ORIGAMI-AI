"""Compile domain data once. The renderer receives the current choices and context without the answer key."""

from collections import defaultdict
from copy import deepcopy
from itertools import islice
from .lesson import validate
from .omni import omni_prompt
from ..learning.trainer import normalize

SPLITS = ("teach", "practice", "calibration", "reference", "validation", "test")
LAYOUTS = ("last", "first", "bracket")


def render_binary(text, instruction, labels, layout):
    a, b = labels
    if layout == "last":
        return f"{instruction}\n{text}\nA = {a}, B = {b}. Reply with only A or B."
    if layout == "first":
        return f"Choose A) {a} or B) {b}. {instruction}\n{text}\nReply with the letter only."
    if layout == "bracket":
        return f"{instruction}\n{text}\n[A] {a} [B] {b}\nAnswer A or B only."
    from .invariant import layouts

    return layouts(text, instruction, labels, layout)


def example_protection(wrap):
    """Small demonstrator only. Replace with application-specific paired records."""

    def rows(start, n):
        return [
            dict(
                prompt=wrap(f"Copy ticket {i*2+j}. Output only the number."),
                answer=str(i * 2 + j),
                pair=str(i),
            )
            for i in range(start, start + n)
            for j in (0, 1)
        ]

    return dict(
        anchors=rows(20, 6),
        validation={"copy": rows(30, 4)},
        test={"copy": rows(40, 6)},
    )


def compile_binary(
    records,
    *,
    instruction,
    labels,
    wrap="plain",
    layouts=LAYOUTS,
    render=render_binary,
    protection=None,
    teaching_layouts=None,
):
    if (
        not isinstance(instruction, str)
        or not instruction.strip()
        or len(instruction) > 4096
    ):
        raise ValueError("Supply a short task instruction")
    if (
        not isinstance(labels, (list, tuple))
        or len(labels) != 2
        or not all(
            isinstance(x, str) and x.strip() == x and 1 <= len(x) <= 128 for x in labels
        )
        or normalize(labels[0]) == normalize(labels[1])
    ):
        raise ValueError("Supply two distinct action names")
    if (
        not isinstance(layouts, (list, tuple))
        or not 1 <= len(layouts) <= 9
        or not all(isinstance(x, str) and x.strip() and len(x) <= 80 for x in layouts)
        or len(set(layouts)) != len(layouts)
    ):
        raise ValueError(
            "Supply one primary and up to eight distinct alternate layouts"
        )
    if teaching_layouts is not None:
        if (
            not isinstance(teaching_layouts, (list, tuple))
            or not 2 <= len(teaching_layouts) <= 16
            or any(
                not isinstance(x, str) or not x.strip() or len(x) > 24 or "~" in x
                for x in teaching_layouts
            )
            or len(set(teaching_layouts)) != len(teaching_layouts)
            or set(teaching_layouts).intersection(layouts)
            or len(layouts) < 2
        ):
            raise ValueError(
                "Use 2–16 unique training layouts and at least two separate audit layouts"
            )
    if wrap == "omni":
        wrap = omni_prompt
    elif wrap == "plain":
        wrap = lambda text: text
    if not callable(wrap) or not callable(render):
        raise ValueError("Use plain, omni or a prompt wrapper")
    data = defaultdict(list)
    owners = {}
    spelling = {}
    ids = set()
    contexts = set()
    groups = {}
    states = {}
    coverage = {part: dict.fromkeys(labels, 0) for part in SPLITS}
    for index, row in enumerate(islice(records, 1025), 1):
        if index > 1024:
            raise ValueError("At most 1024 binary cases per task")
        if (
            not isinstance(row, dict)
            or set(row) - {"id", "split", "text", "answer", "group"}
            or not all(
                isinstance(row.get(k), str) and row[k].strip()
                for k in ("id", "split", "text", "answer")
            )
        ):
            raise ValueError(
                f"Case {index} needs id, split, text and answer strings, optional group"
            )
        key, part, text, answer = (row[k] for k in ("id", "split", "text", "answer"))
        family = row.get("group", key)
        if not isinstance(family, str) or not family.strip() or len(family) > 128:
            raise ValueError(
                f"Case {index} needs a nonblank group of at most 128 characters"
            )
        if (
            part not in SPLITS
            or answer not in labels
            or len(key) > 100
            or len(text) > 32768
        ):
            raise ValueError(
                f"Invalid case {index}. Splits are {SPLITS}. The answer must be an action name"
            )
        if key in ids or normalize(text) in contexts:
            raise ValueError(f"Duplicate ID or context on case {index}")
        coverage[part][answer] += 1
        ids.add(key)
        contexts.add(normalize(text))
        if owners.setdefault(normalize(family), part) != part:
            raise ValueError("Keep every group within one split")
        if spelling.setdefault(normalize(family), family) != family:
            raise ValueError("Use one consistent spelling for a case group")
        if part == "test":
            groups[key] = family
        if part == "practice":
            states[key] = text
        teaching = part == "teach" and teaching_layouts is not None
        if teaching and (len(key) > 75 or "~" in key):
            raise ValueError("Use teaching IDs with at most 75 characters and no tilde")
        forms = (
            teaching_layouts
            if teaching
            else (layouts if part in ("validation", "test") else layouts[:1])
        )
        for form in forms:
            for ordering in [tuple(labels), tuple(reversed(labels))]:
                prompt = wrap(render(text, instruction, ordering, form))
                data[part, form].append(
                    dict(
                        prompt=prompt,
                        answer="AB"[ordering.index(answer)],
                        pair=key + "~" + form if teaching else key,
                    )
                )

    def primary(part):
        return data[part, layouts[0]]

    demo = protection is None
    p = example_protection(wrap) if demo else deepcopy(protection)
    if not isinstance(p, dict) or not all(
        k in p for k in ("anchors", "validation", "test")
    ):
        raise ValueError("Provide anchors, validation and test protection records")
    for split in ("validation", "test"):
        if not isinstance(p[split], dict) or {"target", "transfer"} & p[split].keys():
            raise ValueError(
                "Provide named protected skills other than target and transfer"
            )
    lesson = dict(
        settings=dict(
            scoped=True,
            tokens=6,
            stop="eos",
            steps=12,
            rounds=2,
            lr=0.0002,
            rehearsal="adaptive",
            step_projection=True,
        ),
        lessons=primary("teach"),
        discover=primary("practice"),
        calibration=primary("calibration"),
        anchors=p["anchors"],
        validation={**p["validation"], "target": primary("validation")},
        test={**p["test"], "target": primary("test")},
    )
    if teaching_layouts is not None:
        lesson["lessons"] = [
            row for form in teaching_layouts for row in data["teach", form]
        ]
        lesson["settings"].update(
            format_objective="relational",
            rehearsal="paired",
            candidates=0,
            transfer_guard="stopped",
            preserve_target=True,
        )
    validate(lesson)
    return dict(
        lesson=lesson,
        transfer={k: data["test", k] for k in layouts[1:]},
        development={k: data["validation", k] for k in layouts[1:]},
        references=primary("reference"),
        groups=groups,
        states=states,
        coverage=coverage,
        group_counts={s: sum(v == s for v in owners.values()) for s in SPLITS},
        primary=layouts[0],
        labels=tuple(labels),
        instruction=instruction,
        demo=demo,
    )


def example_spec():
    """Illustrative handoff, generated without any dataset or model dependencies."""
    rows = []
    k = 0
    for split, n in zip(SPLITS, (4, 8, 6, 4, 4, 6)):
        for i in range(n):
            k += 1
            ready = i % 2 == 0
            rows.append(
                dict(
                    id=f"job{k}",
                    split=split,
                    text=f"Render job {k}. Previous export: {'failed' if k%3 else 'passed'}. Current export: {'passed' if ready else 'failed'}.",
                    answer="Deliver" if ready else "Retry",
                )
            )
    return dict(
        instruction="Deliver only when the current export passed. Otherwise retry.",
        labels=["Deliver", "Retry"],
        records=rows,
    )
