"""Portable, reviewable short-answer lessons for Evolve. No downloads by default."""

import copy
import csv
import json
import random
import os
from importlib.resources import files
from itertools import islice
from pathlib import Path

from ..learning.trainer import normalize
from ..learning.generative import group_examples
from .engine import EvolveConfig


def starter():
    """A complete synthetic incident lesson, including protected examples and test."""
    return json.loads(files("origami.evolve").joinpath("alerts.json").read_text("utf8"))


def review_lesson(weight=0.0):
    """Create a paired current-vs-history lesson with explicit unsupported panels."""
    d = starter()
    d["settings"].update(
        selective=True,
        counterfactual=weight,
        candidates=0,
        steps=32,
        min_class_recall=0.8,
        policy="replay",
    )
    d["scaffold"] = ""

    def request(n, current):
        previous = ("HIGH", "LOW")[n % 2]
        first = f"Previous severity: {previous}"
        second = f"Severity: {current}"
        lines = (first, second) if n % 4 < 2 else (second, first)
        return f"Alert {n} on mail.\n" + "\n".join(lines) + "\nAction:"

    def pairs(start, n):
        return [
            dict(prompt=request(i, y), answer=a, pair=str(i))
            for i in range(start, start + n)
            for y, a in [("HIGH", " page now"), ("LOW", " log only")]
        ]

    # Each pair holds the history and field order fixed. Only current severity flips.
    d["lessons"] = pairs(100, 48)
    d["discover"] = pairs(200, 24)
    d["calibration"] = pairs(300, 8)
    d["validation"]["target"] = pairs(400, 12)
    d["test"]["target"] = pairs(500, 32)
    # Two unsupported actions share the wrapper and history. IDs remain disjoint.
    d["unsupported"] = {
        name: [
            request(i, y)
            for i in range(start, start + n)
            for y in ("UNKNOWN", "MAINTENANCE")
        ]
        for name, start, n in [
            ("train", 600, 32),
            ("calibration", 700, 12),
            ("test", 800, 24),
        ]
    }
    return d


def read_json(path):
    p = Path(path)
    if p.stat().st_size > 32_000_000:
        raise ValueError("Use a smaller lesson or prepare from JSONL")
    return json.loads(p.read_text(encoding="utf8"))


def save_lesson(lesson, path):
    """Refuse to overwrite an existing file. Lesson contents include answers."""
    validate(lesson)
    raw = json.dumps(lesson, ensure_ascii=False, allow_nan=False, indent=2)
    if len(raw.encode()) > 32_000_000:
        raise ValueError("Reduce the number or length of rows")
    with open(
        path,
        "x",
        encoding="utf8",
        opener=lambda name, flags: os.open(name, flags, 0o600),
    ) as stream:
        stream.write(raw + "\n")


def validate(lesson):
    """Validate split integrity before spending any compute on weights."""
    required = {
        "discover",
        "calibration",
        "lessons",
        "anchors",
        "validation",
        "test",
        "settings",
    }
    if (
        not isinstance(lesson, dict)
        or not required <= lesson.keys()
        or lesson.keys() - required - {"scaffold", "unsupported"}
    ):
        raise ValueError("Expected a complete Evolve lesson. Try origami evolve init")
    cfg = EvolveConfig(**lesson["settings"])
    if cfg.rehearsal != "legacy" and (
        not isinstance(lesson["lessons"], list)
        or any(not isinstance(r, dict) or "pair" not in r for r in lesson["lessons"])
    ):
        raise ValueError("Rehearsal requires paired lessons")
    if cfg.batch % 2:
        raise ValueError("Use an even batch for teaching examples")
    seen = set()
    counts = {}
    scaffold = lesson.get("scaffold", "")
    if not isinstance(scaffold, str) or len(scaffold) > 32768:
        raise ValueError("Invalid demonstration prefix")
    prefix = normalize(scaffold)

    def check(key, rows, minimum, maximum, paired=False):
        if not isinstance(rows, list) or not minimum <= len(rows) <= maximum:
            raise ValueError(f"Use {minimum} to {maximum} rows for {key}")
        counts[key] = len(rows)
        examples = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or row.keys() - {"prompt", "answer", "pair"}:
                raise ValueError(f"Invalid record in {key}")
            for name in ("prompt", "answer"):
                text = row.get(name)
                if not isinstance(text, str) or not text.strip() or len(text) > 32768:
                    raise ValueError(f"Invalid {name} on {key} row {i + 1}")
            q = normalize(row["prompt"])
            if q in seen or (key != "lessons" and q in prefix):
                raise ValueError(
                    f"Duplicate or overlapping prompt on {key} row {i + 1}"
                )
            seen.add(q)
            if cfg.stop == "line" and "\n" in row["answer"]:
                raise ValueError(
                    "Use stop=eos and enough tokens for multiline responses"
                )
            if "pair" in row and (
                not isinstance(row["pair"], str)
                or not row["pair"].strip()
                or len(row["pair"]) > 100
            ):
                raise ValueError(f"Invalid pair identifier on {key} row {i + 1}")
            examples.append((None, None, row["answer"].strip(), row.get("pair")))
        groups = group_examples(examples, paired)
        if key == "lessons" and cfg.receiver_weight:
            from .mastery import _pairs

            _pairs([[examples[i] for i in g] for g in groups])
        if key == "lessons" and cfg.curriculum != "off":
            from .curriculum import CurriculumBatches

            CurriculumBatches(
                [[examples[i] for i in g] for g in groups], cfg, random.Random(0)
            )

    check("discover", lesson["discover"], 1, 1024)
    check(
        "lessons",
        lesson["lessons"],
        1,
        (
            4096
            if cfg.format_objective != "off"
            or cfg.curriculum != "off"
            or cfg.receiver_weight
            else 256
        ),
        cfg.min_pairs > 0 or any("pair" in r for r in lesson["lessons"]),
    )
    check("calibration", lesson["calibration"], 12, 256)
    check("anchors", lesson["anchors"], 12, 256, True)
    for split in ("validation", "test"):
        data = lesson[split]
        if (
            not isinstance(data, dict)
            or "target" not in data
            or not 2 <= len(data) <= 16
        ):
            raise ValueError(f"Use target and at least one protected skill in {split}")
        for k, rows in data.items():
            if not isinstance(k, str) or not k.strip() or len(k) > 80:
                raise ValueError("Check skill names")
            check(f"{split}.{k}", rows, 1, 1024, k == "target" and cfg.min_pairs > 0)
    if lesson["validation"].keys() != lesson["test"].keys():
        raise ValueError("Protect the same named skills in both panels")
    if cfg.selective and "unsupported" in lesson["test"]:
        raise ValueError("Reserve unsupported for review prompts")
    if (cfg.counterfactual or cfg.interference) and (
        any("pair" not in r for r in lesson["lessons"])
        or any(
            not any("pair" in r for r in lesson[k]["target"])
            for k in ("validation", "test")
        )
    ):
        raise ValueError(
            "Counterfactual training requires paired lessons and evaluation pairs"
        )
    if cfg.selective != ("unsupported" in lesson):
        raise ValueError(
            "Use selective=True with unsupported train, calibration and test panels"
        )
    if cfg.selective:
        outside = lesson["unsupported"]
        if not isinstance(outside, dict) or set(outside) != {
            "train",
            "calibration",
            "test",
        }:
            raise ValueError("Supply unsupported train, calibration and test lists")
        for role, questions in outside.items():
            if not isinstance(questions, list) or not 1 <= len(questions) <= (
                1024 if role == "test" else 256
            ):
                raise ValueError("Invalid unsupported panel size")
            check(
                "unsupported." + role,
                [dict(prompt=q, answer="unused") for q in questions],
                1,
                1024,
            )
    return counts


def prepare(
    records,
    *,
    prompt="prompt",
    answer="answer",
    pair=None,
    family=None,
    labels=None,
    template="{text}",
    limit=128,
    teaching_rows=8,
    seed=42,
    protect=None,
):
    """Prepare a bounded, deterministic split of an iterable or HF Dataset.

    teaching_rows uses 8 rows by default. Increase it to move examples from
    discovery to teaching, keeping calibration and both evaluation panels fixed.
    This samples one source split. Keep official evaluation splits separate.
    family holds out entire groups across all five target pools. Grouped teaching_rows rounds up.
    Pair IDs must identify real two-row contrasts. Without them, use ordinary
    example-level gates and retain only the paired old-skill rehearsal.
    """
    if (
        type(limit) != int
        or not 48 <= limit <= 1024
        or type(seed) != int
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Use a row limit between 48 and 1024 and an integer seed")
    if (
        not all(isinstance(k, str) and k for k in (prompt, answer))
        or len({prompt, answer, pair}) != 3
    ):
        raise ValueError("Use distinct prompt, answer and optional pair columns")
    if (
        not isinstance(template, str)
        or template.count("{text}") != 1
        or len(template) > 2048
    ):
        raise ValueError("Use exactly one {text} in the template")
    if labels is not None and (
        not isinstance(labels, (list, tuple))
        or not labels
        or not all(isinstance(v, str) and v.strip() for v in labels)
    ):
        raise ValueError("Use a list of textual class labels in ID order")
    if family is not None and (
        not isinstance(family, str)
        or not family.strip()
        or family in (prompt, answer, pair)
    ):
        raise ValueError("Use a distinct semantic family column")
    groups = {}
    families = {}
    for i, r in enumerate(islice(records, limit)):
        if (
            not isinstance(r, dict)
            or prompt not in r
            or answer not in r
            or (pair is not None and pair not in r)
        ):
            raise ValueError(
                f"Missing requested columns on row {i + 1}. Set --prompt and --answer to your column names"
            )
        q, y = r[prompt], r[answer]
        if labels is not None:
            if isinstance(y, str) and y.isascii() and y.isdigit() and len(y) <= 10:
                y = int(y)
            if type(y) is not int or not 0 <= y < len(labels):
                raise ValueError(f"Unmapped integer label on row {i + 1}")
            y = labels[y]
        if (
            not isinstance(q, str)
            or not q.strip()
            or not isinstance(y, str)
            or not y.strip()
        ):
            raise ValueError(
                f"Expected text on row {i + 1}. Map integer classes with --labels or transform rows in Python"
            )
        if len(q) > 32768 or len(y) > 32768:
            raise ValueError("Oversized row")
        row = dict(prompt=template.replace("{text}", q), answer=y)
        if pair is not None:
            if type(r[pair]) not in (int, str):
                raise ValueError("Expected integer or text pair IDs")
            row["pair"] = str(r[pair])
        key = row.get("pair", i)
        if family is not None:
            label = r.get(family)
            if type(label) not in (int, str) or not str(label).strip():
                raise ValueError(f"Missing family on row {i+1}")
            label = normalize(str(label))
            if families.setdefault(key, label) != label:
                raise ValueError("Both sides of each pair must share a family")
        groups.setdefault(key, []).append(row)
    units = list(groups.values())
    width = 2 if pair is not None else 1
    if any(len(unit) != width for unit in units):
        raise ValueError(
            "Each pair must be complete within the selected rows. Adjust --limit or group the source first"
        )
    if len(units) * width < 48:
        raise ValueError("Provide at least 48 unique examples")
    if family is not None:
        by_family = {}
        for key, rows in groups.items():
            by_family.setdefault(families[key], []).extend(rows)
        units = list(by_family.values())
        if len(units) < 5:
            raise ValueError("Supply at least five independent families")
    random.Random(seed).shuffle(units)

    def take(n):
        if family is None:
            return [row for _ in range(n) for row in units.pop()]
        # Whole families. teaching_rows is a minimum and can round up.
        out = []
        while len(out) < n * width:
            if not units:
                raise ValueError(
                    "Too few whole families. Add more families or reduce teaching_rows"
                )
            out.extend(units.pop())
        return out

    val = take(max(8 // width, sum(map(len, units)) // (6 * width)))
    test = take(len(val) // width)
    calibration = take(16 // width)
    maximum = min(256, sum(map(len, units)) - width)
    if (
        type(teaching_rows) is not int
        or not width <= teaching_rows <= maximum
        or teaching_rows % width
    ):
        raise ValueError(
            f"Use teaching_rows between {width} and {maximum} in multiples of {width}. "
            "Reserve discovery rows or increase the source limit."
        )
    lessons = take(teaching_rows // width)
    discover = [row for group in reversed(units) for row in group]
    if not discover:
        raise ValueError("Reserve a whole family for discovery")
    old = starter() if protect is None else copy.deepcopy(protect)
    result = {
        "discover": discover,
        "calibration": calibration,
        "lessons": lessons,
        "anchors": old["anchors"],
        "settings": dict(
            scoped=True,
            steps=24,
            lr=0.001,
            tokens=16,
            policy="replay",
            seed=seed,
            min_pairs=0.7 if pair is not None else 0,
        ),
    }
    for name, rows in (("validation", val), ("test", test)):
        result[name] = dict(old[name], target=rows)
    validate(result)
    return result


def from_source(
    source, *, download=False, split="train", subset=None, revision=None, **options
):
    """Accept local JSON(L), CSV, Parquet, Arrow saved datasets, or a Hub ID."""
    if str(source).startswith("hf://"):
        if not download:
            raise ValueError(
                "Hub reads require --download. Use a local file for offline preparation"
            )
        from datasets import load_dataset

        rows = load_dataset(
            str(source)[5:], name=subset, split=split, revision=revision, streaming=True
        )
        return prepare(rows, **options)
    if subset or revision or split != "train":
        raise ValueError("Use --subset, --revision and --split with hf:// only")
    path = Path(source)
    if path.is_dir():
        from datasets import load_from_disk, Dataset

        rows = load_from_disk(str(path))
        if not isinstance(rows, Dataset):
            raise ValueError("Save one dataset split with Dataset.save_to_disk")
        return prepare(rows, **options)
    if not path.is_file():
        raise FileNotFoundError("Use an existing path or hf://owner/dataset")
    if path.suffix == ".json":
        return prepare(read_json(path), **options)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        batches = pq.ParquetFile(path).iter_batches(batch_size=128)
        return prepare((r for batch in batches for r in batch.to_pylist()), **options)
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".csv":
            return prepare(csv.DictReader(f), **options)
        if path.suffix == ".jsonl":
            return prepare((json.loads(line) for line in f if line.strip()), **options)
    raise ValueError("Expected .jsonl, .csv, .json or .parquet")
