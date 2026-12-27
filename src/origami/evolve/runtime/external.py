"""External exact-text application checks, independent of qualification and promotion."""

from collections import Counter
from time import perf_counter
from ...learning.trainer import normalize
from ..job import _key, _name
from . import ledger, reporting


def validate(panel, *, seen=()):
    if (
        not isinstance(panel, dict)
        or set(panel) != {"schema", "cases"}
        or panel["schema"] != "origami.panel/1"
    ):
        raise ValueError("Expected origami.panel/1")
    cases = panel["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 4096:
        raise ValueError("Supply 1 to 4096 cases")
    ids = set()
    prompts = set(seen)
    required = None
    count = 0
    for row in cases:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "split", "fields"}
            or not _name(row["id"])
            or row["id"] in ids
            or not _name(row["split"])
            or not isinstance(row["fields"], dict)
        ):
            raise ValueError("Use unique case IDs, named splits and fields")
        ids.add(row["id"])
        fields = row["fields"]
        if required is None:
            required = reporting.names(list(fields))
        if set(required) != set(fields):
            raise ValueError("Require the same fields for each complete request")
        for name, record in fields.items():
            if (
                not isinstance(record, dict)
                or set(record) != {"prompt", "expected", "baseline"}
                or record["prompt"] is None
                or any(
                    v is not None
                    and (
                        not isinstance(v, str)
                        or not 0 < len(v.strip())
                        or len(v) > 32768
                    )
                    for v in record.values()
                )
            ):
                raise ValueError(
                    f"{row['id']} {name}: expected prompt, expected and baseline"
                )
            token = _key(("prompt", normalize(record["prompt"])))
            if token in prompts:
                raise ValueError(f"{row['id']} {name}: overlapping prompt")
            prompts.add(token)
            count += 1
            if count > 8192:
                raise ValueError("Limit the panel to 8192 requests")
    return required


def evaluate(runtime, course, panel):
    """Read only. Rows for unavailable routes are missing, never counted as abstentions."""
    start = perf_counter()
    with runtime.serve() as ask:
        runtime.verify(course)
        state, entries = ledger.load(runtime.root)
        run = _key([course.fingerprint, course.versions])
        if any(v["run"] != run for v in entries.values()):
            raise ValueError(
                "Use an isolated single-course runtime for external scoring"
            )
        seen = set().union(*(e["seen"] for e in entries.values()))
        seen.update(
            _key(("prompt", normalize(r["prompt"]))) for r in course.spec["protected"]
        )
        required = validate(panel, seen=seen)
        routes = reporting.coverage(state["active"], entries, required)
        rows = []
        for case in panel["cases"]:
            for name, field in case["fields"].items():
                prompt = [field["prompt"]]
                rows.append(
                    dict(
                        id=case["id"],
                        skill=name,
                        frozen=ask(None, prompt)[0],
                        active=(
                            ask(name, prompt)[0] if name in state["active"] else None
                        ),
                    )
                )
        record = dict(
            schema="origami.external/1",
            panel=_key(panel),
            course=course.fingerprint,
            readiness=routes,
            rows=rows,
            seconds=perf_counter() - start,
        )
        return dict(record, summary=score(panel, record))


def score(panel, record):
    """Recount a saved run with the original panel. No model or runtime needed."""
    required = validate(panel)
    if record["schema"] != "origami.external/1" or record["panel"] != _key(panel):
        raise ValueError("Wrong external panel")
    statuses = record["readiness"]["fields"]
    if set(statuses) != set(required):
        raise ValueError("Different route contract")
    if not isinstance(record["rows"], list) or any(
        not isinstance(r, dict) or set(r) != {"id", "skill", "frozen", "active"}
        for r in record["rows"]
    ):
        raise ValueError("Invalid saved rows")
    rows = {(r["id"], r["skill"]): r for r in record["rows"]}
    if len(rows) != len(record["rows"]) or len(rows) != len(required) * len(
        panel["cases"]
    ):
        raise ValueError("Expected one result per field per request")
    result = {}
    for arm in ("baseline", "frozen", "active"):
        totals = Counter()
        skills = {name: Counter() for name in required}
        splits = {}
        for case in panel["cases"]:
            split = splits.setdefault(case["split"], Counter())
            answers = []
            unknown = False
            for name, field in case["fields"].items():
                r = rows[case["id"], name]
                value = field["baseline"] if arm == "baseline" else r[arm]
                target = field["expected"]
                missing = arm == "active" and statuses[name]["status"] != "active"
                if value is not None and (not isinstance(value, str) or missing):
                    raise ValueError("Invalid field output")
                outcome = (
                    "unavailable"
                    if missing
                    else "withheld" if value is None else "answered"
                )
                unknown |= target is None
                if value is not None and target is not None:
                    correct = bool(value.strip()) and target.strip() == value.strip()
                else:
                    correct = not missing and target == value
                answers.append(correct)
                for c in (totals, skills[name], split):
                    c["requests"] += 1
                    c[outcome] += 1
                    c["known"] += int(target is not None)
                    c["correct"] += int(correct and target is not None)
                    c["wrong"] += int(not correct and value is not None)
                    c["unknown"] += int(target is None)
                    c["unknown_answered"] += int(target is None and value is not None)
                    c["unknown_withheld"] += int(target is None and correct)
            for c in (totals, split):
                c["workflows"] += 1
                c["all_fields_match"] += int(all(answers))
                c["answerable"] += int(not unknown)
                c["complete"] += int(not unknown and all(answers))
        for c in (totals, *skills.values(), *splits.values()):
            for k in ("unavailable", "withheld", "answered"):
                c.setdefault(k, 0)
        result[arm] = dict(totals=totals, fields=skills, splits=splits)
    return result
