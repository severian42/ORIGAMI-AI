"""Run offline with the base package. No model or remote data required."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from origami import Draft, Evolve, EvolveJob


def dates(directory):
    # The same string means two dates. The issuer's prior statement tells us
    # how it formats a known February date. The ledger checks a DIFFERENT date.
    statements = {
        "A": {"same": "04/04", "feb": "03/02"},
        "B": {"same": "04/04", "feb": "02/03"},
    }
    ledger = {"A": "2026-05-07", "B": "2026-07-05"}
    cases = [
        {"id": issuer, "issuer": issuer, "date": "07/05/2026"} for issuer in statements
    ]
    formats = {"day-first": "%d/%m/%Y", "month-first": "%m/%d/%Y"}

    def predict(request, rule, keys):
        # These are what each interpretation predicts, not measured labels.
        date = {"same": datetime(2026, 4, 4), "feb": datetime(2026, 2, 3)}
        return [date[k].strftime(formats[rule])[:5] for k in keys]

    def verify(row, rule):
        value = datetime.strptime(row["date"], formats[rule]).date().isoformat()
        return "pass" if ledger[row["issuer"]] == value else "wrong_date"

    path = directory / "dates.sqlite"
    book = Evolve.task(path, scope="statement-import/v1/ledger-v1")
    result = book.run(
        cases,
        request=["issuer", "date"],
        choices=list(formats),
        family="date-order",
        # Predefined candidates require no model tokens.
        generate=lambda request, rule, left: Draft(rule, tokens=0),
        probes={"same": 1, "feb": 1},
        predict=predict,
        observe=lambda x, key: statements[x["issuer"]][key],
        verify=verify,
    )
    assert result["ok"]
    first, second = result["results"]
    assert second["observation"]["from_history"]
    print("Date order", first["source"], second["source"])
    print(
        "Candidate evaluations",
        first["cost"]["predictions"],
        second["cost"]["predictions"],
    )

    # Restart and check a third date, never used by the selector or verifier.
    other = {"A": "2026-06-09", "B": "2026-09-06"}

    def audit(key, rule):
        value = datetime.strptime("09/06/2026", formats[rule]).date().isoformat()
        return "pass" if other[key] == value else "failed"

    reopened = Evolve.task(path, scope="statement-import/v1/ledger-v1")
    assert reopened.replay(audit, required=list(other))["ok"]
    return reopened


def extraction(directory):
    session = Evolve.task(directory / "orders.sqlite", scope="extract/parser-v2")
    rows = [{"id": 8, "note": "Pack three", "record": {"quantity": 3}}]
    result = session.run(
        rows,
        request="note",
        target="record",
        generate=lambda x, c, n: Draft(
            '```json\n{"quantity": 3}\n```', 12, cached=True
        ),
        decode="json_fenced",
        audit=True,
    )
    assert result["ok"] and session.recall("8") is None
    print(
        "Verified on audit", result["passed"], "retained", session.progress()["active"]
    )


def teaching_job(directory):
    # A fixture of prior model answers and separate reviewed labels.
    # Interleaving the pairs is intentional. Job input needs adjacent pairs.
    cases = [
        ("r1", "coat", "My coat is too large. Send a smaller one.", "exchange"),
        ("r2", "boot", "Return my boots for store credit.", "credit"),
        ("r3", "coat", "Put the coat refund on a gift card.", "credit"),
        ("r4", "boot", "I need these boots in a different size.", "exchange"),
    ]
    prior = {
        "My coat is too large. Send a smaller one.": "exchange",
        "Return my boots for store credit.": "credit",
        "Put the coat refund on a gift card.": "credit",
        "I need these boots in a different size.": "exchange",
    }
    rows = [dict(id=k, group=g, input=x, label=y) for k, g, x, y in cases]
    book = Evolve.task(directory / "returns.sqlite", scope="returns/fixture-v1")
    report = book.run(
        rows,
        target="label",
        group="group",
        generate=lambda text, choice, left: Draft(prior[text], 1, cached=True),
    )
    if not report["ok"]:
        raise RuntimeError("Review the failed practice cases")
    teach = book.training_rows(
        {r["id"]: r["input"] for r in rows},
        pairs={r["id"]: r["group"] for r in rows},
        skill="returns",
    )

    # Humans supplied separate selection, test and old-capability panels.
    # The task session cannot generate or certify these from practice.
    def panel(role, group, a, b):
        skill = None if role == "protected" else "returns"
        return [
            dict(role=role, skill=skill, group=group, prompt=x, answer=y)
            for x, y in (a, b)
        ]

    dev = panel(
        "dev",
        "scarf",
        ("Swap my scarf for another color.", "exchange"),
        ("Save the value of the scarf on my account.", "credit"),
    )
    test = panel(
        "test",
        "gloves",
        ("May I get these gloves in medium instead?", "exchange"),
        ("Apply my glove refund to a later purchase.", "credit"),
    )
    protected = panel(
        "protected",
        "copy",
        ("Copy the parcel code PX3.", "PX3"),
        ("Copy the parcel code PX4.", "PX4"),
    )
    job = EvolveJob.from_rows(
        teach + dev + test + protected, kinds={"returns": "exact"}
    )
    print("Prepared teaching rows", len(teach), "training started", False)
    return job


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        dates(Path(tmp))
        extraction(Path(tmp))
        teaching_job(Path(tmp))
