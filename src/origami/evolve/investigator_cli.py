"""Offline JSON interface to the bounded investigator."""

import argparse, json
from pathlib import Path
from .investigator import Investigator


def main(argv=None):
    p = argparse.ArgumentParser(prog="origami investigate", description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("demo", help="Identify which records a local report retains")
    query = sub.add_parser(
        "lists", help="Read a JSON list of known integer input/output examples"
    )
    query.add_argument("file", type=Path)
    query.add_argument("--budget", type=int, default=12)
    query.add_argument("--queries", type=int, default=4)
    args = p.parse_args(argv)
    if args.mode == "demo":
        task = Investigator(
            {
                "expand": {"duplicate": [2, 2], "missing": []},
                "keep": {"duplicate": [2, 2], "missing": [1]},
                "filter": {"duplicate": [2], "missing": []},
            }
        )

        # Stand-in for a trusted legacy report, independent of the profile table.
        def report(key):
            x, y = {"duplicate": ([2], [2, 2]), "missing": ([1], [2])}[key]
            return [k for k in x for _ in range(max(1, y.count(k)))]

        result = task.run(report)
    else:
        try:
            if not args.file.is_file():
                raise ValueError("Expected a regular file")
            with args.file.open("rb") as stream:
                raw = stream.read(65537)
            if len(raw) > 65536:
                raise ValueError("Maximum file size is 65536 bytes")
            result = Investigator.lists(
                json.loads(raw.decode("utf-8")), budget=args.budget, max_queries=args.queries
            )
        except (ValueError, OSError, RecursionError) as exc:
            p.error(str(exc))
    record = result.report()
    question = result.ask()
    if question:
        record.update(
            next_input=result.probe(question.key),
            cost=question.cost,
            predictions=result.predictions(question.key),
        )
    if result.candidate():
        record["unverified_python"] = result.candidate()
    print(json.dumps(record, indent=2))
    return 0 if result.status in ("identified", "needs_evidence") else 2
