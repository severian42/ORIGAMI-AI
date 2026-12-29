"""Try bounded coding experience without a model or executing submitted source."""

from pathlib import Path
from tempfile import TemporaryDirectory
from origami import Draft, Evolve

# A closed registry of reviewed snippets, used instead of running arbitrary Python.
FULL = "def totals(x):\n    return [sum(x[i:i+3]) for i in range(0,len(x)-2,3)]"
TAIL = "def totals(x):\n    return [sum(x[i:i+3]) for i in range(0,len(x),3)]"
KNOWN = {
    FULL: lambda x: [sum(x[i : i + 3]) for i in range(0, len(x) - 2, 3)],
    TAIL: lambda x: [sum(x[i : i + 3]) for i in range(0, len(x), 3)],
}
PROBES = {"full": [1, 2, 3], "short": [9], "odd": [3, 4, 5, 6]}


def draft(label, remaining):
    # Replace this with bounded local generation and the actual inference cost.
    return Draft({"complete": FULL, "partial": TAIL}[label], tokens=0)


def investigate(app, key, read, check):
    return app.solve(
        key,
        ["complete", "partial"],
        family="sum-3",
        probes={k: len(v) for k, v in PROBES.items()},
        budget=4,
        draft=draft,
        predict=lambda src, keys: [KNOWN[src](PROBES[q]) for q in keys],
        observe=read,
        verify=check,
        evidence=key + "/review",
    )


def main():
    with TemporaryDirectory() as temp:
        path = Path(temp) / "memory.sqlite"
        app = Evolve.engineer(path, scope="billing/sandbox/v1")
        first = investigate(
            app,
            "invoices/v1",
            lambda q: {"full": [6], "short": [9], "odd": [12, 6]}[q],
            lambda src: (
                "pass" if KNOWN[src]([5, 2, 1, 7, 8]) == [8, 15] else "wrong_tail"
            ),
        )
        assert first["status"] == "verified" and first["observation"]["key"] == "short"
        app = Evolve.engineer(path, scope="billing/sandbox/v1")
        second = investigate(
            app,
            "returns/v1",
            lambda q: {"full": [6], "short": [], "odd": [12]}[q],
            lambda src: "pass" if KNOWN[src]([8, 2, 1, 9]) == [11] else "wrong_tail",
        )
        assert second["observation"]["from_history"]
        assert app.recall("invoices/v1") == TAIL and app.recall("returns/v1") == FULL
        print("Reused the question. The answers differ.")
        print(app.progress())
        app.workbench(Path(temp) / "progress.html")


if __name__ == "__main__":
    main()
