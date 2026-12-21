"""Rebuild the two-model teaching fixture on PyTorch or compare two cached SmolLM2 sizes on MLX."""

import json
from pathlib import Path
import argparse
from tempfile import TemporaryDirectory

import origami


def record(suite, checkpoint, backend):
    with origami.autonomous(
        checkpoint, backend=backend, device="cpu" if backend == "hf" else "auto"
    ) as bot:
        report = suite.run(bot)
    # Verify the full trace before selecting the fields needed for the replay.
    with TemporaryDirectory() as folder:
        path = report.save(Path(folder) / "trace.json")
        rows = suite.verify(path).inspect()["rows"]
        raw = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for row, decision in zip(rows, raw["results"], strict=True):
        trace = decision["reflection"]["trace"]
        result.append(
            dict(
                case=row["id"],
                order=trace["candidates"],
                first=row["first_read"],
                mean=row["balanced"],
                calibrated=row["calibrated"],
                edited=row["edited_native"],
                proposal=row["proposal"],
                review=row["review"],
                answer=row["answer"],
                layer=trace.get("layer"),
                restored=trace.get("restored"),
                reads=row["work"]["prefills"],
            )
        )
    return result


def main(output, backend="hf"):
    source = Path(__file__).with_name("refunds.json")
    contract = json.loads(source.read_text(encoding="utf-8"))
    suite = origami.AcceptanceSuite.load(source)
    fixture = dict(
        contract=contract,
        runs={
            name: record(suite, name, backend)
            for name in ("smollm2", "qwen2.5" if backend == "hf" else "smollm2-135m")
        },
    )
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(fixture, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("--backend", choices=["hf", "mlx"], default="hf")
    a = p.parse_args()
    main(a.output, a.backend)
