"""Re-create the 7.1 teaching maps and frozen books from verified training data."""

from pathlib import Path
import sys
from origami import LatentComposer, RelationalOperator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "operators71"))
from design import triples, read


def fit(base, backend, model, path):
    dest = base / "sources" / backend / model
    dest.mkdir(parents=True, exist_ok=False)
    root = base / "sources/panel71"
    with LatentComposer(path, backend=backend) as m:
        for panel in ("0", "1"):
            for field, series in read(root, panel + "skill").items():
                pairs = [(g[i], g[i + 1]) for g in series for i in range(0, len(g), 2)]
                checked = set(pairs)
                m.fit(panel + field, pairs, verify=lambda a, b: (a, b) in checked)
                m.save_skill(panel + field, dest / (panel + field + ".safetensors"))
            for world in ("0", "1"):
                tag = panel + world
                op = RelationalOperator(
                    m, *[panel + k for k in ("left", "right", "destination")]
                )
                obs = triples(root, tag)
                book = set(obs)
                op.fit(
                    obs,
                    verify=lambda *r: r in book,
                    rank=3,
                    ridge=0.08 if model == "qwen" else 1.0,
                    shrink=0.015,
                    refine=3,
                )
                op.save(dest / (model + tag + ".safetensors"))


if __name__ == "__main__":
    base, backend, q, s = sys.argv[1:]
    if backend == "mlx":
        import mlx.core as mx

        mx.set_cache_limit(256 * 1024**2)
    for name, path in zip(("qwen", "smol"), (q, s)):
        fit(Path(base), backend, name, path)
