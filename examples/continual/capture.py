from origami.benchmark.panel import prepare_panel, partition, rows
from origami.benchmark.data import encode
from origami.learning.capture import Backbone, identity
from pathlib import Path
from tokenizers import Tokenizer
import json, numpy as np, argparse

parser = argparse.ArgumentParser()
parser.add_argument("panel", type=Path)
parser.add_argument("--device", default="auto")
parser.add_argument("--download", action="store_true")
parser.add_argument("--small", action="store_true")
args = parser.parse_args()
name = "small" if args.small else "model"
root = prepare_panel(args.panel, download=args.download, backbone=name)
tasks = ["sst2", "mrpc", "rte", "copa"]
split = partition(root, 1452)
tok = Tokenizer.from_file(str(root / name / "tokenizer.json"))
m = Backbone(root / name, device=args.device)
print(m.work, flush=True)
p = Path("records")
p.mkdir()
(p / "split.json").write_text(json.dumps(split))
seen = set()
for part in ["fit", "dev", "validation"]:
    for task in tasks:
        vs = part == "validation"
        rec = rows(root, task, vs, blind=vs)
        if not vs:
            rec = [rec[i] for i in split[task][part]]
        items, ids = encode(tok, task, rec)
        assert ids.tolist() == m.labels
        for q in items:
            for s in q:
                k = identity(s)
                if part != "validation":
                    assert k not in seen
                seen.add(k)
        x, h = m.capture(items)
        np.savez(
            p / f"{task}-{part}.npz",
            x=x,
            h=h,
            ids=np.array([r["idx"] for r in rec]),
            y=np.array([] if vs else [r["label"] for r in rec]),
            key=np.array([[identity(s) for s in q] for q in items]),
        )
        np.savez(
            p / "model.npz",
            scale=m.scale,
            head=m.head,
            profile=m.profile,
            eps=m.eps,
            labels=m.labels,
        )
        (p / "work.json").write_text(json.dumps(m.work))
        print(task, part, len(items), m.work, flush=True)
