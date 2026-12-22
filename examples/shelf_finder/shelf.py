"""Find plausible items in a small lending inventory. Offline, staff-facing only."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent

IGNORE = set(
    """a an the and i my you we me this these that can could do does is it are
  how what where to for if would with of on off at in by as some have from into our them
  need want help borrow please looking lend something there get any""".split()
)


def read_csv(path, columns, limit=256):
    with open(path, encoding="utf-8-sig", newline="") as f:
        source = csv.DictReader(f)
        if source.fieldnames != columns.split():
            raise ValueError(f"{path} needs exactly these columns in order: {columns}")
        rows = []
        for row in source:
            if (
                len(rows) >= limit
                or None in row
                or any(not v or not v.strip() or len(v) > 300 for v in row.values())
            ):
                raise ValueError(
                    f"Bad or oversized input at {path} line {source.line_num}"
                )
            rows.append({k: v.strip() for k, v in row.items()})
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def inventory(path):
    items = read_csv(path, "id title shelf use example")
    ids = {r["id"] for r in items}
    if "-" in ids or len(ids) != len(items) or len(ids) < 3:
        raise ValueError("Need 3–256 distinct item IDs, excluding '-'")
    return items


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def descriptions(items):
    return [f"{r['title']}. {r['use']} {r['example']}" for r in items]


def features(text, chars):
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in IGNORE]
    if not chars:
        return Counter(words)
    return Counter(
        w[i : i + n]
        for word in words
        for w in [" " + word + " "]
        for n in (3, 4)
        for i in range(len(w) - n + 1)
    )


def lexical(items, requests, chars):
    docs = [features(t, chars) for t in descriptions(items)]
    df = Counter(term for doc in docs for term in doc)
    idf = {
        term: math.log((1 + len(docs)) / (1 + count)) + 1 for term, count in df.items()
    }

    def norm(doc):
        weights = {
            term: (1 + math.log(count)) * idf[term]
            for term, count in doc.items()
            if term in idf
        }
        size = math.sqrt(sum(w * w for w in weights.values()))
        return {k: w / size for k, w in weights.items()}

    index = list(map(norm, docs))
    queries = [norm(features(q, chars)) for q in requests]
    return np.array(
        [[sum(w * d.get(k, 0.0) for k, w in q.items()) for d in index] for q in queries]
    )


def measured_layers(session, requested=None):
    """Depths are model-specific. Asking the session costs no model forward pass."""
    available = session.layers
    if requested is None:
        return available
    if not requested or any(layer not in available for layer in requested):
        raise ValueError(f"Choose from the measured layers {available}")
    return tuple(dict.fromkeys(requested))


def check_model(session, cfg):
    if cfg["profile"] != session.profile:
        raise ValueError("Different checkpoint or runtime. Refit with evaluate.py fit.")
    measured_layers(session, [cfg["layer"]])


def request_key(request):
    return hashlib.sha256(request.strip().casefold().encode()).hexdigest()


def semantic(session, items, requests, layer):
    def encode(texts):
        return np.concatenate(
            [
                session.states(texts[i : i + 16], pooled=True, layer=layer)
                for i in range(0, len(texts), 16)
            ]
        ).astype(float)

    docs = encode(descriptions(items))
    center = docs.mean(axis=0)

    def normalize(x):
        x = x - center
        if not np.isfinite(x).all():
            raise ValueError("Invalid model states")
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)

    return normalize(encode(requests)) @ normalize(docs).T


def scores(items, requests, cfg, model, *, download=False):
    w = cfg["char_weight"]
    lex = (1 - w) * lexical(items, requests, False) + w * lexical(items, requests, True)
    choice = cfg["default"]
    if model and choice != "lexical":
        try:
            from origami import from_pretrained

            with from_pretrained(
                str(model), backend="hf", device="cpu", download=download
            ) as session:
                check_model(session, cfg)
                sem = semantic(session, items, requests, cfg["layer"])
            alpha = cfg[choice]["semantic_weight"]
            return choice, (1 - alpha) * lex + alpha * sem
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(
                f"Model unavailable ({exc}), falling back to lexical.", file=sys.stderr
            )
    return "lexical", lex


def shortlist(items, values, cutoff):
    if not np.isfinite(values).all() or max(values) < cutoff or max(values) <= 0:
        return []
    return [items[i] for i in np.argsort(-values, kind="stable")[:3] if values[i] > 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", nargs="*", help="Quote each project description")
    parser.add_argument(
        "--brief", action="store_true", help="Show compact shelf locations"
    )
    parser.add_argument(
        "--stdin", action="store_true", help="Read requests one per line"
    )
    parser.add_argument("--catalog", default=HERE / "catalog.csv")
    parser.add_argument("--config", default=HERE / "policy.json")
    parser.add_argument(
        "--model", help="Local dense checkpoint folder or cached HF alias"
    )
    parser.add_argument(
        "--download", action="store_true", help="Allow a Hub download for --model"
    )
    parser.add_argument("--method", choices=["lexical", "hybrid", "semantic"])
    args = parser.parse_args()
    if args.stdin:
        if args.request:
            parser.error("Use either --stdin or positional requests")
        for _ in range(129):
            line = sys.stdin.readline(302)
            if not line:
                break
            args.request.append(line.rstrip("\r\n"))
    if not 1 <= len(args.request) <= 128 or any(
        not q.strip() or len(q) > 300 for q in args.request
    ):
        parser.error("Supply 1–128 requests of 1–300 characters each")
    items = inventory(args.catalog)
    cfg = json.loads(Path(args.config).read_text())
    if cfg["catalog"] != digest(items):
        parser.error(
            "Catalog differs from calibration. Run evaluate.py fit for this inventory."
        )
    if args.method:
        cfg["default"] = args.method
    if args.download and not args.model:
        parser.error("--download needs --model")
    if args.method in ("semantic", "hybrid") and not args.model:
        parser.error("Supply --model for a model-based search")
    name, matrix = scores(items, args.request, cfg, args.model, download=args.download)
    for q, row in zip(args.request, matrix, strict=True):
        matches = shortlist(items, row, cfg[name]["cutoff"])
        if args.brief:
            print(f"[{name}] {q}")
            if matches:
                for item in matches:
                    print(f"  {item['shelf']}  {item['title']} — {item['use']}")
            else:
                print("  Ask staff. No close match.")
            continue
        print(
            json.dumps(
                dict(
                    request=q,
                    method=name,
                    action="inspect" if matches else "ask staff",
                    shortlist=matches,
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        sys.exit(f"Shelf Finder stopped. {exc}")
