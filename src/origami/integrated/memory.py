"""A local evidence store. Rank before seeing candidate answers."""

import json, re, math
from pathlib import Path
from collections import Counter
import numpy as np

STOP = set(
    "a an and as at by for from he her him his in is it its of on or she that the their them they this to was were what when where which who whom why with would do does did has have had can could i you your my are how about".split()
)


def words(text):
    return [w for w in re.findall(r"[^\W_]+", text.casefold()) if w not in STOP]


class Memory:
    """Each string is one passage. Document IDs are insertion indices. No network access."""

    @staticmethod
    def skills(model):
        """Open a local model's revision history without reading document memory."""
        from ..unified import LocalModel
        if not isinstance(model, LocalModel):
            raise TypeError("Use Model.load first")
        return model.memory

    def __init__(self, documents=()):
        if isinstance(documents, (str, bytes)):
            raise TypeError("Supply a list of passages")
        self._docs = []
        for doc in documents:
            self.add(doc)

    @property
    def documents(self):
        return tuple(self._docs)

    def __len__(self):
        return len(self._docs)

    def add(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Expected nonempty passage")
        self._docs.append(text)
        self._cache = None
        return len(self) - 1

    def save(self, path):
        with Path(path).open("x", encoding="utf8") as f:
            json.dump(self._docs, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf8")))

    def _index(self):
        if self._cache is None:
            terms = [Counter(words(doc)) for doc in self._docs]
            df = Counter(w for row in terms for w in row)
            idf = {w: math.log((len(self) + 1) / (n + 0.5)) for w, n in df.items()}
            self._cache = (
                terms,
                idf,
                sum(sum(row.values()) for row in terms) / len(terms) or 1.0,
            )
        return self._cache

    def retrieve(self, query, k=3, method="relational"):
        """Return ranked IDs, text and paths. We preserve document order for full and time-sensitive views."""
        if method not in (
            "full",
            "bm25",
            "graph",
            "expand",
            "relational",
            "broken",
            "none",
        ):
            raise ValueError("Unknown retrieval method")
        if k < 1:
            raise ValueError("k must be positive")
        if not self or method == "none":
            return []

        def item(i, path, score):
            return dict(
                id=int(i),
                text=self._docs[i],
                path=list(map(int, path)),
                score=float(score),
            )

        if method == "full":
            return [item(i, [i], 0.0) for i in range(len(self))]
        terms, idf, avg = self._index()
        q = set(words(query))

        def score(row):
            return sum(
                idf[w]
                * row[w]
                * 2.2
                / (row[w] + 1.2 * (0.25 + 0.75 * sum(row.values()) / avg))
                for w in sorted(q & row.keys())
            )

        b = np.array([score(row) for row in terms])
        order = np.argsort(-b, kind="stable").tolist()
        if method == "bm25" or b.max() == 0:
            return [item(i, [i], b[i]) for i in order[:k]]
        # Bound pair search for large stores. Expand high-scoring seeds through shared terms.
        pool = list(dict.fromkeys(order[: min(len(order), max(k, 32))]))
        seeds = pool[:8]
        novel = set().union(*(terms[i].keys() for i in seeds)) - q
        extras = sorted(
            range(len(self)),
            key=lambda j: -sum(idf[w] ** 2 for w in sorted(novel & terms[j].keys())),
        )
        pool = list(dict.fromkeys(pool + extras[:64]))
        if method == "expand":
            # Conventional pseudo-relevance feedback on the highest scoring passage.
            anchor = order[0]
            feedback = terms[anchor].keys() - q
            scores = {
                j: b[j] + sum(idf[w] ** 2 for w in sorted(terms[j].keys() & feedback))
                for j in pool
                if j != anchor
            }
            return [item(anchor, [anchor], b[anchor])] + [
                item(j, [j], scores[j])
                for j in sorted(scores, key=scores.get, reverse=True)[: k - 1]
            ]
        if method == "graph":
            # Personalized walk on independently constructed cosine TF-IDF graph
            norm = np.array(
                [
                    math.sqrt(sum((n * idf[w]) ** 2 for w, n in terms[i].items()))
                    for i in pool
                ]
            )
            W = np.array(
                [
                    [
                        sum(
                            terms[i][w] * terms[j][w] * idf[w] ** 2
                            for w in sorted(terms[i].keys() & terms[j].keys())
                        )
                        for j in pool
                    ]
                    for i in pool
                ]
            )
            W = W / np.maximum(1e-12, np.outer(norm, norm))
            np.fill_diagonal(W, 0.0)
            W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
            prior = b[pool] / b[pool].sum()
            p = prior
            for _ in range(8):
                p = 0.35 * prior + 0.65 * p @ W
            return [
                item(pool[i], [pool[i]], p[i])
                for i in np.argsort(-p, kind="stable")[:k]
            ]
        # Seek complementary evidence. Split query support across records, join on rare
        # non-query terms, penalize duplicated support and reward completing the query.
        ids = []
        out = []
        covered = set()
        for _ in range(min(len(pool), k)):

            def evaluate(j):
                row = terms[j]
                fresh = sum(idf[w] for w in sorted((q & row.keys()) - covered))
                gain = 0.22 * b[j] + fresh
                path = [j]
                for i in ids:
                    idx = (i + 1) % len(self) if method == "broken" else i
                    bridge = (terms[idx].keys() & row.keys()) - q
                    strength = max((idf[w] for w in bridge), default=0.0)
                    v = 0.22 * b[j] + fresh + strength * (0.9 + 1.75 * bool(fresh))
                    if v > gain:
                        gain = v
                        path = [i, j]
                return gain, path

            eligible = [j for j in pool if j not in ids]
            j = max(eligible, key=lambda a: evaluate(a)[0])
            v, path = evaluate(j)
            ids.append(j)
            covered.update(terms[j])
            out.append(item(j, path, v))
        return out
