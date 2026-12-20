"""Two independent continuous writes. Question text is downstream of both slots."""

import numpy as np
from .receiver import Receiver, Frame


def basis(values):
    x = np.asarray(values, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > 1).any()
    ):
        raise ValueError("Expected two scores per record, each in [0,1]")
    return np.maximum(0, 1 - abs(9 * x[..., None] - np.arange(10))).astype("f")


def synthesize(values, knots):
    k = np.asarray(knots)
    if (
        k.shape != (2, 10, 2048)
        or not np.isfinite(k).all()
        or np.max(np.linalg.norm(k, axis=-1)) > 1.6001
    ):
        raise ValueError("Invalid calibration")
    return np.einsum("bsj,sjh->bsh", basis(values), k).astype("f")


class CurveReader(Receiver):
    def query(self, question, digits=None):
        if (
            not isinstance(question, str)
            or not question.strip()
            or "<|" in question
            or "|>" in question
            or len(question) > 400
        ):
            raise ValueError("Supply a short plain question")
        v = "??" if digits is None else "".join(map(str, digits))
        if digits is not None and (
            len(v) != 2 or not all(c in "0123456789" for c in v)
        ):
            raise ValueError("Two digits required")
        ids = self.encode(self.bos + "Similarity scores (0 to 9). A = ")
        i = len(ids)
        ids.append(self.single(v[0]))
        ids.extend(self.encode(", B = "))
        j = len(ids)
        ids.append(self.single(v[1]))
        ids.extend(self.encode(".\n" + question.strip() + " Reply Yes or No.\nAnswer:"))
        if len(ids) > 160:
            raise ValueError("Query too long")
        return Frame(tuple(ids), (i, j))

    def anchors(self):
        # A single numeric replacement, other slot held neutral.
        mx = self.mx
        f = self.query("OK?")
        frames = []
        for s in f.slots:
            for i in range(10):
                ids = list(f.tokens)
                ids[s] = self.single(str(i))
                frames.append(Frame(tuple(ids), f.slots))
        h, _, _ = self.prefix([f] + frames)

        def norm(t):
            x = t.astype(mx.float32)
            return x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-12)

        a = mx.stack(
            [
                norm(h[j * 10 + 1 : j * 10 + 11, s]) - norm(h[0, s])
                for j, s in enumerate(f.slots)
            ]
        )
        a = a / mx.maximum(1.0, mx.sqrt(mx.sum(a * a, axis=-1, keepdims=True)) / 1.6)
        self.engine.sync(a)
        return np.array(a)

    def run(self, frames, edits=None):
        if not frames:
            raise ValueError("Empty question set")
        if edits is not None and (
            edits.shape != (len(frames), 2, 2048)
            or not np.isfinite(edits).all()
            or np.linalg.norm(edits, axis=2).max() > 1.6001
        ):
            raise ValueError("Invalid edits")
        mx = self.mx
        rows = sorted(range(len(frames)), key=lambda j: len(frames[j].tokens))
        out = np.empty((len(rows), 5))
        while rows:
            n = min(40, len(rows), 1536 // len(frames[rows[-1]].tokens))
            ix = rows[-n:]
            del rows[-n:]
            h, s, e = self.prefix([frames[j] for j in ix])
            if edits is not None:
                h = self.write(h, s, mx.array(edits[ix]))
            z = self.logits(h, e)
            self.work["emissions"] += n
            self.work["suffix"] += n * h.shape[1]
            out_i = mx.stack(
                [
                    mx.argmax(z, axis=-1).astype(mx.float32),
                    z[:, self.yesno[0]],
                    z[:, self.yesno[1]],
                    mx.max(z, axis=1),
                    mx.logsumexp(z, axis=1),
                ],
                axis=-1,
            )
            self.engine.sync(out_i)
            out[ix] = np.asarray(out_i)
        if not np.isfinite(out).all():
            raise ArithmeticError("Non-finite readout")
        return out

    def ask_many(self, values, questions, knots=None, text=False):
        q = tuple(questions)
        if not q or isinstance(questions, str):
            raise ValueError("Expected a sequence of questions")
        # Estimate once. Calculate the intervention before examining the questions.
        if text:
            basis(values)
            frames = [
                self.query(s, d)
                for d in np.rint(9 * np.asarray(values)).astype(int)
                for s in q
            ]
            edits = None
        else:
            edits = (
                None
                if knots is None
                else np.repeat(synthesize(values, knots), len(q), axis=0)
            )
            frames = [self.query(s) for s in q] * len(values)
        return self.run(frames, edits).reshape(len(values), len(q), 5)
