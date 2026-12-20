"""Split at a residual layer. Each site sees only its own local displacement."""

from dataclasses import dataclass
import numpy as np
from .native import Native

QUESTIONS = (
    ("Are the numbers the same?", "Are the numbers different?"),
    ("Do the two desks agree?", "Do the two desks disagree?"),
    (
        "Did both desks select the same number?",
        "Did the desks select different numbers?",
    ),
)


@dataclass(frozen=True)
class Frame:
    tokens: tuple
    slots: tuple


class Receiver(Native):
    def frame(self, opposite=False, form=0, context=None, task="intent", style=0):
        if task not in ("intent", "emotion"):
            raise ValueError("Expected intent or emotion")
        p = self.bos
        if context is not None:
            if len(context) != 2:
                raise ValueError("Supply two desks")
            p += f"At each desk, choose the example closest in {task} to the request.\n"
            for tag, desk in zip("AB", context):
                p += f"Desk {tag}\nRequest: {desk.request}\n1: {desk.first}\n2: {desk.second}\n"
        if style == 1:
            tail = (
                "Are the two matching example numbers the same?"
                if not opposite
                else "Are the two matching example numbers different?"
            )
            ids = self.encode(p + tail + " Reply Yes or No.\nAnswer:")
            slots = ()
        elif style == 2:
            from ..integrated.chat import chat

            text = (
                p[len(self.bos) :]
                + "Compare your two choices. "
                + QUESTIONS[form][opposite]
                + " Reply Yes or No."
            )
            ids = self.encode(
                (self.bos if self.kind == "smol" else "")
                + chat(self.engine.kind, text)
                + "Answer:"
            )
            slots = ()
        elif style == 0:
            ids = self.encode(p + "Desk A chose number")
            slots = [len(ids)]
            ids += [self.single("?")] + self.encode(". Desk B chose number")
            slots.append(len(ids))
            ids += [self.single("?")] + self.encode(". The numbers are unknown")
            ids += self.encode(
                ".\n" + QUESTIONS[form][opposite] + " Reply Yes or No.\nAnswer:"
            )
        else:
            raise ValueError("Invalid format")
        if len(ids) > 512:
            raise ValueError("Shorten the combined context to 512 tokens")
        return Frame(tuple(ids), tuple(slots))

    def prefix(self, frames):
        mx = self.mx
        w = max(len(f.tokens) for f in frames)
        if len(frames) * w > 2048:
            raise ValueError("Batch exceeds 2048 padded positions")
        ids = mx.array([f.tokens + (0,) * (w - len(f.tokens)) for f in frames])
        slots = mx.array([f.slots for f in frames])
        end = mx.array([len(f.tokens) - 1 for f in frames])
        self.work["reader"] += len(frames) * w
        return self.through(self.embed(ids), 0, self.depth), slots, end

    def write(self, h, slots, delta):
        mx = self.mx
        if slots.shape[1] != 2 or delta.shape != (len(h), 2, h.shape[-1]):
            raise ValueError("Two separate site edits required")
        row = mx.arange(len(h))[:, None]
        old = h[row, slots].astype(mx.float32)
        length = mx.sqrt(mx.sum(old * old, axis=-1, keepdims=True) + 1e-12)
        vec = old / length + delta
        updated = (
            length * vec * mx.rsqrt(mx.sum(vec * vec, axis=-1, keepdims=True) + 1e-12)
        )
        new = mx.where(mx.sum(delta * delta, axis=-1, keepdims=True) > 0, updated, old)
        for j in range(2):
            hit = mx.arange(h.shape[1])[None, :] == slots[:, j, None]
            h = mx.where(hit[:, :, None], new[:, j : j + 1].astype(h.dtype), h)
        return h

    def logits(self, h, end):
        mx = self.mx
        after = self.through(h, self.depth, self.L)
        final = self.norm(after[mx.arange(len(h)), end])
        return self.embed.as_linear(final).astype(mx.float32)

    def emit(self, frames, levels=None, writer=None):
        """Return greedy tokens and diagnostics. No score remapping or masking."""
        mx = self.mx
        if levels is not None:
            levels = np.asarray(levels, np.float32)
            writer = np.asarray(writer, np.float32)
            if (
                levels.shape != (len(frames), 2)
                or not np.isfinite(levels).all()
                or np.max(abs(levels)) > 1
                or writer.shape != (2, 2048)
                or not np.isfinite(writer).all()
                or np.linalg.norm(writer, axis=1).max() > 1.6001
            ):
                raise ValueError("Invalid or unbounded intervention")
        order = sorted(range(len(frames)), key=lambda i: len(frames[i].tokens))
        out = np.empty((len(frames), 5), np.float64)
        while order:
            n = min(40, 1536 // len(frames[order[-1]].tokens), len(order))
            ids = order[-n:]
            del order[-n:]
            h, s, e = self.prefix([frames[i] for i in ids])
            if levels is not None:
                h = self.write(
                    h, s, mx.array(levels[ids, :, None]) * mx.array(writer)[None]
                )
            z = self.logits(h, e)
            self.work["emissions"] += n
            self.work["suffix"] += n * h.shape[1]
            best = mx.argmax(z, axis=1)
            pair = z[:, mx.array(self.yesno)]
            score = mx.stack(
                [
                    best.astype(mx.float32),
                    pair[:, 0],
                    pair[:, 1],
                    mx.max(z, axis=1),
                    mx.logsumexp(z, axis=1),
                ],
                axis=-1,
            )
            self.engine.sync(score)
            out[ids] = np.asarray(score)
        if not np.isfinite(out).all():
            raise ArithmeticError("Non-finite readout")
        return out
