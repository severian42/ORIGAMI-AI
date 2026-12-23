"""A small text-only LFM3-Omni exercise. These are invented inventory records."""


def omni_prompt(text):
    """One text-only non-thinking user turn. Pair with stop='eos' in Evolve."""
    if (
        not isinstance(text, str)
        or not text.strip()
        or "<|" in text
        or "<think>" in text
        or "</think>" in text
    ):
        raise ValueError("Use a plain user message without chat markers")
    return (
        "<|startoftext|><|im_start|>user\n"
        + text
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def omni_lesson():
    """Teach a local stock code. Split by wording, protect arithmetic and copying."""

    def stock(prefix, phrase, start, n):
        return [
            dict(
                prompt=omni_prompt(
                    f"Inventory {prefix}{i:02d}. {phrase.format(status)}. Return just the depot code."
                ),
                answer=answer,
                pair=prefix + str(i),
            )
            for i in range(start, start + n)
            for status, answer in [("empty", "RED"), ("full", "BLUE")]
        ]

    def sums(start, n):
        return [
            dict(
                prompt=omni_prompt(f"Only the number. What is {i} + {j}?"),
                answer=str(i + j),
                pair=f"sum{i}",
            )
            for i in range(start, start + n)
            for j in (2, 3)
        ]

    def copy(start, n):
        return [
            dict(
                prompt=omni_prompt(f"Repeat just this word: {word}"),
                answer=word,
                pair=f"copy{i}",
            )
            for i, words in enumerate(
                [
                    ("lemon", "pear"),
                    ("cat", "dog"),
                    ("salt", "sugar"),
                    ("winter", "summer"),
                    ("river", "lake"),
                    ("rain", "sun"),
                    ("earth", "moon"),
                    ("paper", "ink"),
                    ("coffee", "tea"),
                    ("grass", "tree"),
                    ("boat", "ship"),
                    ("apple", "orange"),
                ][start : start + n],
                start,
            )
            for word in words
        ]

    return dict(
        settings=dict(
            lr=0.0005,
            steps=16,
            rounds=2,
            tokens=6,
            stop="eos",
            scoped=True,
            rehearsal="adaptive",
            counterfactual=0.2,
            step_projection=True,
            candidates=2,
        ),
        lessons=stock("L", "The bin is {}", 10, 8)
        + stock("K", "Current box status: {}", 20, 8),
        discover=stock("D", "Container is {}", 30, 8),
        calibration=stock("C", "Shelf status: {}", 40, 8),
        anchors=sums(1, 4) + copy(0, 4),
        validation=dict(
            target=stock("V", "The crate is {}", 50, 6),
            math=sums(5, 4),
            copy=copy(4, 4),
        ),
        test=dict(
            target=stock("T", "We found the tray {}", 60, 12),
            math=sums(9, 4),
            copy=copy(8, 4),
        ),
    )
