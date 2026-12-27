"""Minimal trusted-label example. A small fixture is for behavior, not calibration quality."""

from origami import RelationCase, SemanticEquivalence
import argparse


def sample():
    def lesson(v, w, n):
        def case(q):
            return RelationCase("Ravi " + v + " Tess.", q + ".", "Ravi", "Tess")

        return [
            (case(f"Ravi {v} Tess"), "same"),
            (case(f"Ravi {w} Tess"), "reversed"),
            (case(f"Ravi {n} Tess"), "other"),
        ]

    teach = (
        lesson("hired", "was hired by", "called")
        + lesson("chose", "was chosen by", "ran past")
        + lesson("followed", "was followed by", "worked for")
    )
    dev = lesson("helped", "was helped by", "met")
    return teach, dev


def demo(model, backend):
    a, b = sample()
    with SemanticEquivalence(model, backend=backend) as m:
        m.fit(a, calibrate=b)
        print(m.report)
        statements = ["Nia picked Finn.", "Finn picked Nia.", "Finn worked with Nia."]
        for text in statements:
            result = m.compare(
                "Nia selected Finn.", text, first="Nia", second="Finn", trace=True
            )
            print(
                text,
                result["label"],
                round(result["scope"], 4),
                round(result["direction"], 4),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--backend", default="auto")
    demo(**vars(p.parse_args()))
