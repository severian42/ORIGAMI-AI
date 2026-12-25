"""Execute these examples with just the base installation."""

from origami.evolve.verification import equivalent


def main():
    examples = [
        (
            "pickup",
            "drop B;book A",
            "schedule A;cancel B",
            "schedule A;cancel B;move C",
        ),
        (
            "json",
            '{"id":4,"open":true}',
            '{"open":true, "id":4}',
            '{"id":5,"id":4,"open":true}',
        ),
        ("program", "inc double", "neg neg inc double", "double inc"),
        ("number", "4", "4.00", "4.1"),
    ]
    for kind, want, valid, invalid in examples:
        if not equivalent(kind, want, valid) or equivalent(kind, want, invalid):
            raise RuntimeError("Incorrect grade for " + kind)
        print(kind, "accepted an equivalent answer and rejected the counterexample")


if __name__ == "__main__":
    main()
