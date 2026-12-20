"""Offline evidence verification. The NumPy implementation lives in origami.auditing.verify."""

from origami import load_evidence

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("activation_verify.py DIR [DIR ...]")
    for path in sys.argv[1:]:
        print(load_evidence(path).verify())
