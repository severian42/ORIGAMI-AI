"""Capture one real local audit using the installed v1 library."""

import argparse
import origami

QUESTION = "Iris finished after Chen. Noor finished after Iris. Who came last?"
OPTIONS = ["Iris", "Chen", "Noor"]


def capture(runtime, folder, q=QUESTION, options=OPTIONS):
    result = runtime.audit(q, options)
    result.export_evidence(folder)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("output")
    args = p.parse_args()
    with origami.autonomous(args.model) as bot:
        print(capture(bot, args.output).inspect())
