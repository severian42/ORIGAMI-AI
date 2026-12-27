"""Small direct example. Does not open the research study or any user files."""

from pathlib import Path
import argparse
from origami import (
    InvariantLearner,
    ConsolidationConfig,
    score_families,
    verify_consolidation,
)
from cases import families, protection


def demo(model, folder):
    settings = ConsolidationConfig(steps=16, rounds=2)
    with InvariantLearner(model, config=settings) as learner:
        log = learner.fit(
            families("teach", 16),
            families("dev", 4),
            families("confirm", 4),
            rehearsal=protection("practice", 6),
            guards=protection("protect", 3),
            folder=folder,
        )
        print("Practice and retention", log["history"])
        test = families("test", 4)
        check = learner.audit(test)
        print("Unseen names and wording", check["report"])
        assert score_families(test, check["answers"]) == check["report"]
        learner.load(folder, round_number=0)
        print("Starting checkpoint", learner.audit(test)["report"])
    assert verify_consolidation(folder) == log
    with InvariantLearner.open_run(model, folder) as loaded:
        assert loaded.audit(test) == check
    print("Reopened the retained state and reproduced the evaluation.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    demo(args.model, args.folder)
