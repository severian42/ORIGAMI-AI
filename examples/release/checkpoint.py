"""Offline acceptance check on one local Apple Silicon checkpoint."""

import json, sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from origami import RelationalEngine, RelationMemory, Question, Budget, Desk


def check(model):
    a = ("A bus is arriving at a stop.", "A bus arrives at the bus stop.")
    b = ("The musician was playing the piano.", "The farmer watered the potatoes.")
    with RelationalEngine(model) as engine:
        result = engine.inspect()
        assert (
            result["binary_interface"]["supported"]
            and result["interaction"]["relative_interaction"][engine.layer] == 0
        )
        left = Desk(
            "Where is my card?", "Has my card arrived?", "What is the exchange rate?"
        )
        right = Desk(
            "I need my account balance.",
            "Where do I check my balance?",
            "Can I get a new card?",
        )
        result["binary"] = asdict(engine.binary.compare(left, right, mode="adaptive"))
        first = engine.measure(*a)
        second = engine.measure(*b)
        assert (
            len(first.features) == 35 and first.relation.score > second.relation.score
        )
        result["measurements"] = [asdict(first), asdict(second)]
        memory = (
            RelationMemory().put("bus", first.relation).put("field", second.relation)
        )
        with TemporaryDirectory() as root:
            path = Path(root) / "relations.json"
            memory.save(path)
            assert RelationMemory.load(path) == memory
        assert np.all(engine.vectors(first.relation)[1] == 0)
        result["causal"] = engine.verify(first.relation, second.relation)
        assert result["causal"]["restored"] and result["causal"]["repeatable"]
        q = Question("bus", "field")
        decisions = [
            engine.decide(memory, q, budget=Budget(attempts=n)) for n in range(4)
        ]
        decisions.append(engine.decide(memory, q, budget=Budget(check_text=False)))
        assert all(x.work["emissions"] <= 2 * i for i, x in enumerate(decisions))
        assert all(x.answer in (None, "Yes") for x in decisions)
        assert engine.decide(memory.without("field"), q).action == "need_evidence"
        cut = Question("bus", 3)
        p1 = engine.decide(memory, cut, budget=Budget(check_text=False))
        p2 = engine.decide(
            memory.without("field"), cut, budget=Budget(check_text=False)
        )
        assert p1.trace == p2.trace and p1.addresses == ("bus",)
        result["decisions"] = [asdict(x) for x in decisions + [p1]]
        result["isolation"] = True
        page = engine.capture(a, b)
        result["raw"] = asdict(
            engine.ask(page, "Is A greater than B?", "Is A less than B?", mode="mixed")
        )
        assert result["raw"]["work"]["encoder"] == 0
    return result


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1]), indent=2))
