"""Opt-in two-view memory. Supply the intended role explicitly before any choices."""
from dataclasses import dataclass

from . import semantic_memory as memory
from .semantic_partition import predict, signal, views
from .semantic_reader import EvidenceMemory


@dataclass(frozen=True)
class RoleMemory:
    majority: EvidenceMemory
    minority: EvidenceMemory
    extra_value_bytes: int

    def select(self, role):
        if role not in ("majority", "minority"):
            raise ValueError("Role must be majority or minority")
        return self.majority if role == "majority" else self.minority


def compile_roles(reader, groups, method="standard"):
    """One prefill. Only the additional value tensors need a second copy."""
    if method not in ("standard", "orig"):
        raise ValueError("Only standard and orig were compared for dual roles")
    model, tokenizer = reader.model, reader.tokenizer
    p = memory.observe(model, tokenizer, [groups])
    probs = predict(views(p["h"], reader.center), reader.fit["picks"][method],
                    reader.fit["models"])
    weights = signal(probs)
    evidence = tuple(tuple(map(float,row)) for row in probs[0])

    def bind(gain):
        state = memory.write(p, weights, "value", gain)
        return EvidenceMemory(model, tokenizer, state, evidence, method)

    size = sum(int(kv[1].nbytes) for kv in p["kv"] if len(kv)==2)
    return RoleMemory(bind(1),bind(-1),size)
