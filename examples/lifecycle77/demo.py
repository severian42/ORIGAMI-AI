"""Fit a local readout or demonstrate overlap and withdrawal with no model download."""

from pathlib import Path
import argparse, json, time
from lesson import TRAIN, DEV, LABELS, SCOPE, TERMS
from origami import EvidenceSkill, LifecycleReceiver, LifecycleIntent, MemoryLifecycle


def demo():
    m = MemoryLifecycle(
        scope=SCOPE,
        subject="Demo",
        labels=LABELS,
        authorize=lambda s, k: (s, k) == (SCOPE, "Demo"),
    )
    # Structured inputs and a simulated trusted event source for the deterministic demo.
    messages = [
        (0, "Use the store on this order and the next.", "twice", " store"),
        (0, "Home this once.", "once", " home"),
        (0, "Withdraw my last exception.", "withdraw_last", None),
        (0, "Make home my default from the next order.", "scheduled", " home"),
    ]
    trusted = {
        str(i): LifecycleIntent(kind, target)
        for i, (_, _, kind, target) in enumerate(messages)
    }
    for i, (order, text, kind, target) in enumerate(messages):
        c = m.draft(
            LifecycleIntent(kind, target),
            event=str(i),
            order=order,
            priority=1,
            message=text,
        )
        if not m.admit(c, verify=lambda claim: trusted[claim.event] == claim.intent):
            raise RuntimeError("Unexpected rejection")
        print(text, m.resolve(order))
    print("On the next order", m.resolve(1))
    print("After both exceptions expire", m.resolve(2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("model", nargs="?")
    a.add_argument("--backend", choices=["mlx", "hf"], default="mlx")
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    if not args.model:
        demo()
    else:
        start = time.perf_counter()
        with EvidenceSkill(args.model, labels=LABELS, backend=args.backend) as m:
            loaded = time.perf_counter()
            r = LifecycleReceiver(m, scope=SCOPE, terms=TERMS)
            truth = TRAIN | DEV
            gate = r.fit(TRAIN, checks=DEV, verify=lambda q, a: truth[q] == a)
            if not gate["retained"]:
                raise RuntimeError(gate)
            print(gate)
            if args.out:
                args.out.mkdir(exist_ok=False)
                digest = r.save(args.out / "head.safetensors")
                result = dict(
                    gate=gate,
                    digest=digest,
                    setup=loaded - start,
                    fit=time.perf_counter() - loaded,
                    tokens=m.tokens,
                    positions=m.positions,
                )
                (args.out / "fit.json").write_text(json.dumps(result, indent=2))
            print(
                r.plan(
                    [
                        "Use the shop for two shipments, then revert.",
                        "Revoke my most recent exception.",
                    ]
                )
            )
