"""A wrong relation can give the right token. Try this without model downloads."""

from origami import repair_credit

# Compressed slice from one Qwen held-out trace. Outcome = right relation AND value.
# No new approved asset or alternate probes are needed here.
probes = [
    ("clarify", None),  # neither change
    ("clarify", None),  # new selector only
    ("lesson", "home"),  # release the optional syntax check only
    ("repair", "home"),  # change both
]
if __name__ == "__main__":
    observed = [p == ("repair", "home") for p in probes]
    report = repair_credit(("selector", "veto"), observed)
    assert report.status == "joint" and report.necessary == ("selector", "veto")
    print("Verified outcomes", observed)
    print("Needed together", report.necessary)
    print(
        "With one probe withheld",
        repair_credit(("selector", "veto"), observed[:3] + [None]).status,
    )
