"""Small verified lab. Replace the callbacks with application-owned checks and calls."""

from origami import DiagnosisPolicy


def trained():
    policy = DiagnosisPolicy(
        receiver="returns",
        probes={"receipt": 1, "carrier": 1},
        repairs={"pickup": [], "refund": []},
        budget=2,
    )
    # Prior failed requests. When receipt and carrier disagree, request a pickup.
    obs = [[0, 0], [0, 1], [1, 0], [1, 1]] * 2
    policy.fit(
        ["return"] * 8,
        obs,
        [[a != b, a == b] for a, b in obs],
        groups=[f"ticket{i}" for i in range(8)],
    )
    return policy


if __name__ == "__main__":
    policy = trained()
    signals = {"receipt": 0, "carrier": 1}
    # Pure sandbox suggestions. No real refund or pickup is initiated.
    outcome = policy.repair(
        "closed",
        context=lambda: "return",
        observe=signals.get,
        attempt=lambda name: name,
        verify=lambda answer: answer == "pickup",
        authorize=lambda stage, name: True,
    )
    assert outcome["action"] == "repair" and outcome["answer"] == "pickup"
    print(outcome)
