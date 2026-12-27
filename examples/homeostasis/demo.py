"""Learn two small offline automation tasks, rehearse, reopen and test all visits."""

import argparse
from pathlib import Path
from origami import HomeostaticLearner, HomeostasisConfig, verify_homeostasis


def data(role):
    # Examples produce ordinary text. Nothing here executes the generated commands.
    i = ("teach", "dev", "audit").index(role)
    items = {}
    for name, domain, up, down in (
        ("lights", "lamp", "on", "off"),
        ("window", "window", "open", "close"),
    ):
        rows = []
        for room in ("ABCDEFGH", "JKLM", "PQRS")[i]:
            for positive in (True, False):
                verb = (
                    ("activate" if positive else "deactivate")
                    if name == "lights"
                    else ("open" if positive else "close")
                )
                request = [
                    f"Please {verb} the {domain} in {room}.",
                    f"Room {room}. {verb.title()} the {domain}.",
                    f"For room {room}, {verb} the {domain}.",
                ][i]
                rows.append(
                    dict(
                        prompt=f"{request}\nCommand:",
                        answer=f"{up if positive else down} {room}",
                    )
                )
        items[name] = rows
    items["copy"] = [
        dict(prompt=f"ID: 124\nCopy: 124\nID: {n}\nCopy:", answer=str(n))
        for n in range(300 + 20 * i, 308 + 20 * i)
    ]
    return items


def demo(model, folder):
    teach, dev = data("teach"), data("dev")
    with HomeostaticLearner(model, config=HomeostasisConfig(steps=16)) as h:
        h.fit(
            teach, dev, order=["lights", "window"] * 2, protect=["copy"], folder=folder
        )
        print(verify_homeostasis(folder))
        print("Readout diagnostics", h.inspect(dev["lights"])["summary"])
        if not (folder / "live-audit.json").exists():
            print("Live audit", h.audit(teach, dev, data("audit"), folder=folder))
        prompt = "Please activate the lamp in B.\nCommand:"
        last = h.generate([prompt])
    with HomeostaticLearner.open_run(model, folder) as h:
        if last != h.generate([prompt]):
            raise RuntimeError("Restart changed generation")
        print("Learned", last, "Base", h.load(folder, visit=0).generate([prompt]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    demo(a.model, a.folder)
