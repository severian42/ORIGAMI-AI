"""Standalone offline HTML with user strings encoded as text, never markup."""

from importlib.resources import files
from pathlib import Path
import os, json


def page(data, path):
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True).replace(
        "<", r"\u003c"
    )
    html = (
        files(__package__)
        .joinpath("report.html")
        .read_text(encoding="utf8")
        .replace(
            "<!--BRAND-->",
            files("origami.workbench")
            .joinpath("brand.html")
            .read_text(encoding="utf8"),
        )
        .replace("__DATA__", payload)
    )
    if path is None:
        return html
    target = Path(path)
    with os.fdopen(
        os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
        "w",
        encoding="utf8",
    ) as f:
        f.write(html)
    return target


def render(r, path=None):
    data = dict(
        kind="reflection", question=r._question, summary=r.inspect(), trace=r.trace
    )
    if r._evidence:
        from .control import check_receiver, Receiver

        m, a, c = r._evidence
        data.update(
            info=m["info"],
            margins=[check_receiver(r, Receiver(choice)) for choice in m["options"]],
            digest=m["before"][1],
            x=a["edit_before"][-1].tolist(),
            y=a["edit_after"][-1].tolist(),
            labels=m["labels"],
            logits={
                tag: a[tag + "_logits"][m["labels"]].tolist()
                for tag in ("clean", "edit", "reverse")
            },
        )
    return page(data, path)


def control_view(r, path=None):
    return page(dict(kind="control", summary=r.inspect()), path)
