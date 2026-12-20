"""Reject a release from a branch, an inconsistent version, or an unrelated tag."""

import argparse, ast, re
from pathlib import Path


def check(tag):
    tree = ast.parse(Path("src/origami/__init__.py").read_text(encoding="utf8"))
    versions = [
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in n.targets)
    ]
    declared = re.findall(
        r'^version = "([^"]+)"$',
        Path("pyproject.toml").read_text(encoding="utf8"),
        re.M,
    )
    if (
        len(versions) != 1
        or versions != declared
        or not re.fullmatch(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?", versions[0])
        or tag != "refs/tags/v" + versions[0]
        or not Path("CHANGELOG.md")
        .read_text(encoding="utf8")
        .startswith("# " + versions[0] + " ")
    ):
        raise SystemExit(
            "Expected a version tag matching package metadata, source and changelog."
        )
    print("Release version verified", versions[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    check(p.parse_args().tag)
