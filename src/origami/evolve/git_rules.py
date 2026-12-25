"""A bounded behavioral verifier for short additions to a root .gitignore."""

import os
import re
import subprocess
import tempfile
from time import perf_counter


def _rules(text):
    return (
        isinstance(text, str)
        and 0 < len(text) <= 512
        and text.strip()
        and len(text.splitlines()) <= 12
        and all(c == "\n" or " " <= c <= "~" for c in text)
        and "```" not in text
    )


class GitVerifier:
    """Call with (prompt, candidate). Each contract maps relative file paths to ignored bool.
    Probes are finite examples, not proof of global equivalence. Use as a context manager.
    """

    def __init__(self, contracts, *, existing="", limit=4096):
        if (
            type(limit) is not int
            or limit < 1
            or (existing != "" and not _rules(existing))
        ):
            raise ValueError("Invalid Git budget or existing rules")
        if not isinstance(contracts, dict) or not contracts:
            raise ValueError("Supply prompt-to-path contracts")
        self.contracts = {}
        for question, paths in contracts.items():
            if (
                not isinstance(question, str)
                or not question
                or not isinstance(paths, dict)
                or not 2 <= len(paths) <= 256
                or any(
                    not isinstance(p, str)
                    or not 0 < len(p) <= 240
                    or not re.fullmatch(r"[-A-Za-z0-9._ /]+", p)
                    or any(
                        not part.strip() or part.lower() in (".", "..", ".git")
                        for part in p.split("/")
                    )
                    or type(y) is not bool
                    for p, y in paths.items()
                )
                or len(set(paths.values())) != 2
            ):
                raise ValueError(
                    "Supply positive and negative repository-relative file probes"
                )
            self.contracts[question] = dict(paths)
        self.existing = existing
        self.limit = limit
        self.calls = self.executions = self.passed = 0
        self.seconds = 0.0
        self._dir = None

    def _git(self, *args, data=b""):
        root = self._dir.name
        result = subprocess.run(
            [
                "git",
                "-c",
                "core.ignorecase=false",
                "-c",
                "core.excludesfile=" + os.devnull,
                *args,
            ],
            cwd=root,
            env=dict(
                HOME=root,
                PATH=os.environ.get("PATH", os.defpath),
                GIT_CONFIG_NOSYSTEM="1",
                GIT_CONFIG_GLOBAL=os.devnull,
                LC_ALL="C",
            ),
            input=data,
            capture_output=True,
            timeout=5,
        )
        if result.returncode not in ((0, 1) if "check-ignore" in args else (0,)) or any(
            not line.startswith(b"git: warning: confstr() failed")
            for line in result.stderr.splitlines()
        ):
            raise RuntimeError(
                "Git verifier failed. Check Git installation and fixture paths."
            )
        return result.stdout

    def __enter__(self):
        if self._dir is not None:
            raise RuntimeError("Already open")
        self._dir = tempfile.TemporaryDirectory(prefix="origami-git-")
        try:
            self._git("init", "-q", "--template=")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *args):
        self._dir.cleanup()
        self._dir = None

    def probe(self, question, text):
        """Return the ignored paths, or None on malformed model output. Fail closed on infrastructure errors."""
        if self._dir is None:
            raise RuntimeError("Open GitVerifier with 'with'")
        paths = self.contracts[question]
        return self._probe_paths(paths, text)

    def suggest_probe(self, question, candidates):
        """Generate a missing behavior check. Return a path for the task owner to label, or None.

        Only candidates consistent with the original contract participate. Git computes
        predictions, never the desired behavior. Charge one call per candidate.
        """
        from .inquiry import ProbeSpace

        if self._dir is None:
            raise RuntimeError("Open GitVerifier with 'with'")
        if not isinstance(candidates, (list, tuple)) or not 2 <= len(candidates) <= 128:
            raise ValueError("Supply 2–128 proposed rules")
        known = self.contracts[question]
        # File/directory, depth, suffix and sibling mutations of real fixture paths.
        novel = {}
        for path in known:
            leaf = path.split("/")[-1]
            for new in (
                f"src/{path}",
                leaf,
                path.split("/")[0],
                f"{path}/item",
                f"lib/{leaf}",
                f"tmp/{path}",
                path + ".bak",
                f"other/{path}/file",
            ):
                if new not in known and len(new) <= 240:
                    novel[new] = None
                if len(novel) >= 256:
                    break
            if len(novel) >= 256:
                break
        if not novel:
            return None
        fixture = known | novel
        eligible = []
        for rule in candidates:
            hit = self._probe_paths(fixture, rule)
            if hit is not None and all((k in hit) == v for k, v in known.items()):
                eligible.append(tuple(p in hit for p in novel))
        # Duplicate spellings should not give one behavior extra votes.
        distinct = list(dict.fromkeys(eligible))
        if len(distinct) < 2:
            return None
        return ProbeSpace(dict(zip(novel, zip(*distinct)))).experiment().ask()

    def _probe_paths(self, paths, text):
        if self.calls >= self.limit:
            raise RuntimeError("Git verification budget exhausted")
        self.calls += 1
        if not _rules(text):
            return None
        start = perf_counter()
        with open(
            os.path.join(self._dir.name, ".gitignore"), "w", encoding="ascii"
        ) as f:
            f.write(self.existing + "\n" + text + "\n")
        data = b"".join(p.encode("ascii") + b"\0" for p in paths)
        result = self._git("check-ignore", "--no-index", "-z", "--stdin", data=data)
        self.executions += 1
        self.seconds += perf_counter() - start
        ignored = set(result.decode("ascii").split("\0")) - {""}
        if not ignored <= paths.keys():
            raise RuntimeError("Unexpected Git output")
        return ignored

    def __call__(self, question, text):
        ignored = self.probe(question, text)
        ok = ignored == {p for p, y in self.contracts[question].items() if y}
        self.passed += int(ok)
        return ok
