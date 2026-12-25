"""Bounded outcome checkers. Model text never becomes Python or shell code."""

from __future__ import annotations
import json
import math
import re
import subprocess
import sys


def _unique(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError("Duplicate field")
        out[key] = value
    return out


def _json(text):
    data = json.loads(text, object_pairs_hook=_unique)
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def transaction(text):
    """Observable effect and complete write set of a disposable pickup service."""
    changed = {}
    if text in ("wait", "ask"):
        return (text, ())
    calls = text.split(";")
    if not 1 <= len(calls) <= 4:
        raise ValueError("One to four commands")
    for call in calls:
        m = re.fullmatch(r"(book|drop|move|cancel|schedule) ([A-Z])", call.strip())
        if not m:
            raise ValueError("Invalid dispatch command")
        verb, who = m.groups()
        if who in changed:
            raise ValueError("Conflicting or duplicate writes")
        changed[who] = {
            "book": "reserved",
            "schedule": "reserved",
            "move": "rescheduled",
            "drop": "cancelled",
            "cancel": "cancelled",
        }[verb]
    return ("apply", tuple(sorted(changed.items())))


# Only this fixed interpreter runs. Input is a small list of tokens on stdin.
_PROGRAM = """
import sys,json
def run(words,x):
 for t in words:
  if t=="double": x*=2
  elif t=="inc": x+=1
  elif t=="neg": x=-x
  elif t=="square": x*=x
  else: raise ValueError()
  if abs(x)>10**12: raise ValueError()
 return x
words=sys.stdin.read().split()
print(json.dumps([run(words,x) for x in range(-4,5)]))
"""


def _program(text):
    if len(text) > 256 or not 1 <= len(text.split()) <= 12:
        raise ValueError("Invalid program")
    return subprocess.run(
        [sys.executable, "-I", "-S", "-c", _PROGRAM],
        input=text,
        capture_output=True,
        check=True,
        timeout=3,
        text=True,
    ).stdout


def equivalent(kind, expected, actual):
    if kind not in ("exact", "json", "number", "pickup", "program"):
        raise ValueError("Unknown verifier")
    if not isinstance(actual, str) or not actual.strip() or len(actual) > 32768:
        return False
    x, y = expected.strip(), actual.strip()
    try:
        if kind == "exact":
            return x == y
        if kind == "number":
            from decimal import Decimal

            return math.isfinite(float(y)) and Decimal(x) == Decimal(y)
        judge = {"pickup": transaction, "json": _json, "program": _program}[kind]
        return judge(x) == judge(y)
    except (ValueError, RecursionError, ArithmeticError, subprocess.SubprocessError):
        return False
