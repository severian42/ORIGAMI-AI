"""Experimental, training-free source binding over a single reader observation."""

from dataclasses import replace
import re

import numpy as np

from .document import protect
from .memory import keys
from .spans import clean

_ATOM = re.compile(r"\w+(?:[.@+-]\w+)*")
_BREAK = re.compile(r"\n+|;\s*|(?<=[.!?])\s+")


def _units(passage):
    start = 0
    for stop in [*_BREAK.finditer(passage), None]:
        end = stop.start() if stop else len(passage)
        t = passage[start:end]
        if _ATOM.search(t):
            yield start + len(t) - len(t.lstrip()), start + len(t.rstrip())
        if stop:
            start = stop.end()


def _atoms(text):
    return [m[0].casefold() for m in _ATOM.finditer(text)]


def _frame(text):
    """A labeled field or a repeated scalar statement. Keep payload offsets."""
    match = re.fullmatch(r"([^:]{1,120}):\s*(.+?)\.?", text)
    if match is None:
        match = re.fullmatch(r"(.+?)\s+(\d+(?:\.\d+)*)\.?", text)
    if match:
        header = _atoms(match[1])
        if len(header) >= 2 and len(header) <= 10:
            return header[0], tuple(header[1:]), match.start(2), match[2]
    return None


def _address(texts, question):
    """Distinguish repeated field names from subject keys and values."""
    rows = [_frame(t) for t in texts]
    if not all(rows):
        return None
    subjects = {r[0] for r in rows}
    roles = set(r[1] for r in rows)
    if len(roles) == len(rows):
        return None
    query = set(_atoms(question))
    named = subjects & query
    if len(named) != 1:
        return "ambiguous_subject" if named else "absent_subject"
    # Only distinguishing role words count. Shared header words carry no choice.
    shared = set.intersection(*(set(role) for role in roles))
    selected = [role for role in roles if (set(role) - shared) <= query]
    if len(selected) != 1 or not keys(" ".join(selected[0])).intersection(
        keys(question)
    ):
        return "unclear_role"
    if len(roles) == 1 and not keys(" ".join(selected[0])) <= keys(question):
        return "unclear_role"
    matches = [i for i, r in enumerate(rows) if r[0] in named and r[1] == selected[0]]
    if not matches:
        return "absent_role"
    if len({rows[i][3] for i in matches}) != 1:
        return "conflicting_values"
    i = matches[0]
    _, _, offset, payload = rows[i]
    pieces = list(_ATOM.finditer(payload))
    # A named identifier family can pick a member of a list. Never match
    # a requested family in a different field, including the subject name.
    families = {
        m[0].split("@")[0].casefold()
        for r in rows
        for m in _ATOM.finditer(r[3])
        if "@" in m[0]
    }
    wanted = families & query
    if wanted:
        pieces = [
            m for m in pieces if "@" in m[0] and m[0].split("@")[0].casefold() in wanted
        ]
        if len(pieces) != 1:
            return "unresolved_identifier"
    elif not (len(pieces) == 1 and re.fullmatch(r"\d+(?:\.\d+)*", payload)):
        # Copy a whole short named field only when it is explicitly requested.
        # Abstain for unresolved lists, qualified values and partial keys.
        label = keys(" ".join(rows[i][1]))
        if (
            label
            and label <= keys(question)
            and re.fullmatch(r"\w+(?:[ -]\w+){0,4}", payload)
            and not set(_atoms(payload)) & {"and", "or", "not", "none", "unknown"}
            and ":" in texts[i][:offset]
        ):
            return i, (offset, offset + len(payload))
        return i, None
    m = pieces[0]
    return i, (offset + m.start(), offset + m.end())


def _profile_scores(lex, hidden, method):
    """Columns are competing sources. Fit a joint directional response."""

    def contrasts(raw, floor):
        x = raw - raw.mean(axis=1, keepdims=True)
        x = x / np.maximum(floor, x.std(axis=1, keepdims=True))
        return x / max(1, len(x)) ** 0.5

    matrix = np.vstack((contrasts(lex, 0.25), contrasts(hidden, 0.05)))
    goal = matrix.max(axis=1)
    rhs = matrix.T @ goal
    if method == "direct":
        return rhs
    if method != "inverse":
        raise ValueError("Expected inverse or direct")
    return np.linalg.solve(matrix.T @ matrix + np.eye(matrix.shape[1]) * 0.5, rhs)


def _locate(question, texts, units, o):
    terms = sorted(keys(question))
    sets = [keys(t) for t in texts]
    lex = np.asarray([[float(key in s) for s in sets] for key in terms]).reshape(
        -1, len(units)
    )
    bounds = np.asarray(o["bounds"])
    affinity = o["affinity"][1]
    columns = []
    for start, end in units:
        mask = (bounds[:, 1] > start) & (bounds[:, 0] < end)
        if not mask.any():
            return (None, 0.0), (None, 0.0)
        columns.append(affinity[:, mask].max(axis=1))
    hidden = np.array(columns, dtype=float).T

    def best(method):
        scores = _profile_scores(lex, hidden, method)
        order = np.argsort(-scores, kind="stable")
        return int(order[0]), float(scores[order[0]] - scores[order[1]])

    return best("inverse"), best("direct")


def bind(passage, question, o, loc, names, x):
    """Correct explicit bindings. On prose, suggest evidence without rewriting."""
    base = protect(passage, o, loc, names, x)
    info = dict(
        policy="bound",
        method="fields",
        previous=(base.start, base.end),
        proposed_unit=None,
        margin=None,
    )

    def finish(reason, span=None, refuse=False):
        info["reason"] = reason
        if refuse:
            return replace(
                base, control=info, action="abstain", text="", start=None, end=None
            )
        if span is None:
            return replace(base, control=info)
        a, b = span
        text = passage[a:b]
        action = (
            "preserve"
            if text.casefold() == clean(base.draft).rstrip(".!?").casefold()
            else "extract"
        )
        return replace(base, control=info, action=action, text=text, start=a, end=b)

    units = list(_units(passage))
    if not 2 <= len(units) <= 64:
        return finish("outside_scope")
    texts = [passage[a:b] for a, b in units]
    address = _address(texts, question)
    if isinstance(address, str):
        return finish(address, refuse=True)
    if address:
        i, slot = address
        start, end = units[i]
        info["proposed_unit"] = (start, end)
        if slot:
            return finish("unique_field", (start + slot[0], start + slot[1]))
        return finish("unresolved_field", refuse=True)

    # A high-scoring sentence may contain a different answer. Leave the
    # actual citation alone and expose the estimate for independent review.
    info["method"] = "inverse"
    (i, gap), (j, direct_gap) = _locate(question, texts, units, o)
    info.update(margin=gap, direct_margin=direct_gap)
    if i is None or gap <= 0.12:
        return finish("weak_separation")
    info["proposed_unit"] = units[i]
    info["direct_unit"] = units[j] if j is not None and direct_gap > 0.25 else None
    a, b = units[i]
    info["quote_in_unit"] = bool(
        base.text and base.text.casefold() in passage[a:b].casefold()
    )
    return finish("review_only")
