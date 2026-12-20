"""Small inverse problem for an ordered stream of two-party events.

The hypothesis class permits copying, exchange, and no change. Each queried
state depends on one predecessor and unaffected actors retain their states.
"""

from itertools import product


def recover(events, receiver, rule):
    """Return the source of a state and only the transitions it depends on."""
    reverse, left, right = rule
    path = [receiver]
    for a, b in reversed(events) if reverse else events:
        if a == b:
            raise ValueError("A two-party event needs distinct roles")
        if path[-1] == a:
            path.append((a, b)[left])
        elif path[-1] == b:
            path.append((a, b)[right])
    return path[-1], path


def infer_rules(examples):
    """Leave ties visible. Each example is (events, receiver, observed source)."""
    data = list(examples)
    if not data:
        raise ValueError("Supply at least one observed response")
    scores = {
        rule: sum(
            recover(events, target, rule)[0] == source
            for events, target, source in data
        )
        for rule in product(range(2), repeat=3)
    }
    return [k for k, v in scores.items() if v == max(scores.values())], scores


def consensus(events, receiver, rules):
    possibilities = {recover(events, receiver, r)[0] for r in rules}
    return next(iter(possibilities)) if len(possibilities) == 1 else None


def separate(rules, actors, max_length=3):
    """Find a short history and target that split the remaining hypotheses.

    For small teaching pools only. Do not ask a question if every fitted rule agrees.
    """
    from itertools import permutations

    actors = tuple(actors)
    if len(set(actors)) != len(actors) or len(actors) < 2:
        raise ValueError("Use distinct actors")
    if len(rules) < 2:
        return None
    for n in range(1, max_length + 1):
        for events in product(permutations(actors, 2), repeat=n):
            for receiver in actors:
                if consensus(events, receiver, rules) is None:
                    return events, receiver
    return None
