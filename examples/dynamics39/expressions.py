"""Navigation expressions, with an explicitly withheld set of surface forms.

Columns follow the private evaluator's command order, never the classifier's input order.
"""

import random, argparse, re
from collections import Counter
from pathlib import Path
from worlds import write, sha

BASIC = [
    ("advance", "turn right", "turn left"),
    ("move forward", "rotate clockwise", "rotate counterclockwise"),
    ("go straight ahead", "make a right turn", "make a left turn"),
    ("take one step ahead", "pivot right", "pivot left"),
    ("walk straight", "face right", "face left"),
    ("step forward", "swing clockwise", "swing anticlockwise"),
    ("proceed ahead", "turn to starboard", "turn to port"),
    ("move one space ahead", "turn ninety degrees right", "turn ninety degrees left"),
    ("go ahead", "quarter turn clockwise", "quarter turn counterclockwise"),
    ("advance one unit", "spin to the right", "spin to the left"),
    ("forward one square", "veer right", "veer left"),
    ("walk one pace", "rotate to your right", "rotate to your left"),
]
DEV = [
    ("continue forward", "go right", "go left"),
    (
        "take a step straight ahead",
        "pivot a quarter turn clockwise",
        "pivot a quarter turn anticlockwise",
    ),
    (
        "move along the current heading",
        "change heading to the right",
        "change heading to the left",
    ),
    ("one pace forward", "swivel right", "swivel left"),
]
VERIFY = [
    ("take one stride ahead", "execute a right pivot", "execute a left pivot"),
    ("walk a step ahead", "face the right side", "face the left side"),
    (
        "go one unit forward",
        "turn in a clockwise direction",
        "turn in an anticlockwise direction",
    ),
    (
        "step straight",
        "rotate ninety degrees clockwise",
        "rotate ninety degrees counterclockwise",
    ),
    ("move ahead by one", "pivot to starboard", "pivot to port"),
    ("proceed one pace", "right quarter turn", "left quarter turn"),
    ("move without turning", "turn right in place", "turn left in place"),
    (
        "one forward step",
        "turn toward your right shoulder",
        "turn toward your left shoulder",
    ),
]
PROTECT = [
    ("move straight ahead", "turn to the right", "turn to the left"),
    ("walk forward", "right turn", "left turn"),
    ("take a forward step", "make a clockwise pivot", "make an anticlockwise pivot"),
    ("advance by one", "swing right", "swing left"),
    ("go one step ahead", "rotate right", "rotate left"),
]
TEST = [
    (
        "proceed in the direction you face",
        "pivot toward the hand most people write with",
        "pivot away from the hand most people write with",
    ),
    ("push ahead a single tile", "yaw to starboard", "yaw to port"),
    (
        "cover one more square along your heading",
        "follow the direction of a clock hand for a quarter circle",
        "oppose the direction of a clock hand for a quarter circle",
    ),
    (
        "stride one unit in front of you",
        "change bearing by positive ninety degrees clockwise",
        "change bearing by negative ninety degrees clockwise",
    ),
    (
        "walk a tile on the present bearing",
        "turn to the side opposite left",
        "turn to the side opposite right",
    ),
    (
        "keep your bearing and walk one unit",
        "pivot from north toward east relative to a northward stance",
        "pivot from north toward west relative to a northward stance",
    ),
    (
        "step along your line of sight",
        "turn as if the compass rose went from twelve to three",
        "turn as if the compass rose went from twelve to nine",
    ),
    (
        "travel one cell without rotating",
        "rotate through a quarter circle to the right",
        "rotate through a quarter circle to the left",
    ),
]


def contrast(i):
    # All three prompts have the same word counts. Randomize the order of decoys.
    rng = random.Random(433 + i)
    patterns = [
        "choose {} over {} and {}",
        "reject {} and {} then perform {}",
        "the correct action is {} rather than {} or {}",
        "{} and {} are wrong so do {}",
        "ignore {} and {} and follow {}",
        "only {} is allowed while {} and {} are forbidden",
        "cancel {} then select {} and discard {}",
        "skip {} execute {} reject {}",
        "rule out {} and {} and use {}",
        "prefer {} to either {} or {}",
        "the instruction is {} although {} and {} are listed",
        "exclude {} then use {} instead of {}",
        "do {} and disregard {} and {}",
        "{} is invalid and {} is invalid so pick {}",
    ]
    targets = [0, 2, 0, 2, 2, 0, 1, 1, 2, 0, 0, 1, 0, 2]
    words = ("advance", "turn right", "turn left")
    out = []
    for j in range(3):
        q = [s for k, s in enumerate(words) if k != j]
        rng.shuffle(q)
        q.insert(targets[i], words[j])
        out.append(patterns[i].format(*q))
    assert all(Counter(s.split()) == Counter(out[0].split()) for s in out)
    return out


def build(root):
    root.mkdir(exist_ok=False)
    seen = set()
    rng = random.Random(971)
    blocks = dict(
        train=BASIC + [contrast(0), contrast(1)],
        dev=DEV + [contrast(2), contrast(3)],
        verify=VERIFY + [contrast(4), contrast(5)],
        protect=PROTECT,
        test=TEST + [contrast(i) for i in range(6, 14)],
    )
    for k, groups in blocks.items():
        rows = []
        for group, phrases in enumerate(groups):
            for label, text in enumerate(phrases):
                assert text not in seen
                rows.append([group, text, label])
                seen.add(text)
        rng.shuffle(rows)
        write(root / (k + ".json"), [text for g, text, l in rows])
        write(root / (k + ".truth"), [[g, l] for g, text, l in rows])
    write(root / "manifest.json", {p.name: sha(p) for p in root.glob("*")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    build(p.parse_args().out)
