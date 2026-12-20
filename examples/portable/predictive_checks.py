"""Paired, local transfer study. Labels are used by the scorer only."""

import sys, json, time, random
from dataclasses import asdict
import origami

# anchor, companion, affiliation, person, peer, predicate, values, role queries
SCENES = [
    (
        "Aurora",
        "Gem",
        "bakery",
        "Helen",
        "Mark",
        "bakes {a} for guests and {b} for staff",
        "cake bread",
        "What does the {unit} employee bake for guests?",
        "What does the {unit} employee bake for staff?",
    ),
    (
        "Pioneer",
        "Echo",
        "clinic",
        "Isaac",
        "Elena",
        "orders {a} in spring and {b} in fall",
        "tea milk",
        "What does the {unit} employee order in spring?",
        "What does the {unit} employee order in fall?",
    ),
    (
        "Plaza",
        "City",
        "hotel",
        "Ben",
        "Jo",
        "uses {a} for curtains and {b} for blankets",
        "red blue",
        "Which color does the {unit} employee use for curtains?",
        "Which color does the {unit} employee use for blankets?",
    ),
    (
        "Mint",
        "Flame",
        "press",
        "Elise",
        "Frank",
        "prints {a} locally but exports {b}",
        "books cards",
        "What does the {unit} employee print locally?",
        "What does the {unit} employee export?",
    ),
    (
        "Crystal",
        "Sunny",
        "market",
        "Joe",
        "Leah",
        "purchases {a} on Monday and {b} on Friday",
        "salt sugar",
        "What does the {unit} employee purchase on Monday?",
        "What does the {unit} employee purchase on Friday?",
    ),
    (
        "Peak",
        "Valley",
        "workshop",
        "Sara",
        "Ray",
        "shapes {a} by hand and {b} by machine",
        "wood metal",
        "What does the {unit} employee shape by hand?",
        "What does the {unit} employee shape by machine?",
    ),
    (
        "Ridge",
        "Vale",
        "school",
        "Lucas",
        "Zoe",
        "studies {a} in class and {b} in private",
        "art law",
        "What does the {unit} employee study in class?",
        "What does the {unit} employee study in private?",
    ),
    (
        "Anchor",
        "Deck",
        "dock",
        "Max",
        "Emily",
        "ships {a} by sea and {b} by road",
        "coal oil",
        "What does the {unit} employee ship by sea?",
        "What does the {unit} employee ship by road?",
    ),
    (
        "Crown",
        "Castle",
        "studio",
        "Grace",
        "Harry",
        "uses {a} for outdoor work and {b} indoors",
        "stone steel",
        "What does the {unit} employee use outside?",
        "What does the {unit} employee use inside?",
    ),
    (
        "Lily",
        "Fern",
        "hospital",
        "Daniel",
        "Eva",
        "wears {a} at sunrise and {b} at sunset",
        "white black",
        "Which color does the {unit} employee wear at dawn?",
        "Which color does the {unit} employee wear at dusk?",
    ),
    (
        "Sky",
        "Moon",
        "agency",
        "Connor",
        "Lisa",
        "speaks {a} to adults and {b} to children",
        "French English",
        "Which language does the {unit} employee use with grownups?",
        "Which language does the {unit} employee use with kids?",
    ),
    (
        "Garden",
        "Field",
        "cafe",
        "Ruth",
        "Karl",
        "serves {a} for breakfast and {b} for dinner",
        "eggs fish",
        "What does the {unit} employee offer for the morning meal?",
        "What does the {unit} employee offer for the evening meal?",
    ),
    (
        "River",
        "Brook",
        "bank",
        "Nancy",
        "Theo",
        "keeps {a} in the vault and {b} on display",
        "gold silver",
        "What does the {unit} employee lock away?",
        "What does the {unit} employee show customers?",
    ),
    (
        "Spark",
        "Flash",
        "garage",
        "David",
        "Amy",
        "drives to {a} on weekdays and {b} on weekends",
        "London Paris",
        "Where does the {unit} employee go on Tuesday?",
        "Where does the {unit} employee go on Sunday?",
    ),
    (
        "Civic",
        "Metro",
        "theater",
        "Nick",
        "Paula",
        "rehearses {a} alone and {b} with friends",
        "dance music",
        "What does the {unit} employee practice solo?",
        "What does the {unit} employee practice in a group?",
    ),
    (
        "Rose",
        "Tulip",
        "mill",
        "Jake",
        "Mona",
        "buys {a} from suppliers and sells {b} to clients",
        "rice wheat",
        "What does the {unit} employee acquire?",
        "What does the {unit} employee provide to buyers?",
    ),
    (
        "Spring",
        "Autumn",
        "factory",
        "Julia",
        "Henry",
        "packs {a} for retail and {b} for wholesale",
        "tea coffee",
        "What does the {unit} employee pack for retail rather than wholesale?",
        "What does the {unit} employee pack for wholesale rather than retail?",
    ),
    (
        "Quartz",
        "Clay",
        "gallery",
        "Mia",
        "John",
        "exhibits {a} upstairs and {b} downstairs",
        "glass paper",
        "What does the {unit} employee exhibit upstairs instead of downstairs?",
        "What does the {unit} employee exhibit downstairs instead of upstairs?",
    ),
    (
        "Torch",
        "Lantern",
        "library",
        "Vera",
        "Ross",
        "shelves {a} near the entrance and {b} near the exit",
        "poetry fiction",
        "What does the {unit} employee shelve by the entrance as opposed to the exit?",
        "What does the {unit} employee shelve by the exit as opposed to the entrance?",
    ),
    (
        "Ocean",
        "Lake",
        "lab",
        "Lucy",
        "Paul",
        "checks {a} at night and {b} at noon",
        "water air",
        "What does the {unit} employee check at night rather than noon?",
        "What does the {unit} employee check at noon rather than night?",
    ),
    (
        "Silk",
        "Lace",
        "shop",
        "Kim",
        "James",
        "offers {a} for winter and {b} for summer",
        "green yellow",
        "Which color does the {unit} employee offer in cold weather instead of summer?",
        "Which color does the {unit} employee offer in hot weather instead of winter?",
    ),
    (
        "Willow",
        "Beech",
        "office",
        "Clara",
        "Louis",
        "stores {a} at headquarters and {b} at home",
        "files maps",
        "What does the {unit} employee store at the main business address rather than at home?",
        "What does the {unit} employee store at their residence rather than at headquarters?",
    ),
    (
        "Fox",
        "Hawk",
        "farm",
        "Ava",
        "Leo",
        "feeds {a} to dogs and {b} to cats",
        "meat chicken",
        "What does the {unit} employee feed to puppies as opposed to cats?",
        "What does the {unit} employee feed to kittens as opposed to dogs?",
    ),
    (
        "Jet",
        "Wing",
        "airline",
        "Susan",
        "Peter",
        "flies to {a} for business and {b} for pleasure",
        "Boston Rome",
        "Where does the {unit} employee fly for work rather than pleasure?",
        "Where does the {unit} employee fly on vacation rather than business?",
    ),
]


def cases():
    rng = random.Random(8254)
    for i, (a, b, org, p, t, rel, v, q1, q2) in enumerate(SCENES):
        names = [p, t]
        destinations = v.split()
        order = rng.sample(range(4), 4)
        anchor = rng.randint(0, 1)
        unit = (a, b)[anchor] + " " + org
        for swap in (0, 1):
            notes = [
                f"The {place} {org} employs {names[j^swap]}."
                for j, place in enumerate([a, b])
            ]
            notes += [
                name + " " + rel.format(a=destinations[j], b=destinations[1 - j]) + "."
                for j, name in enumerate(names)
            ]
            for role, q in enumerate((q1, q2)):
                yield i, swap, role, [notes[k] for k in order], q.format(
                    unit=unit
                ), destinations[anchor ^ swap ^ role], {
                    order.index(anchor),
                    order.index(2 + (anchor ^ swap)),
                }


def run(model):
    from origami.portable.predictive import resolve
    from origami.portable.receiver import read

    rng = random.Random(174)
    start = time.perf_counter()
    with origami.autonomous(model) as b:
        print(
            json.dumps(
                dict(model=model, info=b.session.info, load=time.perf_counter() - start)
            ),
            flush=True,
        )
        for i, s, r, notes, q, _, _ in cases():
            b.clear()
            start = time.perf_counter()
            before = b.session.work
            for note in notes:
                b.remember(note)
            ingest = {k: v - before[k] for k, v in b.session.work.items()}
            ingest["seconds"] = time.perf_counter() - start
            ids = [o.id for o in b._rows]
            jobs = ["hybrid", "native", "reconstruct"]
            rng.shuffle(jobs)
            for job in jobs:
                if job == "native":
                    t = time.perf_counter()
                    before = b.session.work
                    f, bad = resolve(b, q)
                    if f is None:
                        raise RuntimeError("Design changed")
                    text, stats = read(b.session, f, "contrast", 1, extract="changes")
                    work = {k: v - before[k] for k, v in b.session.work.items()}
                    work["seconds"] = time.perf_counter() - t
                    a = dict(text=text, control=stats, work=work, evidence=f.evidence)
                else:
                    a = asdict(b.predict(q, policy=job))
                print(
                    json.dumps(
                        dict(
                            i=i,
                            s=s,
                            r=r,
                            job=job,
                            ingest=ingest,
                            selected=[ids.index(k) for k in a["evidence"]],
                            **a,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run(sys.argv[1])
