"""Paired, offline receiver checks. Run once per checkpoint. No scoring in the runtime."""

from dataclasses import asdict
import json, random, sys, time
import origami

# Every second group puts both values in each terminal sentence.
CASES = [
    (
        "The Amber kiosk employs Alice.",
        "The Pearl kiosk employs Hugo.",
        "Alice works in Paris.",
        "Hugo works in London.",
        "Where does the employee of the Amber kiosk work?",
        "Paris",
        "London",
    ),
    (
        "The Raven project belongs to Julia.",
        "The Swan project belongs to Mark.",
        "Julia programs in Python.",
        "Mark programs in Java.",
        "Which language does the owner of the Swan project program in?",
        "Python",
        "Java",
    ),
    (
        "The Harbor team hired Felix.",
        "The Forest team hired Rose.",
        "Felix wears green.",
        "Rose wears black.",
        "What color does the person hired by the Forest team wear?",
        "green",
        "black",
    ),
    (
        "The Atlas train carries Nora.",
        "The Ruby train carries Ian.",
        "Nora ordered tea.",
        "Ian ordered coffee.",
        "What did the passenger the Atlas train carries order?",
        "tea",
        "coffee",
    ),
    (
        "The Jasper gallery features Maria.",
        "The Jade gallery features Henry.",
        "Maria paints birds.",
        "Henry paints flowers.",
        "What does the artist in the Jasper gallery paint?",
        "birds",
        "flowers",
    ),
    (
        "The North branch appointed Sara.",
        "The South branch appointed Chris.",
        "Sara teaches science.",
        "Chris teaches history.",
        "Which subject does the teacher appointed by the South branch teach?",
        "science",
        "history",
    ),
    (
        "The Copper club invited Lucy.",
        "The Silver club invited Tom.",
        "Lucy trained in Rome and lives in Paris.",
        "Tom trained in Paris and lives in Rome.",
        "Where does the guest invited by the Silver club live?",
        "Paris",
        "Rome",
    ),
    (
        "The Eclipse studio represents Sam.",
        "The Comet studio represents Alex.",
        "Sam plays piano and teaches guitar.",
        "Alex plays guitar and teaches piano.",
        "What does the musician represented by the Eclipse studio play?",
        "piano",
        "guitar",
    ),
    (
        "The Oak cafe serves Emma.",
        "The Pine cafe serves Oscar.",
        "Emma orders rice for lunch and bread for dinner.",
        "Oscar orders bread for lunch and rice for dinner.",
        "What does the customer of the Pine cafe order for lunch?",
        "rice",
        "bread",
    ),
    (
        "The Coral ship transports Jane.",
        "The Star ship transports Daniel.",
        "Jane reads French and speaks English.",
        "Daniel reads English and speaks French.",
        "Which language does the passenger on the Coral ship speak?",
        "English",
        "French",
    ),
    (
        "The Delta agency sponsors Milo.",
        "The Sigma agency sponsors Ada.",
        "Milo sells gold and buys silver.",
        "Ada sells silver and buys gold.",
        "What does the dealer sponsored by the Delta agency sell?",
        "gold",
        "silver",
    ),
    (
        "The Sunset school enrolled Jack.",
        "The Sunrise school enrolled Eva.",
        "Jack prefers summer but studies in winter.",
        "Eva prefers winter but studies in summer.",
        "Which season does the student enrolled by the Sunrise school prefer?",
        "summer",
        "winter",
    ),
]


def cases():
    rng = random.Random(4617)
    for i, (a, b, c, d, q, x, y) in enumerate(CASES):
        order = rng.sample(range(4), 4)
        for swap in range(2):
            aa, bb = a.rsplit(" ", 1), b.rsplit(" ", 1)
            notes = [
                aa[0] + " " + (bb if swap else aa)[1],
                bb[0] + " " + (aa if swap else bb)[1],
                c,
                d,
            ]
            anchor = int(a.split()[1] not in q)
            who = anchor ^ swap
            yield i, swap, [notes[j] for j in order], q, (x, y)[who], (x, y)[1 - who], {
                order.index(anchor),
                order.index(2 + who),
            }


def run(model):
    rng = random.Random(104)
    t = time.perf_counter()
    with origami.autonomous(model) as bot:
        print(
            json.dumps(
                dict(
                    model=model,
                    load=time.perf_counter() - t,
                    backend=type(bot.session._backend).__name__,
                )
            ),
            flush=True,
        )
        for i, s, notes, q, _, _, _ in cases():
            bot.clear()
            before = bot.session.work
            start = time.perf_counter()
            for note in notes:
                bot.remember(note)
            ingest = {k: v - before[k] for k, v in bot.session.work.items()}
            ingest["seconds"] = time.perf_counter() - start
            ids = [r.id for r in bot._rows]
            jobs = [
                (p, True)
                for p in (
                    "short",
                    "preserve",
                    "pool",
                    "contrast",
                    "adaptive",
                    "reverse",
                )
            ] + [(p, False) for p in ("short", "direct", "contrast", "adaptive")]
            rng.shuffle(jobs)
            for p, e in jobs:
                a = bot.answer(q, policy=p, max_new_tokens=5, extract=e)
                print(
                    json.dumps(
                        dict(
                            case=i,
                            swap=s,
                            policy=p,
                            extract=e,
                            ingest=ingest,
                            selected=[ids.index(j) for j in a.evidence],
                            **asdict(a),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run(sys.argv[1])
