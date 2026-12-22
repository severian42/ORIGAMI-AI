"""Deterministic, synthetic dispatch task and disjoint short-answer probes."""

from itertools import combinations, product
from random import Random


def dispatch(part):
    names = [
        "Ben Dan Jim Sam Max Ann Kim Tom Bob Tim Ray May Joe Eve Ed Rob Jan Ted Roy Ian Sue Liz".split(),
        "Bill Mary Dave John Sara Kate".split(),
        "Jake Lily Mark Jane Luke Rose".split(),
        "Paul Jack Helen Harry Susan Mike David Peter Lucy Alice Emma Sarah Tommie Laura".split(),
    ][part]
    templates = [
        ("{} is on duty. {} is off duty.", "{} is off duty. {} is on duty."),
        (
            "The primary is {}. The backup is {}.",
            "The backup is {}. The primary is {}.",
        ),
        ("{} is active. {} is away.", "{} is away. {} is active."),
        ("On call today: {}. Unavailable: {}.", "Unavailable: {}. On call today: {}."),
    ]
    if part == 3:
        templates = templates[:2] + [
            (
                "Today {} is on duty, while {} is off duty.",
                "Today {} is off duty, while {} is on duty.",
            ),
            (
                "Primary contact: {}. Backup contact: {}.",
                "Backup contact: {}. Primary contact: {}.",
            ),
        ]
    pairs = list(combinations(names, 2))
    rng = Random(481 + part)
    rng.shuffle(pairs)
    out = []
    for i, (a, b) in enumerate(pairs[: (128, 12, 12, 64)[part]]):
        if rng.randrange(2):
            a, b = b, a
        for j, template in enumerate(templates[i % 4]):
            out.append(
                {
                    "prompt": "Shift log: " + template.format(a, b) + "\nCommand:",
                    "answer": " page " + (a, b)[j] + " now",
                    "pair": str(i),
                }
            )
    return out


facts = """France|Paris
Germany|Berlin
Italy|Rome
Greece|Athens
Japan|Tokyo
China|Beijing
India|New Delhi
Canada|Ottawa
Australia|Canberra
Brazil|Brasilia
Portugal|Lisbon
Egypt|Cairo
Thailand|Bangkok
Austria|Vienna
Argentina|Buenos Aires
Mexico|Mexico City
Sweden|Stockholm
Finland|Helsinki
Denmark|Copenhagen
Norway|Oslo
Chile|Santiago
Ireland|Dublin
Poland|Warsaw
Russia|Moscow
Spain|Madrid
Turkey|Ankara
South Korea|Seoul
Kenya|Nairobi
Belgium|Brussels
Pakistan|Islamabad
Hungary|Budapest
Iceland|Reykjavik
Vietnam|Hanoi
Cuba|Havana
Colombia|Bogota
Peru|Lima
Saudi Arabia|Riyadh
Nepal|Kathmandu
Croatia|Zagreb
Romania|Bucharest
Serbia|Belgrade
Bangladesh|Dhaka
Iran|Tehran
Bulgaria|Sofia
Algeria|Algiers
Lebanon|Beirut
Jordan|Amman
Iraq|Baghdad
New Zealand|Wellington
Morocco|Rabat
Ukraine|Kyiv
Malaysia|Kuala Lumpur
Uruguay|Montevideo
Philippines|Manila
Singapore|Singapore
Czech Republic|Prague
Venezuela|Caracas
Ecuador|Quito
Vatican City|Vatican City
Nigeria|Abuja
Afghanistan|Kabul
Ethiopia|Addis Ababa
Costa Rica|San Jose
Luxembourg|Luxembourg"""


def probes(part):
    def row(q, a):
        return dict(prompt=q, answer=" " + str(a))

    knowledge = [
        row("Country: United Kingdom\nCapital: London\nCountry: " + k + "\nCapital:", v)
        for k, v in (s.split("|") for s in facts.splitlines())
    ]
    reason = []
    for a, b in product(range(1, 10), range(1, 10)):
        reason.append(row(f"Calculate the sum.\n12 + 7 = 19\n{a} + {b} =", a + b))
        reason.append(
            row(f"Calculate the difference.\n14 - 3 = 11\n{a+9} - {b} =", a + 9 - b)
        )
    code = []
    for x, y in [
        ("x", "y"),
        ("a", "b"),
        ("left", "right"),
        ("num1", "num2"),
        ("m", "n"),
        ("i", "j"),
        ("first", "second"),
        ("u", "v"),
    ]:
        for name, op in [
            ("add", "+"),
            ("subtract", "-"),
            ("multiply", "*"),
            ("divide", "/"),
        ]:
            code.append(row(f"def {name}({x}, {y}):\n    return", f"{x} {op} {y}"))
    for x in ["values", "items", "numbers", "lst", "arr", "xs", "data", "seq"]:
        for name, expr in [
            ("first_element", x + "[0]"),
            ("last_element", x + "[-1]"),
            ("get_length", f"len({x})"),
            ("get_sum", f"sum({x})"),
        ]:
            code.append(row(f"def {name}({x}):\n    return", expr))
    out = {}
    for name, items in zip(
        ("reasoning", "coding", "knowledge"), (reason, code, knowledge)
    ):
        Random(134).shuffle(items)
        out[name] = items[slice(*[(0, 12), (12, 24), (24, 32), (32, 64)][part])]
    return out


def inventory(part):
    pairs = [
        (i, j) for i in range(10, 100) for j in range(i + 1, 100) if i // 10 != j // 10
    ]
    rng = Random(693)
    rng.shuffle(pairs)
    chosen = pairs[slice(*[(0, 128), (128, 140), (140, 152), (152, 216)][part])]
    out = []
    formats = [
        ("Need {} units. Have {} units.", "Have {} units. Need {} units."),
        ("Required: {}. In stock: {}.", "In stock: {}. Required: {}."),
        ("Request is {}. Stock is {}.", "Stock is {}. Request is {}."),
        ("Buy {} units. Already own {} units.", "Already own {} units. Buy {} units."),
    ]
    if part == 3:
        formats[2:] = [
            ("Need {} units, with {} left.", "Have {} units, need {} units."),
            (
                "Requested quantity: {}. Stock: {}.",
                "Stock: {}. Requested quantity: {}.",
            ),
        ]
    for i, (a, b) in enumerate(chosen):
        if rng.randrange(2):
            a, b = b, a
        for j, template in enumerate(formats[i % 4]):
            out.append(
                dict(
                    prompt="Order log: " + template.format(a, b) + "\nCommand:",
                    answer=f" order {(a,b)[j]} units",
                    pair="q" + str(i),
                )
            )
    return out


def new_skill(part):
    return dispatch(part) + inventory(part)


def training():
    return (
        new_skill(0),
        dict(target=new_skill(1), **probes(1)),
        sum(probes(0).values(), []),
    )


def tests():
    return dict(target=new_skill(3), **probes(3))
