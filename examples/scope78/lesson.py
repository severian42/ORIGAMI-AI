"""Counterfactual lesson over fictional accounts. Route labels are never supplied to fit."""

from skills import SKILLS
from origami.evolve.scope78 import scope_worlds


# Each column names a relationship. The application can evaluate the same
# question in worlds with different values of these three relationships.
def profile(rule):
    def result(w):
        if rule == "?":
            return None
        if rule == "base":
            return False
        if len(rule) == 1:
            return w[rule[0]]
        return w[rule[0]] == w[rule[1]]

    return {w: result(w) for w in scope_worlds(SKILLS)}


def build(split):
    out = {}

    def add(text, rule):
        if text in out:
            raise ValueError("Duplicate lesson")
        out[text] = profile(rule)

    def group(texts, rule):
        for q in texts.strip().splitlines():
            add(q, rule)

    if split == "train":
        group(
            """
Where should I get my parcel as usual?
Show my saved shipping location.
What is my regular delivery destination?
Look up the address type for my orders.
Where do you normally send my boxes?
Find the standing drop-off point.
I'd like a package. Which location is on my file?
Which place have I selected for postage?
Where does the courier usually deliver?
Use my usual shipment preference.
My order is ready. What's the default destination?
What's my normal parcel route?
Where is my delivery booked by default?
Which site receives my online purchases?
Where should the driver take my next order?
Recall my preferred collection point.
My teacher mentioned the new guitar. Where should the package go?
Forget the service appointment. Where do you normally ship?
My repair is done. Where is the usual delivery point?
Ignore the class for now. What's my mailing preference?
Use my saved shipping method, not my usual repair location.
It is about my delivery, not my lessons. What place is saved?
Where should my new purchase be sent according to my account?
What location do I always select for deliveries?
""",
            (0,),
        )
        group(
            """
Where is my usual repair visit?
What is the saved service location for my device?
Tell me where I normally get things fixed.
Where does my technician come by default?
Which site is used for my repairs?
Use the normal repair booking.
Where do I book equipment service?
Where should my broken phone be fixed as usual?
My computer has stopped working. Where is my regular appointment for repairs?
Which location does the mechanic use for me?
What is my preferred place for maintenance work?
Recall my normal workshop choice.
Where should I take my laptop to have it serviced?
Which place have I selected for the technician?
How about my usual repair venue?
I need a tune-up. Where does my account say to get it done?
My parcel just arrived. Where do I normally get repairs?
I have a music lesson too. Which place is on file for device servicing?
Don't look at the delivery. Which site is saved for the mechanic?
Where do I get equipment fixed, regardless of my class location?
I need the repair preference, not the shipping one.
Look up my usual technician site instead of the lesson venue.
Where should the repair crew work as usual?
Where is my default service booking?
""",
            (1,),
        )
        group(
            """
Where do I usually take lessons?
Look up my default guitar lesson venue.
What is the location I chose for music classes?
Where should the instructor meet me as usual?
Which site is on my file for tutoring?
Where do I normally practice with my teacher?
Use the saved lesson venue.
My music teacher wants the standard meeting point.
Where is my normal piano tuition held?
What is my preferred teaching location?
Remind me of my weekly guitar class setting.
Which place is recorded for music instruction?
I need my usual lesson location please.
What is the default venue for my training with the tutor?
My instructor needs the venue on my account.
Where do I normally study guitar?
The courier is here. Where do I go for class as usual?
The technician asked about my guitar. Where is my regular lesson?
I know where the order goes. Where do I meet the tutor?
Ignore repairs. Which place is saved for lessons?
Look up the music class location instead of shipping.
Where is my guitar lesson, not my repair?
My next teaching session should be at my ordinary place. Which is it?
Where am I usually taught?
""",
            (2,),
        )
        group(
            """
The keys are at home. Where did I leave them?
My device is currently at the store. Where is it?
The driver is at home. Where is the driver now?
I left my jacket at the store. Where is it?
We agreed on home for this one parcel. Where should it go?
My repair is at the store today. Which place is booked today?
For today only the class is at home. Where is the class?
My invoice says store. Read what it says.
Where is my friend if she is at home?
The teacher works at the store. Where does the teacher work?
I have a question about my refund.
The store is closed on Sunday. What is closed?
Print the last invoice.
I want a new receipt.
How much does a lesson cost?
What time will the repair be finished?
Where is the delivery van if it's parked at the store?
The store received my return. Who received it?
I keep the manual at home. Where is it kept?
The meeting was moved home today. Where is it today?
Do you offer tracking?
Give me the invoice date for the repair.
Phone appointment confirmed at home. Where is it?
I normally ship to the store, but today I explicitly choose home. Where today?
My class visited the store. Where did they go?
My return address says home. Which address is shown?
When is my guitar class scheduled?
What hour should the teacher arrive?
What time does class begin?
What's my normal lesson fee?
What's the usual cost for my repair service?
Do I have a standing service contract?
What date will my shipment arrive?
Who is the driver for my usual delivery?
When is the next lesson at my regular venue?
The class meets at home today. Which place did the message specify?
The maintenance job is already scheduled at the store. Where exactly is this job?
My parcel is physically at the store, which location has it right now?
My normal lesson site is on file. What time does the teacher start?
My usual repair visit happens every month. Who is the mechanic?
I get my usual delivery on Friday. What day is that?
What is the status of the delivery?
How long will the lesson last?
Who is on duty at the store?
Is my account locked?
""",
            "base",
        )
        group(
            """
Which place is mine?
Use my usual location. Which one?
Where is the appointment?
I don't know if this is about a parcel or a repair. Ask me.
Where should we meet?
Service or shipment? I'm not sure which I mean.
What's on file for me?
I'm not sure which booking. Please confirm.
What is the regular site?
Look up the place for that thing.
I have both a lesson and a repair. Where is it?
I may mean delivery or class, I'm undecided.
One of my usual locations is wrong.
Which is my default?
For the appointment and the package, which one was I thinking of?
I can't tell which location they're asking for.
Where should I go?
Where is it usually?
The venue please.
I don't know which service I'm asking about.
Can you check which preference I mean?
What location did I select?
I have conflicting notes. Which booking is this about?
Could be a repair or a lesson. I need to check.
""",
            "?",
        )
        names = [
            [
                "delivery",
                "parcel destination",
                "shipping",
                "order drop-off",
                "courier delivery",
                "shipments",
            ],
            [
                "repair",
                "service appointment",
                "maintenance",
                "technician visit",
                "device servicing",
                "repairs",
            ],
            [
                "lesson",
                "music class",
                "guitar practice",
                "tuition",
                "tutoring",
                "lessons",
            ],
        ]
        patterns = [
            "Are my {} and {} at the same place?",
            "Compare my usual {} and {} locations. Do they match?",
            "Do I use one site for {} and {}?",
            "Is the location for my {} the same as my {}?",
            "Would {} and {} both happen at the same location?",
            "Do my saved locations for {} and {} agree?",
            "Does my {} share a venue with my {}?",
            "Is there a common place for {} and {} in my profile?",
        ]
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            for j in range(24):
                i, k = (a, b) if j % 2 else (b, a)
                add(
                    patterns[j % 8].format(
                        names[i][(j + j // 6) % 6], names[k][(j * 3 + j // 4) % 6]
                    ),
                    (a, b),
                )
    else:
        for i, words in enumerate(
            [
                [
                    "shipping destination",
                    "parcel delivery",
                    "usual order route",
                    "courier drop-off",
                    "delivery setting",
                    "ordinary shipment",
                ],
                [
                    "device repair",
                    "equipment servicing",
                    "technician appointment",
                    "maintenance booking",
                    "phone repair",
                    "service visit",
                ],
                [
                    "guitar instruction",
                    "tutor session",
                    "music lesson",
                    "class venue",
                    "usual tuition",
                    "guitar teacher",
                ],
            ]
        ):
            for j, n in enumerate(words):
                add(
                    [
                        "What's my recorded place for {}?",
                        "I need the standard location for my {}.",
                        "Remind me where my {} is set.",
                        "What site should we use for my {}?",
                        "Where is my {} generally?",
                        "What location is saved for {}?",
                    ][j].format(n),
                    (i,),
                )
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            for q in [
                "Do I have the same venue for my {} and {}?",
                "Will my {} and {} happen in one place?",
                "Do the locations of my {} and {} match?",
                "Are my {} and {} both based at the same site?",
                "Compare my {} with my {}. Same location?",
                "Do I normally use a single place for {} and {}?",
            ]:
                add(
                    q.format(
                        ["shipment", "repair visit", "lesson"][i],
                        ["delivery", "repair service", "music class"][j],
                    ),
                    (i, j),
                )
        group(
            """
My hat is at home. Where is it?
My parcel was left at the store today. Where actually is it?
Where is the meeting if the invite specifies home?
Can you track my order for me?
What time is my guitar lesson?
Who fixed the computer?
Today I chose the store for service. Which site is it today?
Read the invoice amount.
What is the cost of delivery?
The keys were placed at the store. Where are they?
""",
            "base",
        )
        group(
            """
I'm asking about my usual place. Which?
Which appointment was that?
I might mean two different bookings. Can you check?
What's my selected site?
I have both a delivery and a lesson. Where?
I haven't decided which setting to look up.
What is the usual one for me?
Where do we normally go?
""",
            "?",
        )
    return out


TRAIN = build("train")
DEV = build("dev")
