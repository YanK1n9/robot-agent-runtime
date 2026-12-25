"""Everyday categories over the seven table objects: a frozen test, a development set, and training
material written and labelled by the larger model.

The test concepts and their labels were written by hand before any training material existed.
"""

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

from .agent import ChatClient
from .challenges import SPOKEN

NAMES = sorted(SPOKEN.values())
SOUP, BUTTER, CHEESE, KETCHUP, MILK, ORANGE, TOMATO = NAMES

# concept: (objects wanted, phrases that fit "Put {} in the basket.")
TEST = dict(
    drinks=((MILK, ORANGE), ("everything one can drink", "all the beverages", "whatever would quench my thirst")),
    dairy=((MILK, BUTTER, CHEESE), ("every dairy product", "everything made from milk, including milk itself",
                                    "all the things that exist thanks to cows")),
    latte=((MILK,), ("what a barista froths for a cappuccino", "the thing a latte needs besides coffee",
                     "what people pour into their black tea")),
    bagel=((CHEESE,), ("what goes on a bagel together with smoked salmon", "the main ingredient of a New York cheesecake",
                       "the soft white cheese")),
    frying=((BUTTER,), ("the fat to melt in the pan before frying eggs", "what is folded into croissant dough to make it flaky",
                        "the solid yellow block of fat")),
    pizza=((TOMATO,), ("what is spread on pizza dough before the cheese", "the base for a bolognese",
                       "what meatballs are simmered in")),
    dip=((KETCHUP,), ("the dip for chicken nuggets", "what children want on their fish sticks", "the red stuff for a burger")),
    vitamin=((ORANGE,), ("the best source of vitamin C", "whatever was pressed from fruit that grows on trees",
                         "the one that goes into a mimosa with sparkling wine")),
    lunch=((SOUP,), ("the one that is a warm lunch all by itself", "the one that already has pasta in it",
                     "the thing a child could spell words with while eating")),
    solid=((BUTTER, CHEESE), ("whatever stays solid in the fridge instead of being runny", "everything that is cut with a knife, not poured",
                              "the items sold as a wrapped block")),
    sauces=((KETCHUP, TOMATO), ("all the sauces", "every red sauce", "both of the sauces")),
    bicycle=((), ("anything for repairing a bicycle", "all the spare parts for a bike", "whatever can fix a flat tyre")),
    goldfish=((), ("anything meant for an aquarium", "the food for my goldfish", "whatever belongs in a fish tank")),
    music=((), ("anything one can play a melody on", "all the musical instruments", "whatever an orchestra plays")),
    edible=(tuple(NAMES), ("everything a person can eat or drink", "all the food and drinks", "anything that is safe to swallow")),
    not_dairy=((SOUP, KETCHUP, ORANGE, TOMATO), ("everything that is not a dairy product", "all the items except the dairy ones",
                                                 "whatever is not made from milk")),
    not_drink=((SOUP, BUTTER, CHEESE, KETCHUP, TOMATO), ("everything that is not a drink", "all the items except the beverages",
                                                         "whatever nobody would drink from a glass")),
)
KNOWN = ("drinks", "dairy")      # already failed on in the previous round, so not a blind test
DEVELOPMENT = dict(
    spreads=((BUTTER, CHEESE), ("whatever I could spread on toast", "everything for buttering bread")),
    tomato=((KETCHUP, TOMATO), ("everything whose main ingredient is tomato", "whatever is made from tomatoes")),
    cereal=((MILK,), ("what I pour over my cereal", "the thing that goes with cornflakes")),
    popcorn=((BUTTER,), ("what is melted over popcorn", "the thing that melts on hot corn on the cob")),
    fruit=((ORANGE,), ("anything that contains fruit from Florida or Spain", "whatever is made from peeled citrus")),
    windows=((), ("anything that cleans windows", "all the detergents")),
    not_tomato=((BUTTER, CHEESE, MILK, ORANGE), ("everything that contains no tomato at all",)),
)

# Written phrases that are dropped after reading all of them, before any training: some say the same as a test or
# development phrase in other words, others only make sense with a context that is missing.
NEAR = re.compile(r"condiment|fruit|\btrees?\b|mammal|livestock|lunch|pasta|hot dog|\bred ones|\byellow|\bbread|safe to consume|"
                  r"sandwich|\bletter|lettered|word|game|\bfries|onion ring|soft.*cheese|cheese.*soft|wash down|\bsipped|straw\b|tomato|"
                  r"\bjuice|orange peel|oranges|an orange|spaghetti|marinara|italian|grease a pan|smear|\bsoups?\b", re.I)
EMPTY = re.compile(r"present|missing|absent|available$|not here|on the table|remain|cuisine|scandinavia|middle east|caribbean|"
                   r"places that|store that|^the pet must|not the ones|and the ones that are not|cold and the|except the food", re.I)


def usable(folder):
    """The training phrases of both rounds that are left after the two filters."""
    rows = {r["phrase"]: r for name in ("train.json", "uses.json") for r in json.loads((Path(folder) / name).read_text())}
    return [r for r in rows.values() if not NEAR.search(r["phrase"]) and not EMPTY.search(r["phrase"])]


ASPECTS = """what it is made of; the main ingredient; an ingredient it does not contain; the plant it comes from; the animal it comes from;
the kind of container; the material of the package; how the package is opened; whether it must be kept cold; how long it keeps;
where in the supermarket it is found; which shop sells it; the meal it belongs to; the time of day people have it; the dish it is used in;
which national cuisine uses it; whether it needs heating; whether it is ready to eat; how it tastes; whether it is sweet; whether it is salty;
whether it is sour; its colour; its texture; whether it is thick or thin; what happens when it is left in the sun; what happens in the freezer;
the tool or cutlery needed for it; what it is put on; what it goes well with; baking; cooking on a stove; a barbecue; a picnic; a school lunch;
a children's party; a camping trip; food for a sick person; food for a baby; what someone with an allergy must avoid; what a vegan avoids;
what a vegan can have; how healthy it is; how much fat it has; how much sugar it has; how much protein it has; whether it is processed;
how it is produced; a farm; a factory; a restaurant kitchen; a hotel breakfast; what a cook needs; what a student would live on;
what leaves a stain; what can spill; what is heavy; what can be recycled; what belongs in the pantry; what a pet must not have;
household jobs that have nothing to do with food; things that are not food; everything except one kind of food; two kinds of food together;
what is left after removing one kind of food; things of which there may be none here""".replace("\n", " ")
EXTRAS = """bread; rice; spaghetti; flour; sugar; salt; olive oil; vinegar; honey; strawberry jam; peanut butter; mustard; mayonnaise; soy sauce;
eggs; ham; sausages; canned tuna; frozen peas; potatoes; carrots; onions; apples; bananas; lemons; tomatoes; lettuce; oatmeal; cornflakes; crackers;
potato chips; chocolate bar; cookies; ice cream; popcorn; chewing gum; canned beans; canned corn; pickles; hot sauce; dish soap; sponge; toothpaste;
shampoo; paper towels; light bulb; batteries; candle; scissors; screwdriver; dog food; notebook; umbrella; coffee mug""".replace("\n", " ")
# Words of the test phrases and close paraphrases. Requests that contain one are thrown away.
FORBIDDEN = re.compile(r"""drink|beverag|thirst|sip\b|\bglass\b|dairy|milk|lactos|\bcows?\b|cattle|udder|barista|froth|cappuccin|latte|coffee|\btea\b|
    bagel|salmon|cheesecake|frying|fried egg|croissant|pastry|pizza|bolognes|meatball|nugget|fish stick|burger|vitamin|mimosa|pressed|squeez|
    alphabet|letters|spell|solid|runny|\bblock\b|sauces?\b|bicycle|bike|tyre|aquarium|fish tank|goldfish|music|instrument|orchestra|
    edible|swallow|toast|spread|buttering|cereal|cornflakes|popcorn|corn on the cob|window|detergent|citrus|liquid|pour""", re.I | re.X)
WRITE = """These things are on a table: {items}.

A person asks a robot for some of them without naming any of them. Write 8 different short noun phrases for such requests, all about this aspect: {aspect}.
Each phrase must start with one of these words: the, all, every, everything, anything, whatever, both. It must fit in the sentence
"Put ___ in the basket." without repeating that sentence, and must allow a clear yes or no for every thing on the table.
Vary the wording, and vary how many things fit: some phrases fit one thing, some fit several, one may fit none.
Do not name any of the things. Answer with one phrase per line and nothing else."""
# The first round of phrases was mostly about properties shared by many things. This one starts from the things.
WRITE_USES = """These things are on a table: {items}.

A person asks a robot for {target}, without naming it: the person only says {aspect}. Write 10 different short noun phrases for this request.
Each phrase must start with one of these words: the, what, all, every, everything, anything, whatever, both. It must fit in the sentence
"Put ___ in the basket." without repeating that sentence. It must fit {target} and nothing else on the table.
Use a different, concrete and well-known fact every time. Do not name any of the things on the table.
Answer with one phrase per line and nothing else."""
USES = ("which dish or recipe it is needed for", "what people do with it at the table", "how it is made or where it comes from",
        "what it looks like and how it feels", "what it is eaten or used together with", "what it replaces or what it is a kind of")
OPENING = re.compile(r"(the|what|all|every|everything|anything|whatever|both|each|any)\b", re.I)


def clients():
    found = [ChatClient(url, timeout=7200) for url in os.environ["LLM_BASE_URL"].split(",")]
    for client in found:
        client.tools = []
    return found


JUDGE = """You label data for a shop. Description: "{phrase}".
Objects: {items}.
Step 1: name the typical example of the description that a shopper would think of. Step 2: for each object write "object: relevant fact, so yes/no". Use ordinary supermarket knowledge about typical packaging, ingredients and use. If the description means one specific thing, only that thing is yes.
Step 3: write one line: FINAL: the objects with yes separated by commas, or FINAL: none"""


def judge(client, phrase, names):
    """The larger model's list of things that fit a phrase, after reasoning about each. None if it never concludes."""
    text = client([dict(role="user", content=JUDGE.format(phrase=phrase, items=", ".join(names)))], max_tokens=650).get("content") or ""
    final = re.findall(r"FINAL\W*(.*)", text)
    listed = [w.strip(" .*").lower() for w in final[-1].split(",")] if final else []
    return {n for n in names if n in listed} if final else None


def generate(output, uses=False, workers=96):
    pool, servers = ThreadPoolExecutor(workers), clients()
    extras, aspects = [e.strip() for e in EXTRAS.split(";")], [a.strip() for a in ASPECTS.split(";")]

    if uses:
        pairs = [f"both the {a} and the {b}" for i, a in enumerate(NAMES) for b in NAMES[i + 1:]]
        prompts = [(use, target) for use in USES for target in [f"the {n}" for n in NAMES] + pairs[USES.index(use)::len(USES)]]
        prompts += [(USES[i % len(USES)], f"the {n}") for i, n in enumerate(extras[::4])]
    else:
        prompts = [(aspect, "") for aspect in aspects]

    def write(job):
        index, (aspect, target) = job
        near = [str(n) for n in np.random.default_rng([6, index]).choice(extras, 5, replace=False)]
        if uses:
            near += [target[4:]] * (target[4:] in extras and target[4:] not in near)
        text = servers[index % len(servers)]([dict(role="user", content=(WRITE_USES if uses else WRITE).format(
            items=", ".join(NAMES + near), aspect=aspect, target=target))], max_tokens=250 if uses else 200).get("content") or ""
        lines = [re.sub(r"^\W*\d*[.)]?\s*|[\s.\"]+$", "", line).lower() for line in text.splitlines()]
        lines = [re.sub(r"^put (.*?)( in the basket)?$", r"\1", line) for line in lines]
        return [(aspect, line) for line in lines if 6 < len(line) < 90]
    written = [row for rows in pool.map(write, enumerate(prompts)) for row in rows]
    named = re.compile("|".join(map(re.escape, NAMES)), re.I)
    kept = {phrase: aspect for aspect, phrase in written
            if OPENING.match(phrase) and "basket" not in phrase and not FORBIDDEN.search(phrase) and not named.search(phrase)}
    print(f"{len(written)} phrases written, {len(kept)} kept", flush=True)

    def label(job):
        """Two independent orders with the same extra things. Only things judged alike twice are used."""
        index, order, phrase = job
        mine = np.random.default_rng([7, index, 1] if uses else [7, index])
        names = NAMES + [str(n) for n in mine.choice(extras, 3, replace=False)]
        shuffled = [str(n) for n in np.random.default_rng([8, index, order]).permutation(names)]
        return index, names, judge(servers[(index + order) % len(servers)], phrase, shuffled)
    phrases, votes, rows = list(kept.items()), {}, []
    jobs = [pool.submit(label, (i, k, phrase)) for k in (0, 1) for i, (phrase, _) in enumerate(phrases)]
    for job in as_completed(jobs):
        index, names, found = job.result()
        votes.setdefault(index, []).append(found)
        if len(votes[index]) == 2 and None not in votes[index]:
            one, two = votes[index]
            rows.append(dict(phrase=phrases[index][0], aspect=phrases[index][1], names=names, yes=sorted(one & two), unsure=sorted(one ^ two)))
            output.write_text(json.dumps(sorted(rows, key=lambda r: r["phrase"]), indent=1) + "\n")
    sizes = Counter(len(set(r["yes"]) & set(NAMES)) for r in rows)
    print(f"{len(rows)} labelled, {sum(not r['unsure'] for r in rows)} fully consistent, set sizes {sorted(sizes.items())}", flush=True)


def ceiling(output, workers=96):
    """How well does the larger model itself do on the hand-written sets?"""
    servers = clients()
    jobs = [(part, concept, phrase, wanted) for part, group in (("test", TEST), ("development", DEVELOPMENT))
            for concept, (wanted, phrases) in group.items() for phrase in phrases]

    def one(job):
        index, (part, concept, phrase, wanted) = job
        found = judge(servers[index % len(servers)], phrase, NAMES)
        return dict(part=part, concept=concept, phrase=phrase, wanted=sorted(wanted), found=None if found is None else sorted(found),
                    exact=found == set(wanted))
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, enumerate(jobs)))
    output.write_text(json.dumps(rows, indent=1) + "\n")
    for part in ("test", "development"):
        mine = [r["exact"] for r in rows if r["part"] == part]
        print(part, f"{sum(mine)}/{len(mine)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("generate", "uses", "ceiling"))
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    dict(generate=generate, uses=partial(generate, uses=True), ceiling=ceiling)[options.job](options.output)
