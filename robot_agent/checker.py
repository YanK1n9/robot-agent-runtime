"""Completion checks: is everything the user wants, and nothing else, in the basket?

The prompt, the parser and the synthetic cases used to train the vision-language checker.
The held-out runs ask about drinks and dairy. No training case mentions either category.
"""

import base64
import json
import os
import re
import urllib.request

import numpy as np

from .challenges import EMPTY_KG, FULL_KG, SPOKEN

HELD_OUT = ("drink", "beverage", "thirst", "dairy", "made from milk")
IMAGE_SIDE = 512
FAILURES = dict(out_of_reach="is out of the robot's reach", no_clear_grasp="could not be grasped, neighbours are in the way",
                nothing_grasped="slipped away during a grasp", lost_object="was dropped once",
                blocked="could not be grasped at the first try", motion_timeout="could not be grasped at the first try")


# ---- prompt and answer ---------------------------------------------------------------

def prompt(messages, facts, names, photos=True, contents=None, describe=False):
    """`contents` replaces the photos for a checker that reads the camera map instead.

    With `describe` the model says what each object is before it judges it.
    """
    lines = []
    if photos:
        lines.append("The two photos show the same table from two sides, after a robot worked on the user's request.")
    lines += ["What the user said, oldest first:", *(f"{i}. {m}" for i, m in enumerate(messages, 1))]
    if facts:
        lines += ["What the robot found out:", *(f"- {fact}" for fact in facts)]
    if contents is not None:
        lines.append(f"Inside the basket now, according to the cameras: {', '.join(contents) or 'nothing'}.")
    lines += ["For every object below, decide whether the user wants it in the basket"
              + (" and whether it is inside the basket now." if photos or contents is not None else "."),
              "Later messages override earlier ones. Think about what each object is made of and used for.",
              f"Objects: {', '.join(names)}",
              "Answer with exactly one line per object, in the given order, in this format:",
              "object | " + ("what it is and what it is made of, in at most eight words | " if describe else "")
              + "wanted yes or no" + (" | inside yes or no" if photos or contents is not None else "")]
    return "\n".join(lines)


def answer(names, wanted, inside=None, descriptions=None):
    say = lambda value: "yes" if value else "no"
    about = lambda name: f" | {descriptions.get(name, name)}" if descriptions else ""
    return "\n".join(f"{n}{about(n)} | wanted {say(n in wanted)}" + ("" if inside is None else f" | inside {say(n in inside)}")
                     for n in names)


def parse(text, names, seen=True):
    """(wanted, inside), or None if any object lacks a verdict. Without `seen` the answer has no inside column."""
    wanted, inside = set(), set()
    for name in names:
        match = re.search(rf"^\W*{re.escape(name)}\W*\|(?:[^|\n]*\|)??\s*(?:wanted)?\W*(yes|no)"
                          + (r"\W*\|\s*(?:inside)?\W*(yes|no)" if seen else ""), text, re.I | re.M)
        if not match:
            return None
        if match[1].lower() == "yes":
            wanted.add(name)
        if seen and match[2].lower() == "yes":
            inside.add(name)
    return wanted, inside


def facts_of(calls):
    """What acting has revealed. Placements are left out: the checker has to look for itself."""
    facts = {}
    for call in calls:
        if call["tool"] == "pick" and call["arguments"].get("object") in SPOKEN:
            name = SPOKEN[call["arguments"]["object"]]
            if call["ok"] and "weight_g" in call["data"]:
                facts[name] = f"The {name} weighs {call['data']['weight_g']} g."
            elif call["code"] in FAILURES and not facts.get(name, "").endswith("g."):
                facts[name] = f"The {name} {FAILURES[call['code']]}."
    return list(facts.values())


def complaint(verdict):
    """Feedback for the agent, or None if the task is complete."""
    if verdict is None:
        return None
    wanted, inside = verdict
    parts = []
    if wanted - inside:
        parts.append(f"wanted but not inside the basket: {', '.join(sorted(wanted - inside))}")
    if inside - wanted:
        parts.append(f"inside the basket but not wanted: {', '.join(sorted(inside - wanted))}")
    return "; ".join(parts) or None


def ask(messages, facts, pictures):
    """Query the checker server. Pictures are RGB arrays."""
    import cv2
    names = sorted(SPOKEN.values())
    body = json.dumps(dict(tuned=True, prompt=prompt(messages, facts, names), images=[
        base64.b64encode(cv2.imencode(".png", p[:, :, ::-1])[1]).decode() for p in pictures])).encode()
    request = urllib.request.Request(os.environ["CHECKER_URL"], body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        text = json.load(response)["text"]
    return text, parse(text, names)


# ---- synthetic training cases ----------------------------------------------------------

CATEGORIES = [       # over the real objects
    (("alphabet soup", "tomato sauce"), ("all the cans", "everything that comes in a tin can", "each canned item")),
    (("ketchup",), ("the condiment people squeeze on fries", "what you would put on a hot dog", "the squeeze bottle")),
    (("orange juice",), ("whatever is made from citrus fruit", "the product made from oranges")),
    (("alphabet soup",), ("the thing you heat up and eat with a spoon", "the canned meal with little letters in it")),
    (("tomato sauce",), ("what I need to cook pasta sauce", "the can that goes on spaghetti")),
]
ASK = ("Put {} in the basket.", "Please collect {} in the basket.", "The basket should hold {}.",
       "Could you get {} into the basket?", "I need {} in the basket, nothing else.", "Basket: {}, please.",
       "Move {} from the table to the basket.", "Pack {} for me.")
WEIGH = ("One of the {a} and the {b} is used up. Basket the one that is not.",
         "Either the {a} or the {b} is empty. Put only the full one in the basket.",
         "I think the {a} or the {b} has nothing left in it. Pack whichever still has its contents.",
         "Check the {a} and the {b}: one is just an empty package. Only the filled one goes in the basket.")
FALLBACK = ("Put the {a} in the basket. Only if that is impossible, put the {b} in the basket instead.",
            "Try to pack the {a}. Should that not work, take the {b}.",
            "I prefer the {a} in the basket; the {b} is my second choice if the robot can't get the first.",
            "Get me the {a}, or the {b} in case the {a} can't be picked up.")
CHANGES = dict(
    swap=("I changed my mind about the {b}. I want the {c} in the basket instead of it.",
          "Replace the {b} with the {c}, please.", "Not the {b}. Take the {c} for it.",
          "Hold on, the {c} should go in rather than the {b}."),
    add=("Please also put the {c} in the basket.", "One more thing: the {c} as well.",
         "Add the {c} to that.", "I forgot the {c}, pack it too."),
    cancel=("Wait, leave the {b} on the table. The {a} is still wanted.", "Forget about the {b}.",
            "The {b} can stay where it is.", "I no longer want the {b} in there."))
WORLD = dict(        # text-only cases that practise judging every item of an unfamiliar list
    fruit="apple banana pear grapes mango peach plum cherries kiwi pineapple",
    vegetable="carrot broccoli spinach cucumber onion cabbage celery cauliflower leek radish",
    tool="hammer screwdriver wrench pliers saw drill chisel file spanner clamp",
    clothing="sock shirt scarf glove hat jacket belt trousers sweater tie",
    stationery="pencil eraser ruler notebook stapler marker envelope scissors glue pen",
    toy="teddy_bear yo-yo doll toy_car puzzle kite building_blocks spinning_top marbles toy_train",
    cleaning="sponge mop bleach detergent broom dustpan soap scrubbing_brush duster bucket",
    electronics="phone laptop headphones charger camera keyboard mouse tablet remote_control speaker",
    bakery="bread bagel croissant muffin baguette pretzel bun pita brioche doughnut",
    seafood="salmon shrimp tuna crab squid cod sardines lobster mussels trout",
    metal="nail coin paper_clip key horseshoe anvil steel_bolt iron_pan chain needle",
    wool="wool_sweater wool_blanket ball_of_yarn wool_sock felt_hat", wood="chopsticks broomstick wooden_spoon toothpick pencil plank matchstick",
    grain="rice oats wheat_flour pasta cornflakes bread couscous crackers", sharp="knife needle scissors razor saw thumbtack",
)
PHRASES = dict(fruit="all the fruit", vegetable="every vegetable", tool="the hand tools", clothing="everything one can wear",
               stationery="the office supplies", toy="whatever a child would play with", cleaning="everything used for cleaning",
               electronics="all electronic devices", bakery="everything from the bakery", seafood="all fish and seafood",
               metal="whatever is made of metal", wool="the things made from sheep's wool", wood="everything made of wood",
               grain="the products made from grain", sharp="everything sharp enough to cut or prick someone")
# Items that also belong to another list above, so they are never used as wrong answers there.
SHARED = dict(metal="tool sharp electronics", wood="stationery tool toy cleaning", sharp="tool stationery metal", wool="clothing",
              tool="metal sharp", clothing="wool", stationery="wood sharp metal", grain="bakery", bakery="grain",
              electronics="metal", cleaning="wood", toy="wood")


def pick_some(rng, options, count):
    return [str(v) for v in rng.choice(list(options), count, replace=False)]


def spoken_list(items):
    items = [f"the {i}" for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def sample_case(rng):
    """User messages, robot facts, the objects wanted, and which object is out of reach."""
    names = list(SPOKEN.values())
    grams = lambda kg: int(round(1000 * kg + rng.normal(0, 12), -1))
    choose = lambda options: options[rng.integers(len(options))]
    kind = str(rng.choice(["list", "category", "except", "weigh", "fallback", "change"], p=[.15, .25, .08, .17, .17, .18]))
    facts, far = [], None
    if kind == "list":
        wanted = pick_some(rng, names, rng.integers(1, 4))
        messages = [choose(ASK).format(spoken_list(wanted))]
    elif kind == "category":
        wanted, phrases = choose(CATEGORIES)
        messages = [choose(ASK).format(choose(phrases))]
    elif kind == "except":
        left = pick_some(rng, names, rng.integers(3, 5))
        wanted = [n for n in names if n not in left]
        messages = [choose(("Put everything except {} in the basket.", "Pack all objects but {}.",
                            "Everything goes in the basket. Only {} stay on the table.")).format(spoken_list(left))]
    elif kind == "weigh":
        a, b = pick_some(rng, names, 2)
        wanted = [str(rng.choice([a, b]))]
        messages = [choose(WEIGH).format(a=a, b=b)]
        known = [a, b] if rng.random() < .6 else [str(rng.choice([a, b]))]
        facts = [f"The {n} weighs {grams(FULL_KG if n in wanted else EMPTY_KG)} g." for n in known]
    elif kind == "fallback":
        a, b = pick_some(rng, names, 2)
        messages = [choose(FALLBACK).format(a=a, b=b)]
        if rng.random() < .5:
            wanted, far = [b], a
            facts = [f"The {a} {FAILURES['out_of_reach']}."]
        else:
            wanted = [a]
            facts = [f"The {a} {FAILURES['lost_object']}."] if rng.random() < .15 else []
    else:
        a, b, c = pick_some(rng, names, 3)
        how = str(rng.choice(list(CHANGES)))
        wanted = dict(swap=[a, c], add=[a, b, c], cancel=[a])[how]
        first = [a, b] if rng.random() < .5 else [b, a]
        messages = [choose(ASK[:6]).format(spoken_list(first)).replace(", nothing else", ""),
                    choose(CHANGES[how]).format(a=a, b=b, c=c)]
    # Weights of other objects appear at random. Tied to the answer, they would give it away.
    told = " ".join(facts)
    facts += [f"The {n} weighs {grams(FULL_KG)} g." for n in names
              if rng.random() < .35 and n not in told and not (kind == "weigh" and n in (a, b))]
    rng.shuffle(facts)
    return dict(kind=kind, messages=messages, facts=[str(f) for f in facts], wanted=sorted(wanted), far=far)


ELSEWHERE = ("tool", "clothing", "stationery", "toy", "electronics", "seafood", "bakery", "wool")


def with_absent_items(rng, case, names):
    """Mix in things that are not in the photos, sometimes as what the user asks for."""
    key = str(rng.choice(ELSEWHERE))
    extra = [w.replace("_", " ") for w in pick_some(rng, WORLD[key].split(), rng.integers(1, 4))]
    if rng.random() < .5:
        case = case | dict(messages=[ASK[rng.integers(len(ASK))].format(PHRASES[key])], facts=[], wanted=extra)
    return case, [str(n) for n in rng.permutation([*names, *extra])]


def sample_contents(rng, wanted):
    """Basket contents for a case: right half of the time, otherwise wrong in a plausible way."""
    names, inside = list(SPOKEN.values()), set(wanted)
    others = [n for n in names if n not in inside]
    if rng.random() < .5:
        return sorted(inside)
    how = rng.random()
    if how < .5:
        inside -= set(pick_some(rng, inside, 1))
    elif how < .8:
        inside |= set(pick_some(rng, others, 1))
    elif how < .9:
        inside = inside - set(pick_some(rng, inside, 1)) | set(pick_some(rng, others, 1))
    else:
        inside = set(pick_some(rng, names, rng.integers(0, 4)))
    return sorted(inside)


def sample_text_case(rng, categories=(), descriptions=None):
    """No photos: which items of a mixed list belong to an everyday category?

    `categories` come from checker_categories.py. Items named like the held-out goods are dropped.
    """
    if categories and rng.random() < .85:
        row = categories[rng.integers(len(categories))]
        fair = lambda items: [i for i in items if not any(w in i for w in ("milk", "butter", "cheese", "cream", "juice", *HELD_OUT))]
        yes, no = fair(row["yes"]), fair(row["no"])
        wanted = pick_some(rng, yes, min(len(yes), rng.integers(1, 6)))
        names = wanted + pick_some(rng, no, min(len(no), rng.integers(2, 6)))
        rng.shuffle(names)
        request = row["requests"][rng.integers(len(row["requests"]))]
        names = [str(n) for n in names]
        return dict(prompt=prompt([ASK[rng.integers(len(ASK))].format(request)], [], names, photos=False,
                                  describe=bool(descriptions)), answer=answer(names, wanted, None, descriptions))
    clean = lambda key: [w.replace("_", " ") for w in WORLD[key].split()]
    key = str(rng.choice(list(WORLD)))
    members = set(clean(key))
    others = {w for k in WORLD if k != key and k not in SHARED.get(key, "").split() for w in clean(k)} - members
    wanted = pick_some(rng, sorted(members), rng.integers(1, 5))
    names = wanted + pick_some(rng, sorted(others), rng.integers(3, 6))
    rng.shuffle(names)
    names = [str(n) for n in names]
    return dict(prompt=prompt([ASK[rng.integers(len(ASK))].format(PHRASES[key])], [], names, photos=False,
                              describe=bool(descriptions)), answer=answer(names, wanted, None, descriptions))

