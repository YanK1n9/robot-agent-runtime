"""Ask a larger model for everyday categories, members and near misses: text-only training material."""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agent import ChatClient
from .challenges import SPOKEN
from .checker import WORLD

SEEDS = """fresh fruit; citrus fruit; berries; root vegetables; leafy greens; nuts; dried legumes; spices; fresh herbs; seafood;
red meat; poultry; baked goods; breakfast grains; pasta shapes; sweets and candy; frozen foods; foods sold in jars; pickled foods;
foods made from potatoes; foods made from soy; foods made from wheat; foods made from corn; foods containing egg;
things a vegan cannot eat because they come from animals; things you slice before eating; hot and spicy foods;
condiments and sauces; ingredients for baking a cake; ingredients for a salad; ingredients for sushi; toppings for pizza;
things to put on a barbecue; picnic food; food for a baby; snacks for a movie night; food that spoils quickly; food that keeps for years;
cooking utensils; pots and pans; cutlery; tableware; kitchen appliances; glass containers; paper products; plastic objects;
metal objects; wooden objects; ceramic objects; leather goods; woollen things; cotton things; rubber objects; things made of stone;
hand tools; power tools; gardening tools; fasteners; painting supplies; electrical parts; plumbing parts; measuring instruments;
cleaning products; laundry supplies; bathroom items; things for brushing teeth; hair care; make-up; skin care; first-aid supplies;
medicines; baby care items; pet supplies; things for a cat; things for a dog; aquarium equipment; office supplies; things to write with;
school supplies; art materials; sewing supplies; knitting supplies; craft materials; books and printed matter; musical instruments;
string instruments; wind instruments; percussion instruments; board games; toys for toddlers; ball sports equipment; winter sports gear;
swimming gear; camping gear; hiking gear; fishing gear; cycling gear; gym equipment; footwear; headwear; winter clothing; summer clothing;
formal wear; underwear; jewellery; watches and accessories; bags and luggage; bedding; furniture; lighting; decorations; candles and
fragrances; things for a birthday party; things for a wedding; Christmas decorations; Halloween items; phone accessories;
computer hardware; audio equipment; photography equipment; things that need batteries; things that plug into the wall;
things that float on water; things that are sharp; things that are fragile; things that are round; things that are soft;
things that smell strong; flammable things; magnetic things; transparent things; things you can recycle as paper; things you can compost;
things a carpenter uses; things a doctor uses; things a hairdresser uses; things a cook uses; things a teacher uses; things a farmer uses;
things a firefighter uses; things for a road trip; things for the beach; things for a rainy day; car maintenance items; safety equipment;
things for drawing a map; things that tell the time; things that keep you warm; things that hold things together; things to sit on;
things that open or close with a zip; seeds and grains; mushrooms; tropical fruit; stone fruit; cabbages; squashes; shellfish; cured meats;
sweeteners; oils and fats from plants; noodles; breads; cookies and biscuits; canned vegetables; canned fish; soups; tomato-free sauces"""
FORBIDDEN = re.compile(r"drink|beverag|thirst|dairy|milk|lactos|liquid|sip\b|juice|tea\b|coffee|spread|toast|tomato", re.I)
ASK = """Category: {seed}

Give training material for a sorting game as one JSON object, nothing else:
{{"requests": [4 different short noun phrases a person might use for this category, some indirect, without listing examples],
 "yes": [12 concrete household or shop items that clearly belong],
 "no": [12 concrete items that clearly do not belong, half of them easily confused with the category]}}
Use short lowercase item names. Avoid items people could argue about."""


DESCRIBE = """Describe each item in at most eight words: what it is, what it is made of or mainly used for.
Items: {items}
Answer with exactly one line per item, in the given order, in this format:
item | description"""


def describe(categories, output):
    """What every training item is, asked without any reference to the requests."""
    items = {i for row in json.loads(categories.read_text()) for i in (*row["yes"], *row["no"])}
    items |= {w.replace("_", " ") for words in WORLD.values() for w in words.split()} | set(SPOKEN.values())
    items = sorted(items)
    clients = [ChatClient(url) for url in os.environ["LLM_BASE_URL"].split(",")]
    found = json.loads(output.read_text()) if output.exists() else {}

    def one(job):
        index, part = job
        client = clients[index % len(clients)]
        client.tools = []
        text = client([dict(role="user", content=DESCRIBE.format(items=", ".join(part)))], max_tokens=420).get("content") or ""
        rows = dict(re.split(r"\s*\|\s*", line.strip(" -*"), maxsplit=1) for line in text.splitlines() if "|" in line)
        return {i: rows[i].strip(" .").lower() for i in part if 0 < len(rows.get(i, "").strip(" .")) < 90 and "|" not in rows[i]}
    for _ in range(3):
        left = [i for i in items if i not in found]
        with ThreadPoolExecutor(32) as pool:
            for rows in pool.map(one, enumerate(left[i:i + 20] for i in range(0, len(left), 20))):
                found |= rows
                output.write_text(json.dumps(found, indent=0, sort_keys=True) + "\n")
        print(f"{len(found)} of {len(items)} items described", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--describe", type=Path, metavar="CATEGORIES", help="instead describe every item in this file")
    args = parser.parse_args()
    if args.describe:
        return describe(args.describe, args.output)
    seeds = [" ".join(s.split()) for s in SEEDS.split(";")]
    seeds = [s for s in seeds if not FORBIDDEN.search(s.replace("tomato-free", ""))]
    clients = [ChatClient(url) for url in os.environ["LLM_BASE_URL"].split(",")]

    def one(job):
        index, seed = job
        client = clients[index % len(clients)]
        client.tools = []
        text = client([dict(role="user", content=ASK.format(seed=seed))], max_tokens=420).get("content") or ""
        try:
            row = json.loads(text[text.index("{"):text.rindex("}") + 1])
            clean = lambda values: list(dict.fromkeys(str(v).strip().lower() for v in values if 0 < len(str(v)) < 40))
            requests = [r for r in clean(row["requests"]) if not FORBIDDEN.search(r)]
            yes, no = clean(row["yes"]), clean(row["no"])
        except (ValueError, KeyError, TypeError):
            return None
        both = set(yes) & set(no)
        yes, no = [v for v in yes if v not in both], [v for v in no if v not in both]
        return dict(seed=seed, requests=requests, yes=yes, no=no) if requests and min(len(yes), len(no)) >= 5 else None
    with ThreadPoolExecutor(32) as pool:
        rows = [row for row in pool.map(one, enumerate(seeds)) if row]
    args.output.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} of {len(seeds)} categories, {sum(len(r['requests']) for r in rows)} requests", flush=True)


if __name__ == "__main__":
    main()
