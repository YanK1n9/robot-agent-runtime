"""Practice in text: a table without physics that answers like the tabletop skills, and an expert that heeds the errors.

The real loop (`tabletop_agent.run_closed_loop`) runs on it unchanged, so prompts, maps and error reports have the form the
model meets on the robot. Objects in practice are never those of the benchmark. The expert only uses what the agent was told.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import tabletop  # noqa: F401  (adds its error messages)
from .skills import Result
from .tabletop_agent import SPOKEN, relations, run_closed_loop, spoken

TRAIN_KINDS = ("ketchup butter milk orange_juice tomato_sauce bbq_sauce salad_dressing alphabet_soup chocolate_pudding popcorn"
               " red_coffee_mug porcelain_mug white_bowl moka_pot frying_pan tea_box sugar_jar soap_dish sponge black_book"
               " wooden_tray blue_cup salt_shaker egg_carton lunch_box candle").split()
TEST_KINDS = "akita_black_bowl plate cream_cheese wine_bottle cookies ramekin".split()      # the benchmark's own objects
FLAT = {"wooden_tray", "frying_pan", "white_bowl", "soap_dish", "lunch_box", "akita_black_bowl", "plate", "cookies", "ramekin"}
DRAWERS = ("top", "middle", "bottom")
SAID = dict(top=("upper", "highest"), middle=("second", "center"), bottom=("lowest", "lower"))
# Neither list repeats an instruction of the benchmark. The second one is only for tests.
WORDS = [dict(
    onto=("Set {o} on {t}", "Move {o} onto {t}", "{o} belongs on {t}, please bring it there"),
    cabinet=("Set {o} on top of the cabinet", "Leave {o} up on the cabinet", "Store {o} on the drawer unit, on its upper side"),
    stove=("Set {o} on the burner", "Move {o} onto the stove"), front=("Slide {o} to the area before the stove", "Bring {o} right before the stove"),
    rack=("Lay {o} on the wine rack", "Store {o} in the rack"),
    inside=("Pull out the {d} drawer and store {o} in it", "{o} should go into the {d} drawer", "Put {o} away in the {d} layer of the cabinet"),
    open=("Pull out the {d} drawer", "Please open the {d} layer of the cabinet"), closed=("Shut the {d} drawer", "Push the {d} drawer closed"),
    on=("Switch the stove on", "Light the stove"), off=("Switch the stove off", "Shut down the stove")), dict(
    onto=("I would like to have {o} on {t}",), cabinet=("Find a spot for {o} on the cabinet's upper surface",), stove=("Heat {o} on the stove",),
    front=("{o} goes right in front of the stove",), rack=("Let {o} rest on the wine rack",), inside=("Hide {o} in the cabinet's {d} drawer",),
    open=("Get the {d} drawer open",), closed=("Make sure that the {d} drawer is closed",), on=("Start the stove",), off=("Stop the stove",))]
PLACE_OF = dict(cabinet="on_top_of_cabinet", stove="stove", front="stove_front", rack="wine_rack")


def kind_of(name):
    return name.rsplit("_", 1)[0]


class TextTable:
    """Stands in for TabletopSkills and its world."""

    def __init__(self, seed, kinds=TRAIN_KINDS, words=0, trouble=1.0):
        self.rng, self.trouble = np.random.default_rng(seed), trouble
        self.world, self.held, self.last, self.looked = SimpleNamespace(steps=0, instruction=""), None, None, False
        rng = self.rng
        chosen = [str(k) for k in rng.permutation(kinds)[:rng.integers(3, 6)]]
        names = [f"{k}_1" for k in chosen]
        if rng.random() < .4:
            names.append(f"{chosen[0]}_2")
        self.at, self.on, self.edge = {}, {}, set()
        self.spots = dict(stove=(-20, 22), on_top_of_cabinet=(0, -28), wine_rack=(-28, -26), stove_front=(-6, 22))
        for name in names:
            self.at[name], self.on[name] = self._free(), "table"
        self.open = {d: bool(rng.random() < .1) for d in DRAWERS}
        self.stove = bool(rng.random() < .5)
        self.crowd, self.front, self.covered = {n: set() for n in names}, {d: set() for d in DRAWERS}, {}
        order = [str(n) for n in rng.permutation(names)]
        flat = [n for n in order[2:] if kind_of(n) in FLAT and kind_of(n) != kind_of(order[0])]
        for name in order[:2]:      # some do not start on the free table
            if rng.random() < .3:
                self._put(name, str(rng.choice(["stove", "on_top_of_cabinet", "stove_front", "inside_top_drawer"])))
                if self.on[name].startswith("inside"):
                    self.open["top"] = True
        if flat and rng.random() < .2:
            self._put(order[0], flat[0])
        self.meaning = ""
        self._make_task(names, words)
        self._make_trouble(names)

    # ---- the scene -------------------------------------------------------------

    def _free(self, near=None, reach=9.0):
        for _ in range(200):
            if near is None:
                spot = self.rng.uniform((-22, -20), (14, 26))
            else:
                angle = self.rng.uniform(0, 2 * np.pi)
                spot = np.array(near) + reach * np.array([np.cos(angle), np.sin(angle)])
            if all(np.linalg.norm(spot - p) > (14 if near is None else 7) for p in self.at.values()):
                break
        return spot

    def _put(self, name, place, edge=False):
        self.on[name], self.covered = place, {k: v for k, v in self.covered.items() if k != name}
        self.edge.discard(name)
        if edge:
            self.edge.add(name)
        if place in self.at:
            self.at[name] = self.at[place] + self.rng.normal(0, .5, 2) + (4 if edge else 0)
        elif place in self.spots:
            self.at[name] = np.array(self.spots[place]) + self.rng.normal(0, 2, 2)
        elif place.startswith("inside"):
            self.at[name] = np.array((4, -16)) + self.rng.normal(0, 2, 2)
        else:
            self.at[name] = self._free()
        for others in [*self.crowd.values(), *self.front.values()]:
            others.discard(name)
        self.crowd[name] = set()

    def _make_task(self, names, words):
        rng, say = self.rng, WORDS[words]
        pick = lambda key: str(rng.choice(say[key]))
        self.goals, parts, used = [], [], set()
        families = ["onto", "cabinet", "stove", "front", "rack", "inside", "inside", "open", "closed", "on", "off"]
        more = relations(self._rows())
        families = [str(f) for f in rng.permutation(families)[:1 if rng.random() < .75 else 2]]
        if set(families) in ({"on", "off"}, {"open", "closed"}):
            families = families[:1]
        for family in families:
            free = [n for n in names if n not in used and not any(o == n for o in self.on.values())]
            if family in ("on", "off"):
                self.stove = family == "off"
                self.goals.append(("stove", family)), parts.append(pick(family))
                continue
            d = str(rng.choice(DRAWERS))
            said = d if rng.random() < .5 or words else str(rng.choice(SAID[d]))
            if family in ("open", "closed"):
                self.open[d] = family == "closed"
                self.goals.append((family, d)), parts.append(pick(family).format(d=said))
                continue
            o = str(rng.choice(free))
            same = [n for n in names if kind_of(n) == kind_of(o)]
            name_said = spoken(o)
            if len(same) > 1:
                other = same[1 - same.index(o)]
                turned = bool(more[other]) and (rng.random() < .15 or not more[o] and self.on[o] == self.on[other])      # "the one that is not next to ..."
                shown = other if turned else o
                hints = [h.removeprefix("this one is ") for h in ", ".join(more[shown]).split(", ") if h]
                if self.on[shown] != self.on[o if turned else other]:
                    hints += [SPOKEN.get(self.on[shown], "on " + spoken(self.on[shown]))] * max(1, len(hints))
                hint = str(rng.choice(hints))
                name_said += (" that is not " if turned else " ") + hint
                self.meaning = f"Words: {'not ' * turned}{hint}\nSame in the list: {hint}\nName: {shown}\nThe user wants this one, or says " \
                               f'"not" and wants another one: {"another" if turned else "this"}'
            flat = [n for n in names if kind_of(n) in FLAT and kind_of(n) != kind_of(o) and names.count(kind_of(n) + "_2") == 0
                    and self.on[n] in ("table", "stove_front") and n not in used]
            if family == "onto" and not flat:
                family = "cabinet"
            t = str(rng.choice(flat)) if family == "onto" else f"inside_{d}_drawer" if family == "inside" else PLACE_OF[family]
            if self.on[o] == t:
                family, t = ("rack", "wine_rack") if t != "wine_rack" else ("stove", "stove")
            used |= {o, t}
            self.goals.append(("at", o, t)), parts.append(pick(family).format(o=name_said, t=spoken(t), d=said))
        text = " and then ".join([parts[0]] + [p[0].lower() + p[1:] for p in parts[1:]])
        self.world.instruction = text[0].upper() + text[1:]

    def _make_trouble(self, names):
        """Neighbours that keep the hand away from the objects and drawers which the task needs."""
        rng = self.rng
        for goal in self.goals:
            if goal[0] == "at" and self.on[goal[1]] == "table":
                name = goal[1]
                loose = [n for n in names if n != name and self.on[n] == "table" and not self.crowd[n] and n not in [g[1] for g in self.goals]]
                for other in [str(n) for n in rng.permutation(loose)[:rng.choice([0, 1, 2], p=[.45, .3, .25])]]:
                    del self.at[other]
                    self.at[other] = self._free(self.at[name], rng.uniform(8, 11))
                    self.crowd[name].add(other)
                if rng.random() < .4:
                    self.covered[name] = str(rng.choice(DRAWERS, p=[.6, .25, .15]))
            drawer = goal[1] if goal[0] == "open" else goal[2][7:-7] if goal[0] == "at" and goal[2].startswith("inside") else None
            if drawer and rng.random() < .5:
                loose = [n for n in names if self.on[n] == "table"]
                self.front[drawer] |= {str(n) for n in rng.permutation(loose)[:rng.integers(1, 3)]}

    def _rows(self):
        rows = {}
        for name, spot in self.at.items():
            far = {n: round(float(np.linalg.norm(spot - p)), 1) for n, p in self.at.items() if n != name}
            rows[name] = dict(in_gripper=True) if name == self.held else dict(
                x_cm=round(float(spot[0]), 1), y_cm=round(float(spot[1]), 1), distance_cm=far,
                on=f"the edge of {self.on[name]}, not centered" if name in self.edge else self.on[name])
        return rows

    def success(self):
        return self.held is None and all(self.holds(goal) for goal in self.goals)

    def holds(self, goal):
        if goal[0] == "at":
            return self.held != goal[1] and self.on[goal[1]] == goal[2] and goal[1] not in self.edge
        return (("on" if self.stove else "off") if goal[0] == "stove" else "open" if self.open[goal[1]] else "closed") \
            == (goal[1] if goal[0] == "stove" else goal[0])

    # ---- tools -------------------------------------------------------------------

    def _done(self, skill, code="ok", **data):
        self.world.steps += 1
        self.looked = skill == "look"
        if not self.looked:
            self.last = SimpleNamespace(skill=skill, code=code, data=data, argument=self._argument)
        return Result(code == "ok", skill, code, data)

    def _unlucky(self, p):
        return self.rng.random() < p * self.trouble

    def _resolve(self, name):
        fits = [known for known in self.at if name.lower().replace(" ", "_") in known]
        return name if name in self.at or len(fits) != 1 else fits[0]

    def look(self):
        self._argument = None
        return self._done("look", objects=self._rows(), cabinet=dict(drawers={d: "open" if o else "closed" for d, o in self.open.items()}),
                          stove=dict(knob_turned_deg=70 if self.stove else 0))

    def pick(self, object):
        self._argument = name = self._resolve(object)
        if name not in self.at:
            return self._done("pick", "unknown_object")
        if self.held:
            return self._done("pick", "hand_full", holding=self.held)
        if self.open.get(self.covered.get(name)):
            return self._done("pick", "no_clear_grasp", blocked_by=[f"inside_{self.covered[name]}_drawer"])
        above = [n for n in self.at if self.on[n] == name]
        if above or self.crowd[name]:
            return self._done("pick", "no_clear_grasp", blocked_by=(above + sorted(self.crowd[name], key=lambda n: np.linalg.norm(self.at[n] - self.at[name])))[:2])
        if self._unlucky(.10):
            if self.on[name] == "table":
                self.at[name] = self.at[name] + self.rng.normal(0, 2, 2)
            return self._done("pick", str(self.rng.choice(["lost_object", "blocked", "nothing_grasped", "motion_timeout"])))
        self.held = name
        self.on[name] = "gripper"
        self.edge.discard(name)
        return self._done("pick", holding=name)

    def place(self, target):
        self._argument = target = self._resolve(target)
        name = self.held
        if not name:
            return self._done("place", "hand_empty")
        if target not in self.at and target not in self.spots and target != "table" and target not in [f"inside_{d}_drawer" for d in DRAWERS] \
                or target == name:
            return self._done("place", "unknown_target", holding=name)
        if target.startswith("inside") and not self.open[target[7:-7]]:
            return self._done("place", "drawer_closed", holding=name)
        if self._unlucky(.04):
            return self._done("place", "motion_timeout", holding=name)
        self.held = None
        if self._unlucky(.08):
            self._put(name, target if self.rng.random() < .25 else "table")
            return self._done("place", "lost_object")
        self._put(name, target, edge=target in self.at and self._unlucky(.10))
        return self._done("place", released_at=target)

    def open_drawer(self, drawer):
        self._argument = drawer
        if drawer not in DRAWERS:
            return self._done("open_drawer", "unknown_drawer")
        if self.held:
            return self._done("open_drawer", "hand_not_empty", holding=self.held)
        if self.front[drawer] and not self.open[drawer]:
            return self._done("open_drawer", "path_blocked", blocked_by=sorted(self.front[drawer]))
        if self._unlucky(.05):
            return self._done("open_drawer", "drawer_stuck", drawer=drawer, open_cm=round(self.rng.uniform(2, 9), 1))
        self.open[drawer] = True
        return self._done("open_drawer", drawer=drawer, open_cm=round(self.rng.uniform(14.8, 16), 1))

    def close_drawer(self, drawer):
        self._argument = drawer = drawer.removeprefix("inside_").removesuffix("_drawer")
        if drawer not in DRAWERS:
            return self._done("close_drawer", "not_seen")
        if self.held:
            return self._done("close_drawer", "hand_not_empty", holding=self.held)
        if self._unlucky(.05) and self.open[drawer]:
            return self._done("close_drawer", "drawer_slipped", drawer=drawer, still_open_cm=int(self.rng.integers(4, 9)))
        self.open[drawer] = False
        return self._done("close_drawer", drawer=drawer)

    def turn_stove(self, state):
        self._argument = state
        if state not in ("on", "off"):
            return self._done("turn_stove", "unknown_state")
        if self.held:
            return self._done("turn_stove", "hand_not_empty", holding=self.held)
        if self._unlucky(.05):
            return self._done("turn_stove", "knob_slipped", knob_turned_deg=int(self.rng.integers(10, 24)))
        self.stove = state == "on"
        return self._done("turn_stove", turned=state)


class Expert:
    """Answers in place of the language model and notes (messages, right call) pairs.

    `slips` is the chance that it makes a mistake on purpose, so that the notes also show the way out of a mess. Mistakes
    themselves are never noted.
    """

    def __init__(self, table, slips=0.0, seed=0):
        self.table, self.slips, self.rng = table, slips, np.random.default_rng([seed, 7])
        self.tools, self.notes, self.queue, self.under, self.previous = [], [], [], {}, None
        self.slipped, self.known = 0, None

    def __call__(self, messages, max_tokens=256):
        if not self.tools:      # the separate question which object is meant
            if self.table.meaning:
                self.notes.append(dict(kind="which", messages=json.loads(json.dumps(messages)), answer=self.table.meaning))
            return dict(content=self.table.meaning)
        name, argument = self.decide()
        failed = self.previous and self.previous.code != "ok"
        if self.slipped < 5 and self.rng.random() < self.slips * (2.5 if failed else 1):
            wrong = self.mistake()
            if wrong and wrong != (name, argument):
                self.slipped += 1
                return self.call(*wrong)
        kind = "done" if name == "done" else "after_error" if failed else "after_slip" if self.slipped else "plain"
        message = self.call(name, argument)
        self.notes.append(dict(kind=kind, messages=json.loads(json.dumps(messages)), answer=message["tool_calls"][0]["function"]))
        return message

    @staticmethod
    def call(name, argument):
        key = dict(pick="object", place="target", open_drawer="drawer", close_drawer="drawer", turn_stove="state", done="summary").get(name)
        return dict(content="", tool_calls=[dict(id="call_0", type="function", function=dict(
            name=name, arguments=json.dumps({key: argument} if key else {})))])

    def mistake(self):
        t, rng = self.table, self.rng
        goal = t.goals[0]
        options = [("look", None), ("open_drawer", str(rng.choice(DRAWERS))), ("pick", str(rng.choice(list(t.at))))]
        if t.held or rng.random() < .5:
            options += [("place", "table"), ("place", goal[2] if goal[0] == "at" else "on_top_of_cabinet")] * 2
        last = self.table.last
        if last and last.skill != "turn_stove" and last.argument:
            options += [(last.skill, last.argument)] * 3
        return options[rng.integers(len(options))]

    def decide(self):
        """One step from what the agent has been told: the last error, the hand, and the state of the table.

        The table's state is on the map after every `look`; what happens in between is reported by the skills.
        """
        t = self.table
        last, self.previous = None if t.last is self.known else t.last, None if t.last is self.known else t.last
        self.known = t.last
        self.under = {o: d for o, d in self.under.items() if o in t.covered}
        blocked = last.data.get("blocked_by") if last else None
        if blocked:
            first = blocked[0]
            if first.startswith("inside_"):
                self.under[last.argument] = first[7:-7]
            elif first not in self.queue:
                self.queue.append(first)
        self.queue = [n for n in self.queue if t.held == n or any(n in c for c in [*t.crowd.values(), *t.front.values()]) or t.on[n] in t.at]
        todo = next((g for g in t.goals if not self.seems(g)), None)
        if t.held:
            ready = todo and todo[0] == "at" and todo[1] == t.held and t.held not in self.queue \
                and not (todo[2].startswith("inside") and not t.open[todo[2][7:-7]])
            return "place", todo[2] if ready else "table"
        if self.queue and todo:
            name = self.queue[-1]
            return ("close_drawer", self.under[name]) if t.open.get(self.under.get(name)) else ("pick", name)
        if not todo:
            return ("done", self.summary()) if t.looked else ("look", None)
        if todo[0] == "stove":
            return "turn_stove", todo[1]
        if todo[0] in ("open", "closed"):
            return "open_drawer" if todo[0] == "open" else "close_drawer", todo[1]
        name, target = todo[1:]
        if t.open.get(self.under.get(name)):
            return "close_drawer", self.under[name]
        if target.startswith("inside") and not t.open[target[7:-7]] and name not in self.under:
            return "open_drawer", target[7:-7]
        return "pick", name

    def seems(self, goal):
        """An object off its middle only shows on the next look."""
        t = self.table
        if goal[0] == "at" and goal[1] in t.edge and not t.looked:
            return t.on[goal[1]] == goal[2]
        return t.holds(goal)

    def summary(self):
        said = []
        for goal in self.table.goals:
            said.append(f"{goal[1]} is at {goal[2]}" if goal[0] == "at" else f"the stove is {goal[1]}" if goal[0] == "stove"
                        else f"the {goal[1]} drawer is {goal[0]}")
        return "; ".join(said) + "."


def practice(seeds, slips=.12, **options):
    """Notes of the expert on many tables."""
    notes = []
    for seed in seeds:
        table = TextTable(seed, **options)
        expert = Expert(table, slips, seed)
        trace = run_closed_loop(table, expert)
        if table.success() and trace.finished == "done":
            notes += [dict(note, seed=int(seed), task=table.world.instruction) for note in expert.notes]
    return notes


def measure(arm, seeds, threads=48, client=None):
    """Success of a language model on held-out tables: other objects and other wordings than in practice."""
    from concurrent.futures import ThreadPoolExecutor
    from .agent import ChatClient
    from .tabletop_agent import ARMS

    def one(seed):
        table = TextTable(seed, TEST_KINDS, 1)
        trace = ARMS[arm](table, (client or ChatClient)())
        return dict(seed=int(seed), task=table.world.instruction, success=table.success(), finished=trace.finished, calls=trace.calls)
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(one, seeds))


def main():
    parser = argparse.ArgumentParser(description=measure.__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", default=["closed_full"])
    parser.add_argument("--first", type=int, default=900000)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    report = {}
    for arm in args.arms:
        rows = measure(arm, range(args.first, args.first + args.count))
        met = [r for r in rows if any(c["data"].get("blocked_by") for c in r["calls"])]
        report[arm] = dict(success=sum(r["success"] for r in rows), tables=len(rows), blocked_success=sum(r["success"] for r in met), blocked=len(met),
                           false_done=sum(r["finished"] == "done" and not r["success"] for r in rows), rows=rows)
        print(arm, {k: v for k, v in report[arm].items() if k != "rows"}, flush=True)
    args.output.write_text(json.dumps(report, indent=1), newline="\n")


if __name__ == "__main__":
    main()
