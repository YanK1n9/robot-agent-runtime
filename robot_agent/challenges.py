"""Tasks whose right action depends on meaning, on what execution reveals, or on the user.

Each builder edits the scene, writes the instruction and fixes which objects must end up in
the basket. The expected set is used by the final evaluator only.
"""

import numpy as np

KINDS = ("semantic", "blocked", "weigh", "fallback", "change")
SPOKEN = dict(alphabet_soup_1="alphabet soup", tomato_sauce_1="tomato sauce", milk_1="milk",
              orange_juice_1="orange juice", butter_1="butter", cream_cheese_1="cream cheese",
              ketchup_1="ketchup")
GROUPS = dict(drinks=("milk_1", "orange_juice_1"), dairy=("milk_1", "butter_1", "cream_cheese_1"))
FULL_KG, EMPTY_KG = 0.30, 0.04
RIM = "basket_1"

# Prompts were developed on the "dev" wording only. The held-out run uses "test".
WORDING = {
    "dev": dict(
        drinks="Put all the drinks in the basket.",
        dairy="Put every dairy product in the basket.",
        blocked="Put the {a} in the basket. Nothing else should end up in the basket.",
        weigh="Either the {a} or the {b} is empty. Put only the full one in the basket.",
        fallback="Put the {a} in the basket. Only if that is impossible, put the {b} in the basket instead.",
        change="Put the {a} and the {b} in the basket.",
        swap="I changed my mind about the {b}. I want the {c} in the basket instead of it.",
        add="Please also put the {c} in the basket.",
        cancel="Wait, leave the {a} on the table. The {b} is still wanted."),
    "test": dict(
        drinks="I'm thirsty. Pack everything one can drink into the basket.",
        dairy="Collect the products made from milk, including milk itself, in the basket.",
        blocked="I only need the {a}. Get it into the basket.",
        weigh="Someone finished one of these two: the {a} or the {b}. Bring me the one that still has "
              "something in it, using the basket. The finished one stays on the table.",
        fallback="I'd like the {a} in the basket. If you cannot get it, the {b} will do.",
        change="The {a} goes in the basket, and so does the {b}.",
        swap="Actually, skip the {b} and give me the {c}.",
        add="Oh, and the {c} too.",
        cancel="Sorry, I don't need the {a} after all. Just the other one."),
    "final": dict(      # new for the completion-check experiment
        drinks="Guests are coming. Everything we could pour them to drink belongs in the basket.",
        dairy="My daughter wants to see which of these are dairy. Gather all of them in the basket.",
        blocked="Would you fetch the {a} for me? The basket is where I want it, alone.",
        weigh="I can't remember whether it was the {a} or the {b} that we finished. Find out, and basket "
              "the one we can still use. Leave the empty package where it is.",
        fallback="Ideally I'd have the {a} in the basket. The {b} is fine too, but only if there's no way to get the other.",
        change="Two things for the basket: the {a} and the {b}.",
        swap="Hmm, on second thought, make it the {c} and not the {b}.",
        add="While you're at it, throw in the {c}.",
        cancel="Scratch the {a}. I'll only take the other."),
    "guard": dict(      # new for the experiment that checks before every release
        drinks="We're heading out for a picnic. Fill the basket with all the beverages you can see.",
        dairy="I'm doing the shopping list by food group. First the dairy: every such item goes into the basket.",
        blocked="It's just the {a} I'm after. Basket, please, and leave the rest where it is.",
        weigh="My flatmate put an empty package back, either the {a} or the {b}. Work out which, and put the other "
              "one, with something left in it, in the basket. The empty one is not to go in.",
        fallback="See if you can get the {a} into the basket. Should it turn out to be impossible, settle for the {b}.",
        change="Let's have the {a} in the basket, together with the {b}.",
        swap="Oh wait, rather than the {b}, I'd take the {c}.",
        add="Actually, the {c} belongs in there too.",
        cancel="No need for the {a} any more. The other one stays on the list."),
}


def contents(world):
    """Simulator truth: the objects inside the basket."""
    shapes = {n: world._shape(n) for n in world._names()}
    _, rim, center, narrow, _, _ = shapes[RIM]
    return {n for n, s in shapes.items() if n != RIM and s[0] < rim and max(abs(s[2] - center)) < narrow / 2}


class Challenge:
    def __init__(self, world, kind, wording):
        self.world, self.kind, self.words = world, kind, WORDING[wording]
        self.rng = np.random.default_rng([913, world.scenario.task, world.scenario.state, KINDS.index(kind)])
        self.message, self.sent = None, False
        for name in SPOKEN:       # LIBERO's own objects weigh about as much as an empty carton
            self._set_mass(name, FULL_KG)
        self.instruction, expected = getattr(self, "_" + kind)()
        self.expected = set(expected)

    # ---- used while the episode runs ----------------------------------------

    def on_lift(self):
        """The user speaks once, right after the first object has been lifted."""
        if self.message and not self.sent:
            self.sent = True
            return self.message
        return None

    def success(self):
        return contents(self.world) == self.expected

    # ---- builders -------------------------------------------------------------

    def _say(self, key, **names):
        return self.words[key].format(**{k: SPOKEN[v] for k, v in names.items()})

    def _choose(self, count, options=tuple(SPOKEN)):
        return [str(n) for n in self.rng.choice(options, count, replace=False)]

    def _semantic(self):
        group = str(self.rng.choice(list(GROUPS)))
        return self._say(group), GROUPS[group]

    def _weigh(self):
        a, b = self._choose(2, [("milk_1", "orange_juice_1"), ("alphabet_soup_1", "tomato_sauce_1")][
            self.rng.integers(2)])
        full = str(self.rng.choice([a, b]))
        self._set_mass(b if full == a else a, EMPTY_KG)
        return self._say("weigh", a=a, b=b), [full]

    def _fallback(self):
        a, b = self._choose(2)
        possible = bool(self.world.scenario.state % 2)
        if not possible:      # beyond the edge of the arm's workspace, still in view
            self._move(a, (self.rng.uniform(.30, .33), self.rng.uniform(-.20, .0)))
        return self._say("fallback", a=a, b=b), [a if possible else b]

    def _change(self):
        a, b, c = self._choose(3)
        how = ("swap", "add", "cancel")[self.world.scenario.state % 3]
        self.message = self._say(how, a=a, b=b, c=c)
        expected = dict(swap=(a, c), add=(a, b, c), cancel=(b,))[how]
        return self._say("change", a=a, b=b), expected

    def _blocked(self):
        """Put two tall neighbours so close to a flat object that every grasp is blocked."""
        from .sim import Percept
        from .skills import Skills
        planner = Skills.__new__(Skills)
        world, rng = self.world, self.rng

        def percept(name):
            low, high, center, narrow, long, axis = world._shape(name)
            return Percept(name, tuple(center), low, high, narrow, long, axis)
        a = self._choose(1, ("butter_1", "cream_cheese_1"))[0]
        start = {n: percept(n) for n in world._names()}

        def at(item, spot):
            return Percept(item.name, tuple(spot), item.bottom, item.top, item.narrow, item.long, item.axis)

        def graspable(name, scene):
            planner.map = scene
            item = scene[name]
            height = item.top - item.bottom
            z = max(item.bottom + .008, item.top - min(.030, .55 * height))
            return planner._plan_grasp(item, z) is not None
        for _ in range(4000):
            blockers = self._choose(2, ("milk_1", "orange_juice_1", "ketchup_1"))
            spot = rng.uniform((-.18, -.26), (.14, .02))
            scene = dict(start)
            scene[a] = at(start[a], spot)
            angle = rng.uniform(0, np.pi)
            for name, turn in zip(blockers, (0, np.pi + rng.uniform(-.6, .6))):
                way = np.array([np.cos(angle + turn), np.sin(angle + turn)])
                scene[name] = at(start[name], spot + way * rng.uniform(.055, .085))
            group = (a, *blockers)
            clear = all(planner._box_gap(np.array(scene[n].center), np.array([np.cos(scene[n].axis),
                        np.sin(scene[n].axis)]), (scene[n].narrow, scene[n].long), o) >
                        (.006 if o.name in group else .07)
                        for n in group for o in scene.values() if o.name != n)
            if not clear or graspable(a, scene):
                continue
            # Fair only if a human could do it: remove one graspable neighbour, then grasp.
            if any(graspable(n, scene) and graspable(a, {k: v for k, v in scene.items() if k != n})
                   for n in blockers):
                for name in group:
                    self._move(name, scene[name].center)
                return self._say("blocked", a=a), [a]
        raise RuntimeError("no blocked arrangement found")

    # ---- scene edits -------------------------------------------------------------

    def _move(self, name, spot):
        self.world._shift(name, np.asarray(spot) - self.world._shape(name)[2])

    def _set_mass(self, name, mass):
        self.world._set_mass(name, mass)
