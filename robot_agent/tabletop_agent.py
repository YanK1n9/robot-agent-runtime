"""The tool-calling agent for the goal and spatial suites: more tools, places instead of one container."""

import json
import os
import urllib.request

from .agent import TOOLS, Trace, _tool, execute, validate

MAX_CALLS = 40
# Failures after which things may lie elsewhere: the loop looks again by itself and shows the new map with the error.
MOVED = {"blocked", "lost_object", "nothing_grasped", "motion_timeout", "drawer_stuck", "drawer_slipped", "knob_slipped"}
PLACES = ("another object's name, or one of: table (a free spot), stove (on the burner), stove_front (the table area in front"
          " of the stove), on_top_of_cabinet (the upper surface of the cabinet, no drawer needed), inside_top_drawer, inside_middle_drawer,"
          " inside_bottom_drawer (inside that drawer, which must be open), wine_rack")
TABLETOP_TOOLS = [
    _tool("look", "Take new camera pictures and return the map: every object, what it is on, its distance to the others,"
                  " the drawers and the stove."),
    _tool("pick", "Grasp an object and lift it. If something keeps the hand away, blocked_by names it.",
          object="object name from the map"),
    _tool("place", "Carry the held object to a place and release it there.", target=PLACES),
    _tool("open_drawer", "Pull a drawer of the cabinet open. Needs an empty gripper.", drawer="top, middle or bottom"),
    _tool("close_drawer", "Push a drawer shut. Needs an empty gripper.", drawer="top, middle or bottom"),
    _tool("turn_stove", "Turn the knob of the stove. Needs an empty gripper.", state="on or off"),
    TOOLS[3],
]
ARGUMENTS = {t["function"]["name"]: set(t["function"]["parameters"]["required"]) for t in TABLETOP_TOOLS}
RULES = """You control a robot arm with a gripper through tools.

Rules:
- The map comes from cameras. It is a snapshot and only changes when you call look. Positions are in cm, x=0 y=0 is the
  middle of the table.
- The gripper holds one object at a time.
- The cabinet has a top, a middle and a bottom drawer, also called layers. Users also call the whole cabinet "the drawer":
  "on the top of the drawer" is the upper surface, on_top_of_cabinet. Only "in" or "inside" means a drawer, which has to be opened first.
- "Push X to the front of the stove" means: pick X and place it on stove_front.
- An object on top of the cabinet or a drawer that is already open needs no open_drawer.
- When there are several objects of one kind, their numbers do not say which one the user means. The map says what sets
  them apart. Take the one whose map entry matches the description in the task.
- Do only what the task asks. Use full names from the map.
"""
LOOP = RULES + """- Call exactly one tool per turn, read its result, then decide the next step.
- Tools can fail, and objects can slip or be bumped. The error may come with new_map: find out there where the object is
  now, then pick it again or repeat the step. If the task is already fulfilled there, call done.
- "the edge of X, not centered" is not good enough: pick the object and place it again.
- blocked_by means: pick that object, place it on table, then repeat the step. If blocked_by names a drawer, the open drawer
  covers the object: close it, move the object, then open it again.
- Before calling done, look and check that the task is really finished.
"""
ONCE = RULES + """- The map below is up to date. Reply once with the complete ordered list of tool calls for the whole task. You will
  not see any results.
"""


WHICH = """A user told a robot: "{task}"

There are several objects of the kind {kind}:
{lines}

Which one does the user mean? Find the line that says the same as the words of the user. Reply in this form and stop:
Words: <the words of the user that describe where the {kind} is>
Same in the list: <the part of a line that says the same>
Name: <name at the start of that line>
The user wants this one, or says "not" and wants another one: <this or another>"""
SPOKEN = dict(on_top_of_cabinet="on the top of the wooden cabinet", inside_top_drawer="in the top layer (top drawer) of the wooden cabinet",
              inside_middle_drawer="in the middle layer (middle drawer) of the wooden cabinet",
              inside_bottom_drawer="in the bottom layer (bottom drawer) of the wooden cabinet")


def spoken(name):
    kind = name.rstrip("_0123456789")
    return "the " + dict(cookies="cookie box").get(kind, kind.replace("_", " "))


def relations(objects):
    """What sets objects of the same kind apart: which one is nearest to something, between two things, or in the middle."""
    seen = {name: row for name, row in objects.items() if not row.get("in_gripper")}
    found = {name: [] for name in seen}
    kinds = [name.rsplit("_", 1)[0] for name in seen]
    for kind in sorted({k for k in kinds if kinds.count(k) > 1}):
        same = [name for name in seen if name.rsplit("_", 1)[0] == kind]
        others = [name for name in seen if name not in same]

        def far(name, *places):
            return sum(seen[name]["distance_cm"][place] for place in places)
        for name in same:
            near = [other for other in others if name == min(same, key=lambda n: far(n, other))]
            pairs = [f"{spoken(a)} and {spoken(b)}" for i, a in enumerate(others) for b in others[i + 1:]
                     if name == min(same, key=lambda n: far(n, a, b))]
            if near:
                found[name].append("this one is next to " + ", next to ".join(map(spoken, near)))
            if pairs:
                found[name].append("this one is between " + ", between ".join(pairs))
            if name == min(same, key=lambda n: seen[n]["x_cm"] ** 2 + seen[n]["y_cm"] ** 2):
                found[name].append("this one is at the table center")
    return found


def compact(data):
    """Whole centimetres, one line per object."""
    rows, more = {}, relations(data["objects"])
    for name, row in data["objects"].items():
        if row.get("in_gripper"):
            rows[name] = "in the gripper"
            continue
        rows[name] = "; ".join([f"on {row['on']}", *more[name], f"x={row['x_cm']:.0f} y={row['y_cm']:.0f}"])
    if "cabinet" in data:
        rows["cabinet drawers"] = data["cabinet"]["drawers"]
    if "stove" in data:
        angle = data["stove"]["knob_turned_deg"]
        rows["stove"] = "knob not seen" if angle is None else "on" if angle >= 25 else "off"
    return rows


def identify(chat, task, objects):
    """Which one of several equal objects does the task mean? Asked separately, because in one go with the plan a small
    model tends to take number 1. Returns a sentence for the plan, or "" if the task names no such object."""
    more, sentences, chat.tools = relations(objects), [], []
    kinds = [name.rsplit("_", 1)[0] for name in objects]
    for kind in sorted({k for k in kinds if kinds.count(k) > 1}):
        same = [name for name in objects if name.rsplit("_", 1)[0] == kind]
        lines = "\n".join(f"{name}: " + "; ".join([
            "this one is " + SPOKEN.get(objects[name]["on"], "on " + spoken(objects[name]["on"])), *more[name]]) for name in same)
        answer = chat([dict(role="user", content=WHICH.format(task=task, kind=kind, lines=lines))], max_tokens=120).get("content") or ""
        line, _, verdict = answer.partition("Name:")[2].strip().partition("\n")
        named = [name for name in same if name in line]
        if "another" in verdict.rpartition(":")[2]:
            named = [name for name in same if name not in named]
        if len(named) == 1:
            sentences.append(f"The {kind} that the task means is {named[0]}.")
    return " ".join(sentences)


def begin(skills, chat, trace, prompt, tools):
    seen = execute(skills, trace, "look", {}).data
    meant = identify(chat, skills.world.instruction, seen["objects"])
    chat.tools = tools
    return [dict(role="system", content=prompt), dict(role="user", content=(
        f"Task: {skills.world.instruction}\n{meant}\n\nCurrent map:\n{json.dumps(compact(seen), indent=0)}"))]


def run_open_loop(skills, chat):
    """One plan from the model, carried out without looking at any result."""
    trace = Trace()
    message = chat(begin(skills, chat, trace, ONCE, TABLETOP_TOOLS[1:6]), max_tokens=400)
    for call in message.get("tool_calls", []):
        try:
            name, arguments = validate(call, ARGUMENTS)
        except ValueError:
            continue
        if name not in ("look", "done"):
            execute(skills, trace, name, arguments)
    trace.finished = "plan_end"
    return trace


def suggestion(name, arguments, result):
    """A hand-written rule instead of training: the error spells out the next calls."""
    again = f"{name}({', '.join(arguments.values())})"
    if result.code == "hand_empty":
        return "The gripper is empty. Call pick first."
    blocker = (result.data.get("blocked_by") or [""])[0]
    if blocker.startswith("inside_"):
        return f"Next call close_drawer({blocker[7:-7]}), then {again} again."
    return f"Next call pick({blocker}), then place(table), then {again} again." if blocker else None


def run_closed_loop(skills, chat, suggest=False):
    """The model decides after every single skill, with the full error report."""
    trace, invalid = Trace(), 0
    messages = begin(skills, chat, trace, LOOP, TABLETOP_TOOLS)
    while len(trace.calls) < MAX_CALLS and invalid < 3:
        message = chat(messages)
        calls = message.get("tool_calls", [])[:1]
        messages.append(dict(role="assistant", content=message.get("content") or "",
                             **({"tool_calls": calls} if calls else {})))
        if not calls:
            invalid += 1
            messages.append(dict(role="user", content="Call exactly one tool."))
            continue
        try:
            name, arguments = validate(calls[0], ARGUMENTS)
        except ValueError as error:
            invalid += 1
            content = dict(ok=False, error="invalid_call", detail=str(error))
        else:
            if name == "done":
                trace.finished = "done"
                trace.calls.append(dict(tool="done", arguments=arguments, ok=True, code="ok", data={},
                                        sim_step=skills.world.steps))
                return trace
            result = execute(skills, trace, name, arguments)
            content = dict(map=compact(result.data)) if name == "look" else result.full()
            if suggest and not result.ok and suggestion(name, arguments, result):
                content["next"] = suggestion(name, arguments, result)
            if result.code in MOVED:
                content["new_map"] = compact(execute(skills, trace, "look", {}).data)
        messages.append(dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(content)))
    if invalid >= 3:
        trace.finished = "invalid"
    return trace


def run_suggested(skills, chat):
    return run_closed_loop(skills, chat, suggest=True)


def run_tuned(skills, chat):
    """The same loop with the fine-tuned model, which runs on servers of its own (see recovery_train.py)."""
    servers = os.environ["TUNED_BASE_URL"].split(",")
    chat.base_url, chat.model = servers[os.getpid() % len(servers)].rstrip("/"), os.environ.get("TUNED_MODEL", "Qwen3-8B-recovery")
    with urllib.request.urlopen(chat.base_url + "/models", timeout=60) as answer:
        if json.load(answer)["data"][0]["id"] != chat.model:
            raise ValueError("The server does not run the fine-tuned model.")
    return run_closed_loop(skills, chat)


ARMS = {"open_loop": run_open_loop, "closed_full": run_closed_loop, "closed_suggest": run_suggested, "closed_tuned": run_tuned}
