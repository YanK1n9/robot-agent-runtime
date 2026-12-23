"""Arms for the open-ended tasks: scripted recovery, a tool-calling loop, and both combined."""

import json

from .agent import TOOLS, Trace, _tool, execute, validate

EXTENDED_TOOLS = [
    TOOLS[0],
    _tool("pick", "Grasp an object and lift it. Reports its weight in grams;"
                  " an empty package weighs less than 100."
                  " If neighbours block every grasp, blocked_by names them.",
          object="object name from the map"),
    TOOLS[2],
    _tool("put_down", "Set the held object on a free spot of the table."),
    TOOLS[3],
]
RULES = """You control a robot arm with a gripper through tools.

Rules:
- Object positions come from an internal map. The map is a snapshot and only changes when you call look.
- pick grasps an object at its mapped position. place releases the held object into a container.
- The gripper holds one object at a time. put_down frees the gripper without using a container.
- The task may depend on facts you only learn by acting, such as weight or whether a grasp works.
- An object that blocks another one can be picked and put down elsewhere on the table.
- Only place an object in a container once you know the user wants it there. Otherwise use put_down.
- In the end, only the objects the user wants may be in the container.
- The user may send a new message while you work. The newest message overrides earlier ones.
- Before your tool calls, write one sentence of at most 20 words: which objects the user wants in the container, and why.
"""
LOOP = RULES + """- Call exactly one tool per turn, read its result, then decide the next step.
- Tools can fail. Objects can be bumped or dropped.
- Before calling done, look and check that everything the user wants is inside the container.
"""
ONCE = RULES + """- The map below is up to date. Reply once with the complete ordered list of tool calls for the whole task,
  including the release of every object you pick. You will not see any results, so where the task depends on
  something you do not know yet, commit to your best guess now.
"""
BATCH = RULES + """- Reply with the tool calls for the next part of the task, in order. A controller runs them.
- The controller already repeats grasps that slip and looks again after every step.
- It stops early at a failure it cannot fix or at a new user message, and reports what happened.
- If the next step depends on a result, such as a weight, end your list there and wait for the report.
- When the report shows that everything the user wants is inside the container, call only done.
"""
MAX_CALLS = 40
MAX_TURNS = 20
RETRY = ("nothing_grasped", "blocked", "lost_object", "motion_timeout")


class Runner:
    """Hand-written recovery around the skills, shared by the rule arms and the hybrid arm."""

    def __init__(self, skills, trace, clear=False, attempts=4):
        self.skills, self.trace, self.clear, self.attempts = skills, trace, clear, attempts
        self.objects = {}

    def call(self, name, **arguments):
        return execute(self.skills, self.trace, name, arguments)

    def look(self):
        self.objects = self.call("look").data["objects"]

    def spent(self):
        return len(self.trace.calls) + 4 > MAX_CALLS

    def pick(self, name):
        for _ in range(self.attempts):
            result = self.call("pick", object=name)
            blockers = result.data.get("blocked_by", [])
            if self.clear and blockers and self.call("pick", object=blockers[0]).ok:
                self.call("put_down")
            elif result.ok or result.code not in RETRY:
                break
            self.look()
            if self.spent():
                break
        return result

    def release(self, name, step, arguments):
        """Finish a transport. Fetch the object again if it slipped or missed the container."""
        for _ in range(self.attempts):
            result = self.call(step, **arguments)
            self.look()
            missed = (step == "place" and result.ok
                      and self.objects.get(name, {}).get("inside") != arguments["target"])
            if not missed and (result.ok or result.code != "lost_object"):
                return result
            again = self.pick(name)
            if not again.ok or self.spent():
                return again
        return result


def compact(objects):
    """Shorter map text: whole centimetres and no heights."""
    return {name: " ".join([f"x={row['x_cm']:.0f} y={row['y_cm']:.0f}",
                            *(["in_gripper"] if row.get("in_gripper") else []),
                            *([f"inside={row['inside']}"] if row.get("inside") else [])])
            for name, row in objects.items()}


def parse(message):
    steps = []
    for call in message.get("tool_calls", []):
        try:
            steps.append(validate(call))
        except ValueError:
            continue
    return steps


def begin(skills, chat, trace, prompt, tools=EXTENDED_TOOLS):
    skills.extended = True
    chat.tools = tools
    objects = execute(skills, trace, "look", {}).data["objects"]
    return [dict(role="system", content=prompt), dict(role="user", content=(
        f"Task: {skills.world.instruction}\n\nCurrent map (cm):\n{json.dumps(compact(objects))}"))]


def run_rules(skills, chat, clear=False):
    """One plan from the model, then scripts only. `clear` also moves blocking neighbours."""
    trace = Trace()
    runner = Runner(skills, trace, clear)
    messages = begin(skills, chat, trace, ONCE, EXTENDED_TOOLS[1:4])     # actions only
    plan = chat(messages, max_tokens=400)
    if not parse(plan):       # it sometimes states the goal and forgets the calls
        messages += [dict(role="assistant", content=plan.get("content") or ""),
                     dict(role="user", content="Now give the complete ordered list of tool calls.")]
        plan = chat(messages, max_tokens=400)
    for name, arguments in parse(plan):
        if runner.spent():
            return trace
        if name == "pick" and not skills.held:
            runner.pick(arguments["object"])
        elif name in ("place", "put_down") and skills.held:
            runner.release(skills.held, name, arguments)
    trace.finished = "plan_end"
    return trace


def finish(trace, skills, arguments):
    trace.finished = "done"
    trace.calls.append(dict(tool="done", arguments=arguments, ok=True, code="ok", data={},
                            sim_step=skills.world.steps))
    return trace


def run_loop(skills, chat):
    """The model decides after every single skill."""
    trace, invalid = Trace(), 0
    messages = begin(skills, chat, trace, LOOP)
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
            name, arguments = validate(calls[0])
        except ValueError as error:
            invalid += 1
            content = dict(ok=False, error="invalid_call", detail=str(error))
        else:
            if name == "done":
                return finish(trace, skills, arguments)
            content = execute(skills, trace, name, arguments).full()
            if name == "look":
                content = dict(map=compact(content["objects"]))
        messages.append(dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(content)))
        news = skills.world.message()
        if news:
            messages.append(dict(role="user", content=news))
    if invalid >= 3:
        trace.finished = "invalid"
    return trace


def run_hybrid(skills, chat):
    """The model plans in batches. Scripts handle slips; the model handles everything else."""
    trace = Trace()
    runner = Runner(skills, trace)
    messages = begin(skills, chat, trace, BATCH)
    for _ in range(MAX_TURNS):
        if runner.spent():
            return trace
        message = chat(messages, max_tokens=400)
        calls = message.get("tool_calls", [])
        messages.append(dict(role="assistant", content=message.get("content") or "",
                             **({"tool_calls": calls} if calls else {})))
        steps = parse(message)
        if steps and steps[0][0] == "done":
            return finish(trace, skills, steps[0][1])
        report, news = [], None
        for name, arguments in steps:
            if name in ("look", "done"):
                continue
            if name == "pick":
                result = runner.pick(arguments["object"])
            elif skills.held:
                result = runner.release(skills.held, name, arguments)
            else:
                result = execute(skills, trace, name, arguments)
            report.append({"step": " ".join((name, *arguments.values())), **result.full()})
            news = skills.world.message()
            if news or not result.ok or runner.spent():
                break
        runner.look()
        content = dict(steps=report, steps_not_run=max(0, sum(n not in ("look", "done") for n, _ in steps)
                                                       - len(report)), map=compact(runner.objects))
        messages.append(dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(content))
                        if calls else dict(role="user", content="Answer with tool calls."))
        if news:
            messages.append(dict(role="user", content=news))
    return trace


ARMS = {
    "plan_rules": run_rules,
    "plan_expert": lambda skills, chat: run_rules(skills, chat, clear=True),
    "loop": run_loop,
    "hybrid": run_hybrid,
}
