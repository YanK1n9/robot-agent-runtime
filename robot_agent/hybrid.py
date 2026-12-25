"""Arms for the open-ended tasks: scripted recovery, a tool-calling loop, and both combined."""

import json

from . import checker
from .agent import TOOLS, Trace, _tool, execute, validate
from .challenges import SPOKEN

EXTENDED_TOOLS = [
    TOOLS[0],
    _tool("pick", "Grasp an object and lift it. Reports its weight and whether that suggests an empty package."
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
- In the end, only the objects the user wants may be in the container.
- The user may send a new message while you work. The newest message overrides earlier ones.
"""
CAREFUL = "- Only place an object in a container once you know the user wants it there. Otherwise use put_down.\n"
LOOP = RULES + CAREFUL + """- Call exactly one tool per turn, read its result, then decide the next step.
- Tools can fail. Objects can be bumped or dropped.
- Before calling done, look and check that everything the user wants is inside the container.
"""
ONCE = RULES + """- The map below is up to date. Reply once with the complete ordered list of tool calls for the whole task.
- Follow every pick with a place or a put_down.
- You will not see any results. Where the task depends on something you do not know yet, commit to your best guess.
"""
BATCH = RULES + CAREFUL + """- Reply with the tool calls for the next part of the task, in order. A controller runs them.
- The controller already repeats grasps that slip and looks again after every step.
- It stops early at a failure it cannot fix or at a new user message, and reports what happened.
- If the next step depends on a result, such as a weight, end your list there and wait for the report.
- When the report shows that everything the user wants is inside the container, call only done.
"""
MAX_CALLS = 40
MAX_TURNS = 20
MAX_REJECTIONS = 2      # after that the agent may finish even if the checker disagrees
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


def unreleased(plan):
    return not plan or any(step[0] == "pick" and (after is None or after[0] == "pick")
                           for step, after in zip(plan, [*plan[1:], None]))


def completed(plan, container="basket_1"):
    """Send every object the plan leaves in the gripper to the container."""
    steps = []
    for step, after in zip(plan, [*plan[1:], None]):
        steps.append(step)
        if step[0] == "pick" and (after is None or after[0] == "pick"):
            steps.append(("place", dict(target=container)))
    return steps


def run_rules(skills, chat, clear=False, container="basket_1"):
    """One plan from the model, then scripts only. `clear` also moves blocking neighbours."""
    trace = Trace()
    runner = Runner(skills, trace, clear)
    messages = begin(skills, chat, trace, ONCE, EXTENDED_TOOLS[1:4])     # actions only
    plan = parse(chat(messages, max_tokens=400))
    if unreleased(plan):      # it often stops at the first pick; the baseline must not lose for that
        messages.append(dict(role="user", content=(
            f"Your list was: {'; '.join(' '.join((n, *a.values())) for n, a in plan) or 'empty'}. It does not release"
            " every picked object. Give the complete list again, with a place or put_down after each pick.")))
        plan = parse(chat(messages, max_tokens=400)) or plan
    for name, arguments in completed(plan, container):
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


def intent(chat, said, facts):
    """What the user wants, judged by the agent's own model in a fresh conversation."""
    names, tools, chat.tools = sorted(SPOKEN.values()), chat.tools, []
    try:
        text = chat([dict(role="user", content=checker.prompt(said, facts, names, photos=False, describe=True))],
                    max_tokens=300).get("content") or ""
    finally:
        chat.tools = tools
    return text, checker.parse(text, names, seen=False)


def photo_check(skills, chat, said, facts):
    """The tuned vision-language model judges the camera pictures: what is wanted and what is inside."""
    return chat.away(checker.ask, said, facts, [frame.color for frame in skills.world.last_view[0]])


def self_check(skills, chat, said, facts):
    """No tuned model: intent from the agent's model, basket contents from the camera map."""
    text, verdict = intent(chat, said, facts)
    inside = {SPOKEN[n] for n in skills.map if n in SPOKEN and n != skills.held and skills._container_of(n)}
    return text, verdict and (verdict[0], inside)


def routed_check(skills, chat, said, facts):
    """The tuned model looks. It also reads the intent, unless the user points at no object.

    Training covered how requests are built, not every category word, so a request like
    "everything made from milk" (not "the milk") goes to the larger agent model.
    """
    looked, seen = photo_check(skills, chat, said, facts)
    if any(f"the {name}" in message.lower() for message in said for name in SPOKEN.values()):
        return looked, seen
    text, meant = intent(chat, said, [])
    return f"{looked}\n---\n{text}", seen and meant and (meant[0], seen[1])


def review(skills, chat, trace, check, said):
    """Ask the checker about the scene as it is now. Returns feedback for the agent, or None."""
    rows = skills.look().data["objects"]
    skills.world.audit()
    text, verdict = check(skills, chat, said, checker.facts_of(trace.calls))
    problem = checker.complaint(verdict)
    trace.calls.append(dict(tool="check", arguments={}, ok=not problem, code="rejected" if problem else "ok",
                            data=dict(answer=text, problem=problem, said=list(said), readable=verdict is not None),
                            sim_step=skills.world.steps))
    if not problem:
        return None
    ids = {spoken: name for name, spoken in SPOKEN.items()}
    wanted, inside = verdict
    steps = [f"pick {ids[n]} out of the container and put_down" for n in sorted(inside - wanted)]
    steps += [f"pick {ids[n]} and place it in the container" for n in sorted(wanted - inside)]
    return dict(ok=False, error="check_failed", map=compact(rows), detail=(
        f"The task is not finished. An independent check of the scene found: {problem}."
        f" Next steps: {'; '.join(steps)}. Call done after that."))


def guard(skills, chat, trace, check, said):
    """Before a release into the container: does the user want this object there?

    An object lying low in the container cannot be taken out again, because the hand is wider
    than the opening. So a wrong object has to be stopped before it goes in.
    """
    held = skills.held
    text, verdict = check(skills, chat, said, checker.facts_of(trace.calls))
    wrong = bool(verdict) and SPOKEN[held] not in verdict[0]
    trace.calls.append(dict(tool="guard", arguments=dict(object=held), ok=not wrong, code="rejected" if wrong else "ok",
                            data=dict(answer=text, said=list(said), readable=verdict is not None),
                            sim_step=skills.world.steps))
    if not wrong:
        return None
    wanted = ", ".join(sorted(verdict[0])) or "nothing"
    return dict(ok=False, error="not_wanted", holding=held, detail=(
        f"Not placed. An independent check found that the user does not want the {SPOKEN[held]} in the container."
        f" Wanted there: {wanted}. Next step: put_down, then continue with what is wanted."))


def run_loop(skills, chat, check=None, before=False):
    """The model decides after every single skill. `check` may send it back when it calls done.

    With `before` the check also runs before each release into the container, once per object, and
    an episode that still fails the check in the end is reported as unresolved instead of done.
    """
    trace, invalid, rejections, stopped = Trace(), 0, 0, set()
    messages = begin(skills, chat, trace, LOOP)
    said = [skills.world.instruction]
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
            problem = None
            if name == "done":
                if check and (before or rejections < MAX_REJECTIONS):
                    problem = review(skills, chat, trace, check, said)
                    rejections += 1
                if not problem or rejections > MAX_REJECTIONS:
                    finish(trace, skills, arguments)
                    trace.finished = "unresolved" if problem else "done"
                    return trace
            elif name == "place" and before and skills.held in SPOKEN and skills.held not in stopped:
                problem = guard(skills, chat, trace, check, said)
                if problem:
                    stopped.add(skills.held)
            content = problem or execute(skills, trace, name, arguments).full()
            if name == "look":
                content = dict(map=compact(content["objects"]))
        messages.append(dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(content)))
        news = skills.world.message()
        if news:
            said.append(news)
            messages.append(dict(role="user", content=news))
    if invalid >= 3:
        trace.finished = "invalid"
    return trace


def run_hybrid(skills, chat):
    """The model plans in batches. Scripts handle slips; the model handles everything else."""
    trace = Trace()
    runner = Runner(skills, trace)
    messages = begin(skills, chat, trace, BATCH, EXTENDED_TOOLS[1:])     # the controller looks by itself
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
    "loop_self": lambda skills, chat: run_loop(skills, chat, self_check),
    "loop_tuned": lambda skills, chat: run_loop(skills, chat, photo_check),
    "loop_routed": lambda skills, chat: run_loop(skills, chat, routed_check),
    "loop_guard": lambda skills, chat: run_loop(skills, chat, routed_check, before=True),
    "hybrid": run_hybrid,
}
