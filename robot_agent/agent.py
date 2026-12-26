"""Tool-calling agent and the baselines it is compared with."""

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field

from .skills import Skills

MAX_CALLS = 20

SYSTEM = """You control a robot arm with a gripper through tools.

Rules:
- Object positions come from an internal map. The map is a snapshot and only changes when you call look.
- pick grasps an object at its mapped position. place releases the held object into or onto a target.
- The gripper holds one object at a time.
- Move only the objects the task names.
"""
CLOSED = SYSTEM + """- Call exactly one tool per turn, read its result, then decide the next step.
- Tools can fail. Objects can be bumped or dropped.
- Before calling done, look and check that the task is really finished.
"""
OPEN_LOOP = SYSTEM + """- Reply once with the complete ordered list of tool calls for the whole task. You will not see any results.
"""


def _tool(name, description, **parameters):
    return dict(type="function", function=dict(
        name=name, description=description, parameters=dict(
            type="object", required=list(parameters),
            properties={k: dict(type="string", description=v) for k, v in parameters.items()})))


TOOLS = [
    _tool("look", "Refresh the map and return every object with its position and container."),
    _tool("pick", "Grasp an object and lift it.", object="object name from the map"),
    _tool("place", "Carry the held object to a target and release it.",
          target="name of the container or object to release over"),
    _tool("done", "End the task.", summary="one sentence on the final state"),
]
ARGUMENTS = {t["function"]["name"]: set(t["function"]["parameters"]["required"]) for t in TOOLS}
ARGUMENTS["put_down"] = set()      # offered only by the arms in hybrid.py


class ChatClient:
    """Any OpenAI-compatible endpoint works, for example a local server or the DeepSeek API."""

    def __init__(self, base_url=None, model=None, timeout=900):
        # Several comma-separated servers may share the load; each worker process sticks to one.
        servers = (base_url or os.environ["LLM_BASE_URL"]).split(",")
        self.base_url = servers[os.getpid() % len(servers)].rstrip("/")
        self.model = model or os.environ["LLM_MODEL"]
        self.key = os.environ.get("LLM_API_KEY", "none")
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.seconds, self.timeout = 0.0, timeout
        self.tools = TOOLS

    def __call__(self, messages, max_tokens=256):
        body = json.dumps(dict(model=self.model, messages=messages, tools=self.tools, temperature=0,
                               max_tokens=max_tokens)).encode()
        request = urllib.request.Request(self.base_url + "/chat/completions", body, {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        start = time.time()
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            answer = json.load(response)
        self.seconds += time.time() - start
        self.calls += 1
        self.prompt_tokens += answer["usage"]["prompt_tokens"]
        self.completion_tokens += answer["usage"]["completion_tokens"]
        return answer["choices"][0]["message"]


@dataclass
class Trace:
    calls: list = field(default_factory=list)
    finished: str = "call_limit"   # done | unresolved | plan_end | call_limit | invalid

    def add(self, name, arguments, result, steps):
        self.calls.append(dict(tool=name, arguments=arguments, ok=result.ok, code=result.code,
                               data=result.data if name != "look" else {}, sim_step=steps))


def validate(call, known=ARGUMENTS):
    """Return (name, arguments), or raise ValueError with a message the model can act on."""
    name = call["function"]["name"]
    if name not in known:
        raise ValueError(f"Unknown tool {name}. Use one of {sorted(known)}.")
    try:
        arguments = json.loads(call["function"]["arguments"] or "{}")
    except json.JSONDecodeError:
        raise ValueError("Arguments are not valid JSON.") from None
    if not isinstance(arguments, dict) or set(arguments) != known[name]:
        raise ValueError(f"{name} takes exactly {sorted(known[name])}.")
    return name, {key: str(value) for key, value in arguments.items()}


def execute(skills, trace, name, arguments):
    result = getattr(skills, name)(**arguments)
    trace.add(name, arguments, result, skills.world.steps)
    return result


def opening_message(skills, trace):
    first = execute(skills, trace, "look", {})
    return f"Task: {skills.world.instruction}\n\nCurrent map:\n{json.dumps(first.data['objects'])}"


def make_plan(skills, trace, chat):
    """Ask once for the full plan. Both baselines without a model in the loop start here."""
    message = chat([dict(role="system", content=OPEN_LOOP),
                    dict(role="user", content=opening_message(skills, trace))], max_tokens=400)
    plan = []
    for call in message.get("tool_calls", []):
        try:
            name, arguments = validate(call)
        except ValueError:
            continue
        if name in ("pick", "place"):
            plan.append((name, arguments))
    return plan


def run_open_loop(skills, chat):
    trace = Trace()
    for name, arguments in make_plan(skills, trace, chat):
        execute(skills, trace, name, arguments)
    trace.finished = "plan_end"
    return trace


def run_rule_retry(skills, chat, attempts=4, verify=False):
    """Same plan as open loop, plus a hand-written recovery rule for each pick-place pair.

    With `verify`, a placement only counts once the refreshed map shows the object inside.
    """
    trace = Trace()
    plan = make_plan(skills, trace, chat)
    pairs = [(a[1], b[1]) for a, b in zip(plan, plan[1:]) if a[0] == "pick" and b[0] == "place"]
    for pick, place in pairs:
        for _ in range(attempts):
            if len(trace.calls) + 3 > MAX_CALLS:
                return trace
            result = execute(skills, trace, "pick", pick)
            if result.ok:
                result = execute(skills, trace, "place", place)
            seen = execute(skills, trace, "look", {}).data["objects"].get(pick["object"], {})
            if result.ok and (not verify or seen.get("inside") == place["target"]):
                break
    trace.finished = "plan_end"
    return trace


def run_closed_loop(skills, chat, feedback="full"):
    trace = Trace()
    messages = [dict(role="system", content=CLOSED),
                dict(role="user", content=opening_message(skills, trace))]
    invalid = 0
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
                trace.finished = "done"
                trace.calls.append(dict(tool="done", arguments=arguments, ok=True, code="ok", data={},
                                        sim_step=skills.world.steps))
                return trace
            result = execute(skills, trace, name, arguments)
            content = getattr(result, feedback)()
        messages.append(dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(content)))
    if invalid >= 3:
        trace.finished = "invalid"
    return trace


ARMS = {
    "open_loop": run_open_loop,
    "rule_retry": run_rule_retry,
    "rule_verify": lambda skills, chat: run_rule_retry(skills, chat, verify=True),
    "closed_binary": lambda skills, chat: run_closed_loop(skills, chat, "binary"),
    "closed_full": lambda skills, chat: run_closed_loop(skills, chat, "full"),
}
