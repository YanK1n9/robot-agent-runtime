"""The same validation questions for a text model that reads the camera map instead of the photos."""

import argparse
import json
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from .agent import ChatClient
from .challenges import GROUPS, SPOKEN, WORDING
from .checker import parse, prompt
from .checker_train import DEVELOPMENT, NAMES, read, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inside", type=Path,
                        help="answers of a tuned model (checker_train): it says what is inside, the text model only what is wanted")
    parser.add_argument("--limit", type=int, default=None, help="use only the first scenes of every set")
    args = parser.parse_args()
    seen = json.loads(args.inside.read_text()) if args.inside else None
    valid = read(args.data, "cases-2*.jsonl")
    sets = dict(valid=[(s["messages"], s["facts"], s["wanted"], s) for s in valid],
                **{group: [([request], [], wanted, s) for s in valid[:100]]
                   for group, (wanted, request) in DEVELOPMENT.items()})
    for group, members in GROUPS.items():
        sets[group] = [([WORDING["test"][group]], [], [SPOKEN[m] for m in members], s) for s in valid[-100:]]
    clients = [ChatClient(url) for url in os.environ["LLM_BASE_URL"].split(",")]

    pending, lock = {}, threading.Lock()

    def once(question, index):
        """Many scenes share one question when the model does not see the basket."""
        with lock:
            mine = question not in pending
            slot = pending.setdefault(question, Future())
        if mine:
            client = clients[index % len(clients)]
            client.tools = []
            slot.set_result(client([dict(role="user", content=question)], max_tokens=300).get("content") or "")
        return slot.result(timeout=1800)

    def one(job):
        group, index, (messages, facts, wanted, scene) = job
        text = once(prompt(messages, facts, NAMES, photos=False, describe=True,
                           contents=None if seen else scene["mapped"]), index)
        verdict = parse(text, NAMES, seen=not seen)
        if seen and verdict:
            looked = parse(seen[f"after {group}"][index], NAMES)
            verdict = looked and (verdict[0], looked[1])
        return text, verdict, set(wanted), set(scene["inside"])
    report, answers = {}, {}
    with ThreadPoolExecutor(32) as pool:
        for name, items in sorted(sets.items(), key=lambda s: len(s[1])):
            rows = list(pool.map(one, [(name, i, item) for i, item in enumerate(items[:args.limit])]))
            report[name], answers[name] = summary([r[1:] for r in rows]), [r[0] for r in rows]
            print(name, report[name], flush=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    args.output.with_suffix(".answers.json").write_text(json.dumps(answers) + "\n")


if __name__ == "__main__":
    main()
