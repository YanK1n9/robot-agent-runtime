"""Score every published run again from its raw episodes and compare with the committed report."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(path):
    before = path.read_bytes()
    published = json.loads(before)
    command = [sys.executable, "-m", "robot_agent.score", str(path.parent)]
    if published.get("unbuildable"):
        command += ["--unbuildable", *published["unbuildable"]]
    try:
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if run.returncode:
            return run.stderr.strip().splitlines()[-1]
        return None if json.loads(path.read_text()) == published else "report differs from the episodes"
    finally:
        path.write_bytes(before)


reports = sorted(ROOT.glob("runs/*/report.json"))
with ThreadPoolExecutor(4) as pool:
    problems = list(pool.map(check, reports))
for path, problem in zip(reports, problems):
    print(f"{path.parent.name}: {problem or 'ok'}")
sys.exit(not reports or any(problems))
