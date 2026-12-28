"""Score a finished run: success rates, paired comparisons and false completion claims."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

from .evaluate import expand
from .sim import LIBERO_PRO, PRO_FILES, PRO_TASKS, TABLETOP, Scenario


def wilson(hits, total, z=1.96):
    rate, scale = hits / total, 1 + z * z / total
    center = rate + z * z / (2 * total)
    margin = z * np.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return [round(float((center - margin) / scale), 3), round(float((center + margin) / scale), 3)]


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0


def false_claim(row):
    return row["finished"] == "done" and not row["success"]


def paired(rows, first, second, keep, rng, value=lambda row: row["success"]):
    """Compare two arms on identical scenes; resample task-state clusters for the interval."""
    clusters = defaultdict(list)
    for scene, arms in rows.items():
        if keep(scene):
            clusters[scene[:3]].append((value(arms[first]), value(arms[second])))
    pairs = [p for group in clusters.values() for p in group]
    wins = sum(a and not b for a, b in pairs)
    losses = sum(b and not a for a, b in pairs)
    groups = [np.array(g, dtype=float) for g in clusters.values()]
    draws = []
    for _ in range(4000):
        sample = np.vstack([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        draws.append(sample[:, 0].mean() - sample[:, 1].mean())
    return dict(first=first, second=second, pairs=len(pairs), first_only=wins, second_only=losses,
                difference=round((wins - losses) / len(pairs), 3),
                ci95=[round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])],
                mcnemar_p=exact_mcnemar(wins, losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--unbuildable", nargs="*", default=[], metavar="SUITE-TASK-STATE-CONDITION",
                        help="scenes the generator could not arrange, so that no arm ever started")
    args = parser.parse_args()
    raw = (args.run / "protocol.json").read_bytes()
    protocol, digest = json.loads(raw), hashlib.sha256(raw).hexdigest()
    names = {json.dumps(v, sort_keys=True): k for k, v in protocol["conditions"].items()}
    rows, cells = defaultdict(dict), defaultdict(list)
    for arm, spec in expand(protocol):
        extra = {k: v for k, v in spec.items() if k not in ("suite", "task", "state", "seed")}
        place = spec["state"]
        if "scenes" in protocol:      # single scenes, told apart by their seed instead of a state number
            condition = next(k for k, v in protocol["conditions"].items() if v.items() <= spec.items())
            place = f"{spec['seed']}-{spec['challenge']}"
        else:
            condition = names[json.dumps(extra, sort_keys=True)]
        path = args.run / "episodes" / f"{arm}-{Scenario(**spec).key()}.json"
        if f"{spec['suite']}-{spec['task']}-{spec['state']}-{condition}" in args.unbuildable:
            if path.exists():
                raise ValueError(f"An arm did run in this scene: {path.name}")
            continue
        row = json.loads(path.read_text())
        if row["protocol_sha256"] != digest or row["scenario"] != spec:
            raise ValueError(f"Evidence does not match the protocol: {arm} {spec}")
        rows[spec["suite"], spec["task"], place, condition][arm] = row
        cells[arm, condition].append(row)
        cells[arm, "all"].append(row)

    table = {}
    for (arm, condition), group in cells.items():
        hits = sum(r["success"] for r in group)
        table.setdefault(arm, {})[condition] = dict(
            success=hits, episodes=len(group), rate=round(hits / len(group), 3), ci95=wilson(hits, len(group)),
            sim_steps=round(float(np.mean([r["sim_steps"] for r in group if r["sim_steps"] is not None])), 1),
            llm_calls=round(float(np.mean([r["llm"]["calls"] for r in group if r["llm"]])), 2),
            claimed_done_but_failed=sum(map(false_claim, group)),
            endings=dict(Counter(r["finished"] for r in group)))
    rng = np.random.default_rng(0)
    kinds = sorted({scene[3].partition("/")[2] for scene in rows})    # "" unless conditions name a sensor
    scopes = []
    for kind in kinds:
        tail = f"/{kind}" if kind else ""
        scopes += [("disturbed" + tail, lambda s, t=tail: s[3].endswith(t) and not s[3].startswith("nominal")),
                   ("nominal" + tail, lambda s, t=tail: s[3] == "nominal" + t)]
    comparisons = [] if "compare" in protocol else [
        dict(scope=scope, **paired(rows, "closed_full", other, keep, rng))
        for other in ("open_loop", "closed_binary", "rule_retry") if other in protocol["arms"]
        for scope, keep in scopes]
    if "compare" in protocol:      # protocols with their own arms name the pairs to compare
        scopes = [("all", lambda s: True)] + [(k, lambda s, k=k: s[3] == k) for k in protocol["conditions"]]
        comparisons = [dict(scope=scope, **paired(rows, first, second, keep, rng))
                       for first, second in protocol["compare"] for scope, keep in scopes]
    if protocol.get("compare_false_claims"):      # here fewer is better
        comparisons += [dict(scope="false claims", **paired(rows, first, second, lambda s: True, rng, false_claim))
                        for first, second in protocol["compare"]]
    sensors = {}
    for sensor in ("state", "camera"):      # protocols that run both sensors on the same scenes
        for scene, arms in rows.items():
            condition, _, kind = scene[3].partition("/")
            if kind == sensor:
                for arm, row in arms.items():
                    sensors.setdefault((*scene[:3], (condition, arm)), {})[sensor] = row
    if sensors:
        comparisons += [dict(scope=f"{arm}, all conditions", **paired(
            sensors, "camera", "state", lambda s, arm=arm: s[3][1] == arm, rng)) for arm in protocol["arms"]]
    by_length = {arm: {suite: "{}/{}".format(
        sum(a[arm]["success"] for s, a in rows.items() if s[0] == suite),
        sum(s[0] == suite for s in rows)) for suite in dict.fromkeys(s[0] for s in rows)} for arm in protocol["arms"]}
    injected = Counter(e["fault"] for a in rows.values() for r in a.values() for e in r["faults"])
    report = dict(protocol_sha256=digest, table=table, comparisons=comparisons, by_suite=by_length,
                  faults_injected=injected)
    audited = args.run / "instructions.json"      # see recovery_scenes.py --audit
    if audited.exists():
        good = {(r["scene"]["suite"], r["scene"]["task"], f"{r['scene']['seed']}-{r['scene']['challenge']}")
                for r in json.loads(audited.read_text()) if r["holds"]}
        parts = {"instruction holds": lambda s: s[:3] in good, "instruction no longer holds": lambda s: s[:3] not in good,
                 "instruction holds, goal suites": lambda s: s[:3] in good and "goal" in s[0],
                 "instruction holds, spatial suites": lambda s: s[:3] in good and "spatial" in s[0]}
        report["parts"] = {name: {arm: f"{sum(a[arm]['success'] for s, a in rows.items() if keep(s))}/{sum(map(keep, rows))}"
                                  for arm in protocol["arms"]} for name, keep in parts.items()}
        report["comparisons"] += [dict(scope=name, **paired(rows, first, second, keep, rng))
                                  for name, keep in parts.items() for first, second in protocol["compare"]]
    tasks = set(protocol.get("tasks", ()))
    if tasks and tasks <= set(LIBERO_PRO):
        report["by_task"] = {arm: {suite: {} for suite in protocol["tasks"]} for arm in protocol["arms"]}
        for (suite, task, *_), arms in sorted(rows.items(), key=lambda item: item[0][:3]):
            for arm, row in arms.items():
                cell = report["by_task"][arm][suite].setdefault(PRO_TASKS[task], [0, 0])
                cell[0] += row["success"]
                cell[1] += 1
        # The benchmark stops learned policies after 280 control steps. The skills have no such limit here.
        report["within_280_steps"] = {arm: {suite: sum(a[arm]["success"] and a[arm]["sim_steps"] <= 280 for s, a in rows.items()
                                                      if s[0] == suite) for suite in protocol["tasks"]} for arm in protocol["arms"]}
    if tasks and tasks <= set(TABLETOP):
        limits = dict(goal=300, spatial=220)      # control steps the benchmark allows learned policies
        report["by_task"], report["within_step_limit"] = {}, {}
        for arm in protocol["arms"]:
            for suite, tasks in protocol["tasks"].items():
                kind = suite.split("_")[1]
                mine = [(s, a[arm]) for s, a in rows.items() if s[0] == suite]
                report["by_task"].setdefault(arm, {})[suite] = {PRO_FILES[kind][task]: dict(
                    instruction=next(r["instruction"] for s, r in mine if s[1] == task),
                    success=sum(r["success"] for s, r in mine if s[1] == task),
                    episodes=sum(s[1] == task for s, _ in mine)) for task in tasks}
                report["within_step_limit"].setdefault(arm, {})[suite] = sum(
                    r["success"] and r["sim_steps"] <= limits[kind] for _, r in mine)
    if args.unbuildable:
        report["unbuildable"] = args.unbuildable
    (args.run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
