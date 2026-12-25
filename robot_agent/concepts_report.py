"""Compare the post-training methods on the frozen category test, as fixed in runs/concepts/protocol.json."""

import argparse
import json
from pathlib import Path

import numpy as np

from .concepts import KNOWN, TEST

SEEDS = (1, 2, 3)
METHODS = ("sft", "opd", "grpo")


def by_concept(rows, key="exact"):
    """Mean per concept, recomputed from the stored answers."""
    found = {}
    for concept, (wanted, phrases) in TEST.items():
        mine = [r for r in rows if r["concept"] == concept]
        assert {r["phrase"] for r in mine} == set(phrases)
        for r in mine:
            assert r["wanted"] == sorted(wanted) and r["exact"] == (r["found"] == sorted(wanted))
        found[concept] = float(np.mean([r[key] for r in mine]))
    return found


def compare(one, two, concepts, draws=20000):
    """Difference of concept means, with a bootstrap over concepts."""
    gaps = np.array([one[c] - two[c] for c in concepts])
    means = gaps[np.random.default_rng(0).integers(len(gaps), size=(draws, len(gaps)))].mean(1)
    low, high = np.percentile(means, (2.5, 97.5))
    return dict(difference=round(float(gaps.mean()), 3), interval=[round(float(low), 3), round(float(high), 3)],
                better=int((gaps > 0).sum()), worse=int((gaps < 0).sum()))


def summary(folder):
    answers = lambda name: json.loads((folder / f"{name}.answers.json").read_text())
    report = lambda name: json.loads((folder / f"{name}.json").read_text())
    names = {"untuned": ["untuned"], "start": ["start"], **{m: [f"{m}-{s}" for s in SEEDS] for m in METHODS}}
    keys = ("exact", "per_object", "inside", "verdict")
    scores = {}
    for group, runs in names.items():
        each = [{k: by_concept(answers(r), k) for k in keys} for r in runs]
        scores[group] = {k: {c: float(np.mean([e[k][c] for e in each])) for c in TEST} for k in keys}
        scores[group]["seeds"] = [{c: e["exact"][c] for c in TEST} for e in each]
    teacher = [r for r in json.loads((folder.parent / "teacher.json").read_text()) if r["part"] == "test"]
    scores["teacher"] = dict(exact={c: float(np.mean([r["exact"] for r in teacher if r["concept"] == c])) for c in TEST})
    blind = [c for c in TEST if c not in KNOWN]
    mean = lambda values, over: round(float(np.mean([values[c] for c in over])), 3)
    result = dict(scores={}, comparisons={})
    for group, found in scores.items():
        result["scores"][group] = dict(blind_exact=mean(found["exact"], blind), all_exact=mean(found["exact"], TEST),
                                       **{f"blind_{k}": mean(found[k], blind) for k in keys[1:] if k in found},
                                       by_concept={c: round(v, 2) for c, v in found["exact"].items()})
        if group in names:
            result["scores"][group]["blind_exact_by_seed"] = [mean(s, blind) for s in found["seeds"]]
            result["scores"][group]["original_tasks_exact"] = [report(r)["original_tasks"]["exact"] for r in names[group]]
    pairs = [("grpo", "start"), ("sft", "start"), ("opd", "start"), ("grpo", "sft"), ("grpo", "opd"), ("opd", "sft")]
    for one, two in pairs:
        result["comparisons"][f"{one} - {two}"] = {
            label: compare(scores[one]["exact"], scores[two]["exact"], over) for label, over in (("blind", blind), ("all", list(TEST)))}
    start = result["scores"]["start"]["original_tasks_exact"][0]
    result["guardrail"] = {m: round(float(np.mean(result["scores"][m]["original_tasks_exact"])) - start, 4) for m in METHODS}
    low = result["comparisons"]["grpo - start"]["blind"]["interval"][0]
    result["primary_passed"] = low > 0 and result["guardrail"]["grpo"] >= -.02
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    result = summary(folder)
    (folder / "summary.json").write_text(json.dumps(result, indent=1) + "\n", newline="\n")
    print(json.dumps(result, indent=1))
