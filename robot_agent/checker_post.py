"""Teach the tuned checker new everyday categories in one of three ways, from the same start and questions.

sft   imitate the teacher's final list
opd   on-policy distillation: the student answers, the teacher grades every verdict with a probability
grpo  reinforcement learning: several sampled answers per question, rewarded for right verdicts

Half of every batch is the original training material, learned by imitation in all three cases.
"""

import argparse
import json
import os
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .checker import ASK, answer, parse, prompt
from .checker_model import adapter_state, chat, generate, load
from .checker_train import NAMES, Vision, question, read
from .concepts import DEVELOPMENT, TEST, usable


def concept_question(rng, rows, weights, scene):
    """A category request about a scene. Things the teacher was unsure about are left out of the list."""
    row = rows[rng.choice(len(rows), p=weights)]
    extras = [n for n in row["names"] if n not in NAMES and n not in row["unsure"]]
    names = [n for n in NAMES if n not in row["unsure"]]
    names += [str(n) for n in rng.choice(extras, rng.integers(0, len(extras) + 1), replace=False)] if extras else []
    if rng.random() < .5:
        names = [str(n) for n in rng.permutation(names)]
    request = ASK[rng.integers(len(ASK))].format(row["phrase"])
    wanted = [n for n in names if n in row["yes"]]
    # The teacher grades single words, without room to reason, so it is told what it concluded when it had that room.
    # One line per object, at the very end: a single list was forgotten once the student's earlier verdicts were wrong.
    notes = "\nYou checked every object carefully before, and found:\n" + "\n".join(
        f"- {n}: {'fits' if n in wanted else 'does not fit'} \"{row['phrase']}\"" for n in names) + "\nAnswer according to these findings."
    return dict(prompt=prompt([request], [], names), blind=prompt([request], [], names, photos=False) + notes, names=names,
                wanted=wanted, inside=[n for n in names if n in scene["inside"]],
                pictures=scene["pictures"])


def balance(rows):
    """Frequent answers are drawn less often, so that no single list pays off as a guess."""
    lists = [tuple(sorted(set(r["yes"]) & set(NAMES))) for r in rows]
    seen = Counter(lists)
    weights = np.array([seen[k] ** -.5 for k in lists])
    return weights / weights.sum()


def reward(verdict, case):
    """Share of right verdicts, plus a bonus for a list that is right as a whole."""
    score = 0.0
    for found, truth, weight in zip(verdict, (case["wanted"], case["inside"]), (.7, .3)):
        right = np.mean([(n in found) == (n in truth) for n in case["names"]])
        score += weight * (.5 * right + .5 * (found == set(truth)))
    return float(score)


class Trainer:
    def __init__(self, args, model, vision):
        self.args, self.model, self.vision = args, model, vision
        self.tokenizer = vision.processor.tokenizer
        self.end = self.tokenizer.eos_token
        self.yes, self.no = (self.tokenizer(f" {w}", add_special_tokens=False)["input_ids"][0] for w in ("yes", "no"))
        self.parameters = [p.requires_grad_(True) for n, p in model.named_parameters() if n.endswith((".down", ".up"))]
        self.optimizer = torch.optim.AdamW(self.parameters, args.rate, weight_decay=.01)
        self.notes = Counter()

    def answers_logits(self, prompts, answers, pictures):
        """Per row: the answer's tokens and the logits that predict them."""
        processor = self.vision.processor
        heads = [chat(processor, p, len(n)) for p, n in zip(prompts, pictures)]
        inputs = self.vision.encode([h + a + self.end for h, a in zip(heads, answers)], pictures)
        hidden = self.model.model(**inputs, use_cache=False).last_hidden_state
        for row, text in enumerate(answers):
            ids = self.tokenizer(text + self.end, add_special_tokens=False)["input_ids"]
            tokens = inputs["input_ids"][row, -len(ids):]
            assert tokens.tolist() == ids
            yield tokens, self.model.lm_head(hidden[row, -len(ids) - 1:-1]).float()

    def imitate(self, cases, scale):
        for i in range(0, len(cases), self.args.batch):
            part = cases[i:i + self.args.batch]
            rows = self.answers_logits([c[0] for c in part], [c[1] for c in part], [c[2] for c in part])
            loss = sum(F.cross_entropy(logits, tokens) for tokens, logits in rows) * scale / len(cases)
            loss.backward()
            self.notes["imitation"] += loss.item() / scale

    @torch.no_grad()
    def sample(self, cases, count):
        """Draw every yes or no from the model and fill in the fixed text between them.

        Only verdicts are decisions, so only they are sampled, and only they are trained on later.
        """
        self.model.eval()
        self.model.gradient_checkpointing_disable()
        drawn = []
        for case in cases:
            ids = self.tokenizer(answer(case["names"], [], []), add_special_tokens=False)["input_ids"]
            ids = torch.tensor(ids, device=self.vision.device).repeat(count, 1)
            places = [i for i, t in enumerate(ids[0].tolist()) if t == self.no]
            assert len(places) == 2 * len(case["names"])
            inputs = self.vision.encode([chat(self.vision.processor, case["prompt"])] * count, [case["pictures"]] * count)
            out = self.model.model(**inputs, use_cache=True)
            cache, length, begin, verdicts = out.past_key_values, inputs["input_ids"].shape[1], 0, []
            for place in places:
                if place > begin:
                    span = torch.arange(length + begin, length + place, device=ids.device)
                    out = self.model.model(input_ids=ids[:, begin:place], past_key_values=cache, use_cache=True, cache_position=span)
                    begin = place
                logits = self.model.lm_head(out.last_hidden_state[:, -1]).float()[:, [self.yes, self.no]]
                yes = torch.rand(count, device=ids.device) < logits.softmax(-1)[:, 0]
                ids[:, place] = torch.where(yes, self.yes, self.no)
                verdicts.append(yes.tolist())
            for row in zip(*verdicts):
                drawn.append(tuple({n for n, v in zip(case["names"], row[k::2]) if v} for k in (0, 1)))
        self.model.gradient_checkpointing_enable(dict(use_reentrant=False))
        self.model.train()
        return drawn

    def sft(self, cases):
        self.imitate([(c["prompt"], answer(c["names"], c["wanted"], c["inside"]), c["pictures"]) for c in cases], .5)

    def verdict_places(self, tokens, names):
        """Positions of the wanted and inside verdicts among the answer's tokens, two per line."""
        places = [i for i, t in enumerate(tokens.tolist()) if t in (self.yes, self.no)]
        return (places[0::2], places[1::2]) if len(places) == 2 * len(names) else None

    def verdict_logits(self, cases, verdicts):
        """Per row: the two-way logits (yes, no) of the wanted and of the inside verdicts, in the order of the names."""
        rows = self.answers_logits([c["prompt"] for c in cases], [answer(c["names"], *v) for c, v in zip(cases, verdicts)],
                                   [c["pictures"] for c in cases])
        for case, (tokens, logits) in zip(cases, rows):
            yield [logits[spots][:, [self.yes, self.no]].log_softmax(-1) for spots in self.verdict_places(tokens, case["names"])]

    def opd(self, cases):
        verdicts = self.sample(cases, 1)
        items = [(c["blind"], [(n, n in v[0]) for n in c["names"]]) for c, v in zip(cases, verdicts)]
        servers = os.environ["TEACHER_URL"].split(",")

        def ask(job):
            request = urllib.request.Request(job[0], json.dumps(job[1]).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=900) as response:
                return json.load(response)
        belief = [None] * len(items)
        with ThreadPoolExecutor(len(servers)) as pool:
            for k, part in enumerate(pool.map(ask, [(s, items[k::len(servers)]) for k, s in enumerate(servers)])):
                belief[k::len(servers)] = part
        for i in range(0, len(cases), self.args.batch):
            part, loss = slice(i, i + self.args.batch), 0
            for case, wanted, logps in zip(cases[part], belief[part], self.verdict_logits(cases[part], verdicts[part])):
                inside = [float(n in case["inside"]) for n in case["names"]]      # the teacher has no photos; the simulator knows
                for logp, target in zip(logps, (wanted, inside)):
                    # Cross-entropy, not reverse KL: a student that is sure and wrong still gets a gradient.
                    target = torch.tensor(target, device=logp.device)
                    loss = loss - (target * logp[:, 0] + (1 - target) * logp[:, 1]).mean()
            (loss * .5 / len(cases) * self.args.weight).backward()
        share = lambda key: np.mean([np.mean([(p > .5) == (n in key(c, v)) for n, p in zip(c["names"], b)])
                                     for c, v, b in zip(cases, verdicts, belief)])
        self.notes["teacher agrees with student"] += share(lambda c, v: v[0])
        self.notes["teacher agrees with label"] += share(lambda c, v: c["wanted"])

    def grpo(self, cases):
        count = self.args.samples
        drawn = self.sample(cases, count)
        rewards = np.array([reward(v, c) for v, c in zip(drawn, [c for c in cases for _ in range(count)])]).reshape(-1, count)
        spread = rewards.std(1, keepdims=True)
        advantage = ((rewards - rewards.mean(1, keepdims=True)) / (spread + .05)).reshape(-1)
        self.notes["reward"] += rewards.mean()
        self.notes["groups that differ"] += float((spread > 1e-6).mean())
        self.notes["best is right"] += float((rewards.max(1) > .999).mean())
        merged = {}      # equal answers to one question share their gradient
        for index, (verdict, value) in enumerate(zip(drawn, advantage)):
            key = (index // count, *map(frozenset, verdict))
            merged[key] = merged.get(key, 0) + value
        jobs = [(cases[k], v, value) for (k, *v), value in merged.items() if abs(value) > 1e-6]
        for i in range(0, len(jobs), self.args.batch):
            part = jobs[i:i + self.args.batch]
            loss = 0
            for (case, verdict, value), logps in zip(part, self.verdict_logits([j[0] for j in part], [j[1] for j in part])):
                for logp, chosen in zip(logps, verdict):
                    picked = torch.tensor([0 if n in chosen else 1 for n in case["names"]], device=logp.device)
                    loss = loss - value * logp.gather(1, picked[:, None]).sum()
            (loss * .5 / len(drawn) * self.args.weight).backward()


def concept_set(group, scenes, repeats):
    """Every phrase with `repeats` scenes, in alphabetical and shuffled order of the objects."""
    rng, rows = np.random.default_rng(11), []
    for concept, (wanted, phrases) in group.items():
        for phrase in phrases:
            for k in range(repeats):
                scene = scenes[rng.integers(len(scenes))]
                names = [str(n) for n in rng.permutation(NAMES)] if k % 2 else NAMES
                rows.append((concept, phrase, prompt([ASK[k % len(ASK)].format(phrase)], [], names), scene["pictures"], set(wanted),
                             set(scene["inside"])))
    return rows


def measure(model, vision, rows, batch=8):
    model.eval()
    found = []
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][2]))
    texts = [None] * len(rows)
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        for k, text in zip(part, generate(model, vision.processor, vision.encode(
                [chat(vision.processor, rows[k][2]) for k in part], [rows[k][3] for k in part]))):
            texts[k] = text
    for text, (concept, phrase, _, _, wanted, inside) in zip(texts, rows):
        verdict = parse(text, NAMES)
        found.append(dict(concept=concept, phrase=phrase, wanted=sorted(wanted), found=verdict and sorted(verdict[0]),
                          exact=bool(verdict) and verdict[0] == wanted, inside=bool(verdict) and verdict[1] == inside,
                          verdict=bool(verdict) and (verdict[0] == verdict[1]) == (wanted == inside),
                          per_object=float(np.mean([(n in verdict[0]) == (n in wanted) for n in NAMES])) if verdict else 0.0))
    concepts = sorted({r["concept"] for r in found})
    mean = lambda key: round(float(np.mean([np.mean([r[key] for r in found if r["concept"] == c]) for c in concepts])), 3)
    return dict(questions=len(found), **{k: mean(k) for k in ("exact", "per_object", "inside", "verdict")},
                by_concept={c: round(float(np.mean([r["exact"] for r in found if r["concept"] == c])), 2) for c in concepts}), found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("none", "sft", "opd", "grpo"))
    parser.add_argument("model", type=Path)
    parser.add_argument("adapter", type=Path, help="where every method starts; - for the untuned model (only with none)")
    parser.add_argument("data", type=Path)
    parser.add_argument("concepts", type=Path, help="folder with the output of concepts.py generate and uses")
    parser.add_argument("output", type=Path, help="adapter file; a .json report is written beside it")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--questions", type=int, default=8, help="category questions per step, and as many original ones")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--rate", type=float, default=1e-4)
    parser.add_argument("--weight", type=float, default=1.0, help="of the category loss")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenes", type=int, default=2000)
    parser.add_argument("--every", type=int, default=0, help="measure the development set every so many steps")
    parser.add_argument("--test", action="store_true", help="measure the frozen test set at the end")
    parser.add_argument("--memory-gb", type=float, default=5.0, help="hard cap; the GPU is shared")
    args = parser.parse_args()
    device, start = "cuda:0", time.time()
    torch.cuda.set_per_process_memory_fraction(args.memory_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(args.seed)
    model, processor = load(args.model, adapter=None if str(args.adapter) == "-" else args.adapter)
    vision = Vision(model, processor, device)
    train = read(args.data, "cases-1*.jsonl")[:args.scenes] if args.method != "none" else []
    valid = read(args.data, "cases-2*.jsonl")[:None if args.test else 100]
    first = vision.add([args.data / "pictures" / f"{s['state']}-{i}.png" for s in train + valid for i in (0, 1)])
    for i, scene in enumerate(train + valid):
        scene["pictures"] = (first + 2 * i, first + 2 * i + 1)
    vision.tower.cpu()
    torch.cuda.empty_cache()
    model.to(device)
    print(f"{len(vision.cached.store)} pictures encoded, {time.time() - start:.0f} s", flush=True)
    report = dict(settings={k: str(v) for k, v in vars(args).items()}, development=[], log=[])

    def develop(step):
        result, _ = measure(model, vision, concept_set(DEVELOPMENT, valid[:100], 4))
        report["development"].append(dict(step=step, **result))
        print("development", step, result, flush=True)

    if args.method != "none":
        rows = [r for r in usable(args.concepts) if len(set(NAMES) - set(r["unsure"])) >= 4]
        report["phrases"] = len(rows)
        weights, rng = balance(rows), np.random.default_rng([21, args.seed])
        trainer = Trainer(args, model, vision)
        schedule = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda i: min(1, (i + 1) / 10) * .5 * (
            1 + np.cos(np.pi * min(1, i / args.steps))))
        model.gradient_checkpointing_enable(dict(use_reentrant=False))
        for step in range(1, args.steps + 1):
            scenes = [train[i] for i in rng.integers(len(train), size=2 * args.questions)]
            fresh = [concept_question(rng, rows, weights, s) for s in scenes[:args.questions]]
            old = [(*question(rng, s), s["pictures"]) for s in scenes[args.questions:]]
            model.train()
            trainer.imitate(old, .5)
            getattr(trainer, args.method)(fresh)
            torch.nn.utils.clip_grad_norm_(trainer.parameters, 1.0)
            trainer.optimizer.step()
            trainer.optimizer.zero_grad(set_to_none=True)
            schedule.step()
            if step % 10 == 0:
                note = {k: round(float(v) / 10, 4) for k, v in trainer.notes.items()}
                trainer.notes.clear()
                report["log"].append(dict(step=step, seconds=round(time.time() - start), **note))
                print(f"step {step}/{args.steps} {note} {time.time() - start:.0f} s "
                      f"{torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB", flush=True)
            if args.every and step % args.every == 0 and step < args.steps:
                model.gradient_checkpointing_disable()
                develop(step)
                model.gradient_checkpointing_enable(dict(use_reentrant=False))
        trainer.optimizer.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()
        torch.save(adapter_state(model), args.output)
    develop(args.steps if args.method != "none" else 0)
    if args.test:
        report["test"], answers = measure(model, vision, concept_set(TEST, valid, 6))
        print("test", report["test"], flush=True)
        args.output.with_suffix(".answers.json").write_text(json.dumps(answers) + "\n")
        kept = [("valid", "", prompt(s["messages"], s["facts"], NAMES), s["pictures"], set(s["wanted"]), set(s["inside"])) for s in valid]
        result, answers = measure(model, vision, kept)
        report["original_tasks"] = {k: result[k] for k in ("questions", "exact", "inside", "verdict")}
        print("original tasks", report["original_tasks"], flush=True)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"finished in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
