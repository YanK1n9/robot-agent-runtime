"""Fine-tune the completion checker and compare it with the original model on unseen scenes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .challenges import GROUPS, SPOKEN, WORDING
from .checker import answer, parse, prompt, sample_case, sample_text_case, with_absent_items
from .checker_model import CachedVision, adapter_state, chat, generate, load, resize

NAMES = sorted(SPOKEN.values())
DEVELOPMENT = dict(       # categories kept out of training to choose the recipe; drinks and dairy are the test
    spreads=(("butter", "cream cheese"), "Put whatever I could spread on toast in the basket."),
    tomato=(("tomato sauce", "ketchup"), "Put everything whose main ingredient is tomato in the basket."))


def read(folder, pattern):
    return [json.loads(line) for path in sorted(folder.glob(pattern)) for line in open(path)]


def question(rng, scene, descriptions=None):
    """The scene's own request half of the time, otherwise a fresh one about the same pictures."""
    case = scene
    while rng.random() < .5 or case["far"] != scene["far"]:
        case = sample_case(rng)
        if case["far"] == scene["far"]:
            break
    names = [str(n) for n in rng.permutation(NAMES)] if rng.random() < .5 else NAMES
    if rng.random() < .25:
        case, names = with_absent_items(rng, case, names)
    return (prompt(case["messages"], case["facts"], names, describe=bool(descriptions)),
            answer(names, case["wanted"], scene["inside"], descriptions))


class Vision:
    """Runs the frozen tower once per picture and keeps the features in main memory."""

    def __init__(self, model, processor, device):
        self.processor, self.device = processor, device
        self.tower = model.model.visual.to(device)
        self.cached = model.model.visual = CachedVision(self.tower)
        self.grid = None

    @torch.inference_mode()
    def add(self, paths, batch=16):
        import cv2
        from concurrent.futures import ThreadPoolExecutor
        first = len(self.cached.store)
        read_one = lambda path: resize(cv2.imread(str(path))[:, :, ::-1])
        with ThreadPoolExecutor(8) as pool:
            for i in range(0, len(paths), batch):
                pictures = list(pool.map(read_one, paths[i:i + batch]))
                inputs = self.processor.image_processor(images=pictures, return_tensors="pt")
                self.grid = inputs["image_grid_thw"][:1]
                last, deep = self.tower(inputs["pixel_values"].to(self.device, torch.bfloat16),
                                        grid_thw=inputs["image_grid_thw"].to(self.device))
                stack = torch.stack([last, *deep]).cpu()
                self.cached.store += [part.clone() for part in stack.chunk(len(pictures), 1)]
        return first

    def encode(self, texts, numbers, side="left"):
        """Token batch for texts that each refer to the given stored pictures."""
        pad = self.processor.image_token
        tokens = self.cached.store[0].shape[1]
        texts = [t.replace(pad, pad * tokens) for t in texts]
        self.processor.tokenizer.padding_side = side
        inputs = dict(self.processor.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False))
        numbers = [n for group in numbers for n in group]
        if numbers:
            inputs |= dict(pixel_values=torch.tensor(numbers), image_grid_thw=self.grid.repeat(len(numbers), 1))
        return {k: v.to(self.device) for k, v in inputs.items()}


def evaluate(model, vision, items, batch=4):
    """items: (prompt, picture numbers, wanted, inside). Returns metrics and raw answers."""
    model.eval()
    rows = []
    for i in range(0, len(items), batch):
        part = items[i:i + batch]
        texts = generate(model, vision.processor, vision.encode(
            [chat(vision.processor, p) for p, *_ in part], [n for _, n, *_ in part]))
        rows += [(t, parse(t, NAMES), set(w), set(s)) for t, (_, _, w, s) in zip(texts, part)]
    return summary([(verdict, w, s) for _, verdict, w, s in rows]), [t for t, *_ in rows]


def summary(rows):
    verdicts = [(v, w, s) for v, w, s in rows if v is not None]
    done = [(v[0] == v[1], w == s) for v, w, s in verdicts]
    right, wrong = [d for d, truth in done if truth], [d for d, truth in done if not truth]
    share = lambda values: round(float(np.mean(values)), 3) if values else None
    return dict(cases=len(rows), unreadable=len(rows) - len(verdicts),
                verdict_accuracy=round(sum(d == t for d, t in done) / len(rows), 3),
                finished_scenes=len(right), unfinished_scenes=len(wrong),
                false_alarms=share([not d for d in right]), missed_errors=share(wrong),
                wanted_exact=share([v[0] == w for v, w, _ in verdicts]),
                inside_exact=share([v[1] == s for v, _, s in verdicts]),
                inside_per_object=share([(n in v[1]) == (n in s) for v, _, s in verdicts for n in NAMES]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="adapter file; a .json report is written beside it")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--categories", type=Path, help="output of checker_categories.py")
    parser.add_argument("--descriptions", type=Path, help="output of checker_categories.py --describe")
    parser.add_argument("--text-share", type=float, default=1.0, help="text-only cases per training scene")
    parser.add_argument("--before", action="store_true", help="also measure the original model")
    parser.add_argument("--limit", type=int, default=None, help="training scenes, for quick checks")
    parser.add_argument("--memory-gb", type=float, default=5.0, help="hard cap; the GPU is shared")
    args = parser.parse_args()
    device, start = "cuda:0", time.time()
    torch.cuda.set_per_process_memory_fraction(args.memory_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(0)
    model, processor = load(args.model, args.rank)
    vision = Vision(model, processor, device)
    train, valid = read(args.data, "cases-1*.jsonl")[:args.limit], read(args.data, "cases-2*.jsonl")
    if args.limit:
        valid = valid[:max(24, args.limit // 10)]
    first = vision.add([args.data / "pictures" / f"{s['state']}-{i}.png" for s in train + valid for i in (0, 1)])
    for i, scene in enumerate(train + valid):
        scene["pictures"] = (first + 2 * i, first + 2 * i + 1)
    vision.tower.cpu()
    torch.cuda.empty_cache()
    model.to(device)
    print(f"{len(vision.cached.store)} pictures encoded, {time.time() - start:.0f} s", flush=True)

    descriptions = json.loads(args.descriptions.read_text()) if args.descriptions else None
    ask = lambda messages, facts: prompt(messages, facts, NAMES, describe=bool(descriptions))
    sets = dict(valid=[(ask(s["messages"], s["facts"]), s["pictures"], s["wanted"], s["inside"]) for s in valid])
    for group, (wanted, request) in DEVELOPMENT.items():
        sets[group] = [(ask([request], []), s["pictures"], wanted, s["inside"]) for s in valid[:100]]
    for group, members in GROUPS.items():      # never trained on; the earlier runs' wording
        wanted = [SPOKEN[m] for m in members]
        sets[group] = [(ask([WORDING["test"][group]], []), s["pictures"], wanted, s["inside"]) for s in valid[-100:]]
    report = dict(settings={k: str(v) for k, v in vars(args).items()}, train_scenes=len(train), before={}, after={})
    report["camera_map"] = summary([((set(s["wanted"]), set(s["mapped"])), set(s["wanted"]), set(s["inside"])) for s in valid])
    print("camera map", report["camera_map"], flush=True)
    texts = {}

    def measure(key):
        for name, items in sets.items():
            report[key][name], texts[f"{key} {name}"] = evaluate(model, vision, items)
            print(key, name, report[key][name], flush=True)
    if args.before:
        measure("before")

    rng = np.random.default_rng(1)
    parameters = [p.requires_grad_(True) for n, p in model.named_parameters() if n.endswith((".down", ".up"))]
    model.gradient_checkpointing_enable(dict(use_reentrant=False))
    optimizer = torch.optim.AdamW(parameters, args.rate, weight_decay=.01)
    categories = json.loads(args.categories.read_text()) if args.categories else []
    count = int(len(train) * args.text_share)
    steps = args.epochs * (len(train) + count) // (args.batch * args.accumulate)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min(1, (i + 1) / 20) * .5 * (
        1 + np.cos(np.pi * min(1, i / steps))))
    end = processor.tokenizer.eos_token
    losses, report["loss"], step = [], [], 0
    for epoch in range(args.epochs):
        examples = [(*question(rng, s, descriptions), s["pictures"]) for s in train]
        for _ in range(count):
            case = sample_text_case(rng, categories, descriptions)
            examples.append((case["prompt"], case["answer"], ()))
        rng.shuffle(examples)
        examples.sort(key=lambda e: len(e[2]) == 0)      # batches of one kind; text-only ones are short
        groups = [examples[i:i + args.batch] for i in range(0, len(examples) - args.batch + 1, args.batch)]
        rng.shuffle(groups)
        model.train()
        for i, part in enumerate(groups, 1):
            heads = [chat(processor, p, len(n)) for p, _, n in part]
            inputs = vision.encode([h + a + end for h, (_, a, _) in zip(heads, part)], [n for *_, n in part])
            hidden = model.model(**inputs, use_cache=False).last_hidden_state
            mask = torch.zeros_like(inputs["input_ids"], dtype=torch.bool)
            for row, (_, a, _) in enumerate(part):      # left padding: every answer ends at the last token
                mask[row, -len(processor.tokenizer(a + end, add_special_tokens=False)["input_ids"]):] = True
            logits = model.lm_head(hidden[:, :-1][mask[:, 1:]]).float()
            loss = torch.nn.functional.cross_entropy(logits, inputs["input_ids"][:, 1:][mask[:, 1:]])
            (loss / args.accumulate).backward()
            losses.append(loss.item())
            if i % args.accumulate == 0:
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                schedule.step()
                step += 1
                if step % 25 == 0:
                    report["loss"].append((step, round(float(np.mean(losses)), 4)))
                    print(f"step {step}/{steps} loss {np.mean(losses):.4f} {time.time() - start:.0f} s "
                          f"{torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB", flush=True)
                    losses = []
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(adapter_state(model), args.output)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    model.gradient_checkpointing_disable()
    measure("after")
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    args.output.with_suffix(".answers.json").write_text(json.dumps(texts) + "\n")
    print(f"finished in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
