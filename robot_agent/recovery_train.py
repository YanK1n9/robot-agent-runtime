"""Fine-tune the text model on the expert's notes from recovery.py (LoRA), and merge the result for llm_server.py.

The 8B model is spread over all visible GPUs, a few layers on each, because the GPUs are shared and little memory is free.
Embedding and output layer stay on the CPU; the output layer only sees the few positions that carry a label.
"""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .checker_model import TARGETS, LoRA, adapter_state
from .recovery import TEST_KINDS, practice
from .tabletop_agent import TABLETOP_TOOLS

KEEP = dict(after_error=1.0, after_slip=.8, which=1.0, done=.35, plain=.4)      # share of each kind of note that is used


def lines(tokenizer, note):
    """Token ids and the number of them that belong to the prompt, exactly as the server builds it."""
    tools = None if note["kind"] == "which" else TABLETOP_TOOLS
    prompt = tokenizer.apply_chat_template(note["messages"], tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    answer = note["answer"]
    if tools:
        answer = '<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>' % (answer["name"], answer["arguments"])
    first = tokenizer(prompt)["input_ids"]
    return first + tokenizer(answer + "<|im_end|>")["input_ids"], len(first)


def choose(notes, count, seed):
    rng = np.random.default_rng(seed)
    kept = [n for n in notes if rng.random() < KEEP[n["kind"]]]
    return [kept[i] for i in rng.permutation(len(kept))[:count]]


def add_adapter(model, rank):
    model.requires_grad_(False)
    for layer in model.model.layers:
        for part in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                if hasattr(part, name):
                    setattr(part, name, LoRA(getattr(part, name), rank))


class Spread:
    """The model's layers on several GPUs."""

    def __init__(self, path, rank, memory_gb):
        from transformers import AutoModelForCausalLM
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        add_adapter(self.model, rank)
        count = torch.cuda.device_count()
        self.where = [f"cuda:{i * count // len(self.model.model.layers)}" for i in range(len(self.model.model.layers))]
        for index in range(count):
            total = torch.cuda.get_device_properties(index).total_memory
            torch.cuda.set_per_process_memory_fraction(memory_gb * 2 ** 30 / total, index)
        for layer, device in zip(self.model.model.layers, self.where):
            layer.to(device)

    def __call__(self, ids, start):
        """Logits (on the CPU) that predict the tokens from `start` on."""
        body = self.model.model
        x = body.embed_tokens(torch.tensor([ids]))
        turn = body.rotary_emb(x, torch.arange(len(ids))[None])
        x.requires_grad_(torch.is_grad_enabled())
        for layer, device in zip(body.layers, self.where):
            if x.device != torch.device(device):
                x = x.cpu().to(device)      # direct copies between GPUs arrived corrupted on our server, without an error
            here = tuple(t.to(device) for t in turn)
            run = lambda h, layer=layer, here=here: first(layer(h, attention_mask=None, position_embeddings=here))
            x = checkpoint(run, x, use_reentrant=False) if torch.is_grad_enabled() else run(x)
        return self.model.lm_head(body.norm(x[:, start - 1:-1].cpu()))[0].float()


def first(out):
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def check(spread, samples, threads):
    """Share of notes whose whole answer the model would give by itself (greedy)."""
    def right(sample):
        kind, ids, start = sample
        with torch.no_grad():
            return kind, bool((spread(ids, start).argmax(-1) == torch.tensor(ids[start:])).all())
    with ThreadPoolExecutor(threads) as pool:
        rows = list(pool.map(right, samples))
    total, good = Counter(k for k, _ in rows), Counter(k for k, ok in rows if ok)
    return {k: f"{good[k]}/{total[k]}" for k in sorted(total)}


def train(args):
    from transformers import AutoTokenizer
    begin = time.time()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    notes = choose(practice(range(args.seed * 100000, args.seed * 100000 + args.tables)), args.samples, args.seed)
    held_out = choose(practice(range(800000, 800000 + 120), kinds=TEST_KINDS, words=1), args.check, 0)
    samples, tests = ([(n["kind"], *lines(tokenizer, n)) for n in part] for part in (notes, held_out))
    samples = [s for s in samples if len(s[1]) <= args.longest]
    print(len(samples), "notes", Counter(k for k, *_ in samples), "tokens", sum(len(i) for _, i, _ in samples), flush=True)
    spread = Spread(args.model, args.rank, args.memory_gb)
    parameters = [p for p in spread.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.rate, weight_decay=0.0)
    report = dict(settings={k: v.name if isinstance(v, Path) else str(v) for k, v in vars(args).items()}, notes=Counter(k for k, *_ in samples), before=check(spread, tests, args.threads))
    print("before", report["before"], f"{time.time() - begin:.0f} s", flush=True)
    steps, curve = len(samples) // args.batch, []

    def work(sample):
        _, ids, start = sample
        loss = torch.nn.functional.cross_entropy(spread(ids, start), torch.tensor(ids[start:]))
        (loss / args.batch).backward()
        return float(loss.detach())
    with ThreadPoolExecutor(args.threads) as pool:
        for step in range(steps):
            rate = args.rate * min(1, (step + 1) / 10) * (1 - step / steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            losses = list(pool.map(work, samples[step * args.batch:(step + 1) * args.batch]))
            norm = torch.stack([p.grad.norm().cpu() for p in parameters]).norm()
            if norm > 1:
                for p in parameters:
                    p.grad.mul_(1 / float(norm))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            curve.append(round(float(np.mean(losses)), 4))
            if step % 10 == 9:
                peak = max(torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())) / 2 ** 30
                print(f"{step + 1}/{steps} loss {np.mean(curve[-10:]):.4f} {time.time() - begin:.0f} s, {peak:.1f} GB", flush=True)
    report.update(after=check(spread, tests, args.threads), loss=curve, seconds=round(time.time() - begin))
    print("after", report["after"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half() for k, v in adapter_state(spread.model).items()}, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=1), newline="\n")


def merge(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    saved = torch.load(args.merge, map_location="cpu", weights_only=True)
    modules, used = dict(model.named_modules()), 0
    for name in {k.rsplit(".", 1)[0] for k in saved}:
        weight = modules[name].weight.data
        weight.copy_((weight.float() + LoRA.__init__.__defaults__[0] * saved[f"{name}.up"].float() @ saved[f"{name}.down"].float()).to(weight.dtype))
        used += 2
    if used != len(saved):
        raise ValueError("Adapter does not fit the model.")
    model.save_pretrained(args.output)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="adapter file, or the folder for the merged model")
    parser.add_argument("--merge", type=Path, help="adapter to merge into the model instead of training")
    parser.add_argument("--tables", type=int, default=1200, help="practice tables to draw notes from")
    parser.add_argument("--samples", type=int, default=2400)
    parser.add_argument("--check", type=int, default=200)
    parser.add_argument("--longest", type=int, default=2600, help="tokens; longer notes are left out to save memory")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--rate", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2, help="samples on their way through the GPUs at the same time")
    parser.add_argument("--memory-gb", type=float, default=5.0, help="hard cap on each GPU; they are shared")
    parser.add_argument("--seed", type=int, default=1)
    options = parser.parse_args()
    merge(options) if options.merge else train(options)
