"""Convert an FP8 (E4M3, block-scaled) checkpoint to bfloat16 so that a CPU can run it."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCALE = "_scale_inv"      # despite the name, stored values are multiplied by it


def restore(weight, scale):
    rows, columns = (n // s for n, s in zip(weight.shape, scale.shape))
    wide = scale.float().repeat_interleave(rows, 0).repeat_interleave(columns, 1)
    return (weight.float() * wide).to(torch.bfloat16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    index = json.loads((args.source / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {name: safe_open(args.source / name, "pt") for name in sorted(set(index.values()))}

    def convert(name):
        tensor = shards[index[name]].get_tensor(name)
        if name + SCALE not in index:
            return name, tensor.clone()
        scale = shards[index[name + SCALE]].get_tensor(name + SCALE)
        if any(n % s for n, s in zip(tensor.shape, scale.shape)):
            raise ValueError(f"{name}: shape {tuple(tensor.shape)} does not divide into blocks")
        return name, restore(tensor, scale)

    names = [n for n in index if not n.endswith(SCALE)]
    parts, new_index = [names[i::12] for i in range(12)], {}
    torch.set_num_threads(4)
    with ThreadPoolExecutor(12) as pool:
        for number, part in enumerate(parts):
            file = f"model-{number + 1:05d}-of-{len(parts):05d}.safetensors"
            save_file(dict(pool.map(convert, part)), args.output / file, metadata={"format": "pt"})
            new_index.update(dict.fromkeys(part, file))
            print(file, flush=True)
    (args.output / "model.safetensors.index.json").write_text(json.dumps(
        dict(metadata={}, weight_map=new_index)))
    config = json.loads((args.source / "config.json").read_text())
    config.pop("quantization_config")
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    for file in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt"):
        shutil.copy(args.source / file, args.output / file)


if __name__ == "__main__":
    main()
