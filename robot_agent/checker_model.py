"""Qwen3-VL with a switchable LoRA adapter on its language half. The vision half stays frozen."""

import math

import torch
from torch import nn

from .checker import IMAGE_SIDE

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRA(nn.Module):
    enabled = True      # class-wide: one server answers for both the original and the tuned model

    def __init__(self, base, rank, scale=2.0):
        super().__init__()
        self.base, self.scale = base, scale
        place = dict(device=base.weight.device, dtype=torch.float32)
        self.down = nn.Parameter(torch.empty(rank, base.in_features, **place))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, **place))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        if not LoRA.enabled:
            return out
        return out + self.scale * (x @ self.down.to(x.dtype).T) @ self.up.to(x.dtype).T


def load(path, rank=16, adapter=None):
    """Model on the CPU in bfloat16, with its processor."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.requires_grad_(False).eval()
    saved = torch.load(adapter, map_location="cpu", weights_only=True) if adapter else None
    if saved:
        rank = next(iter(saved.values())).shape[0 if next(iter(saved)).endswith("down") else 1]
    for layer in model.model.language_model.layers:
        for part in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                if hasattr(part, name):
                    setattr(part, name, LoRA(getattr(part, name), rank))
    if saved:
        missing = set(adapter_state(model)) ^ set(saved)
        if missing:
            raise ValueError(f"Adapter does not fit the model: {sorted(missing)[:3]}")
        model.load_state_dict(saved, strict=False)
    processor = AutoProcessor.from_pretrained(path)
    processor.tokenizer.padding_side = "left"
    return model, processor


def adapter_state(model):
    return {name: value.detach().cpu() for name, value in model.named_parameters()
            if name.endswith((".down", ".up"))}


def resize(picture):
    import cv2
    return cv2.resize(picture, (IMAGE_SIDE, IMAGE_SIDE), interpolation=cv2.INTER_CUBIC)


def chat(processor, prompt, pictures=2):
    content = [dict(type="image")] * pictures + [dict(type="text", text=prompt)]
    return processor.apply_chat_template([dict(role="user", content=content)], add_generation_prompt=True, tokenize=False)


class CachedVision(nn.Module):
    """Stands in for the frozen vision tower: `pixel_values` holds picture numbers, not pixels."""
    dtype = torch.long

    def __init__(self, tower):
        super().__init__()
        self.spatial_merge_size = tower.spatial_merge_size
        self.store = []

    def forward(self, numbers, grid_thw=None):
        parts = [self.store[int(n)] for n in numbers.reshape(-1)]
        stack = torch.cat(parts, 1).to(numbers.device, non_blocking=True)
        return stack[0], list(stack[1:])


@torch.inference_mode()
def generate(model, processor, inputs, max_new_tokens=220):
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
