"""A small U-Net for object classes, trained from scratch on rendered scenes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .perception import CLASSES


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, classes, widths=(24, 48, 96, 160, 224)):
        super().__init__()
        self.down = nn.ModuleList(block(a, b) for a, b in zip((3, *widths), widths))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.head = nn.Conv2d(widths[0], classes, 1)

    def forward(self, x):
        skips = []
        for index, layer in enumerate(self.down):
            x = layer(F.max_pool2d(x, 2) if index else x)
            skips.append(x)
        for layer, skip in zip(self.up, skips[-2::-1]):
            x = layer(torch.cat([F.interpolate(x, scale_factor=2.0), skip], 1))
        return self.head(x)


def augment(x):
    """Colour, exposure and sensor noise, drawn separately for every image."""
    n, device = len(x), x.device
    gain = torch.empty(n, 3, 1, 1, device=device).uniform_(.85, 1.15)
    exposure = torch.empty(n, 1, 1, 1, device=device).uniform_(.7, 1.35)
    gamma = torch.empty(n, 1, 1, 1, device=device).uniform_(.8, 1.25)
    noise = torch.empty(n, 1, 1, 1, device=device).uniform_(0, .02)      # down to none: a clean dark surface is an input too
    return ((x * gain * exposure).clamp(1e-4, 1) ** gamma + noise * torch.randn_like(x)).clamp(0, 1)


def scores(confusion, classes=CLASSES):
    hit = np.diag(confusion)
    iou = hit / np.maximum(1, confusion.sum(0) + confusion.sum(1) - hit)
    return {name: round(float(v), 3) for name, v in zip(("background", *classes), iou)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--crop", type=int, default=224)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--background", type=float, default=.3, help="weight of background pixels in the loss")
    parser.add_argument("--tabletop", action="store_true", help="use the classes of tabletop_perception.py")
    args = parser.parse_args()
    device, classes = args.device, CLASSES
    if args.tabletop:
        from .tabletop_perception import CLASSES as classes
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    data = np.load(args.data)
    images, masks = torch.from_numpy(data["images"]), torch.from_numpy(data["masks"])
    held = torch.from_numpy(data["job"] % 10 == 9)      # whole rendering jobs, not single images
    train, test = (~held).nonzero()[:, 0], held.nonzero()[:, 0]
    model = UNet(len(classes) + 1).to(device, memory_format=torch.channels_last)
    weight = torch.ones(len(classes) + 1).to(device)
    weight[0] = args.background
    steps = args.epochs * (len(train) // args.batch)
    optimizer = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps)
    start = time.time()

    def batch(index, crop=None):
        x, y = images[index], masks[index]
        if crop:
            top, left = torch.randint(0, x.shape[1] - crop + 1, (2,)).tolist()
            x, y = x[:, top:top + crop, left:left + crop], y[:, top:top + crop, left:left + crop]
        return x.to(device).permute(0, 3, 1, 2).float() / 255, y.to(device).long()

    for epoch in range(args.epochs):
        model.train()
        order, total = train[torch.randperm(len(train))], 0
        for i in range(0, len(order) - args.batch + 1, args.batch):
            x, y = batch(order[i:i + args.batch], args.crop)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = model(augment(x).contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(logits.float(), y, weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        print(f"epoch {epoch + 1} loss {total / (len(order) // args.batch):.4f} {time.time() - start:.0f}s",
              flush=True)
    model.eval().float()
    n = len(classes) + 1
    confusion = np.zeros((n, n), int)
    with torch.inference_mode():
        for i in range(0, len(test), args.batch):
            x, y = batch(test[i:i + args.batch])
            pred = model(x).argmax(1)
            confusion += torch.bincount((y * n + pred).ravel(), minlength=n * n).view(n, n).cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.output)
    report = dict(train_images=len(train), test_images=len(test), epochs=args.epochs, iou=scores(confusion, classes))
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
