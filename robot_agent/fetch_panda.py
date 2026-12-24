"""Download the Franka USD that Isaac Lab references, with every file it points to, from NVIDIA's public asset server."""

import argparse
import re
import urllib.request
from pathlib import Path
from posixpath import dirname, join, normpath

ROOT = "https://dcb18d6mfegct.cloudfront.net/Assets/Isaac/6.3/Isaac/IsaacLab/Robots/FrankaEmika/"


def fetch(url, attempts=4):
    for left in reversed(range(attempts)):
        try:
            return urllib.request.urlopen(url, timeout=20).read()
        except OSError:
            if not left:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    waiting, seen = ["franka_panda.usda"], set()
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen.add(name)
        if name.startswith(("..", "/")):
            raise ValueError(f"Reference outside the robot's folder: {name}")
        path = args.output / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(fetch(ROOT + name))
        data = path.read_bytes()
        print(name, len(data))
        if data.startswith(b"#usda"):
            waiting += [normpath(join(dirname(name), ref)) for ref in re.findall(r"@([^@\n]+)@", data.decode())
                        if "://" not in ref and not ref.endswith(".mdl")]


if __name__ == "__main__":
    main()
