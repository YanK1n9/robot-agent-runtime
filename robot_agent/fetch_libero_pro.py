"""Download the task files and initial states of the LIBERO-PRO object, goal and spatial suites (position and task
perturbation).

Source: https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro (CC BY 4.0), paper https://arxiv.org/abs/2510.03827.
"""

import argparse
import hashlib
import urllib.request
from pathlib import Path

from .sim import LIBERO_PRO, PRO_FILES, TABLETOP

REVISION = "c86fc3b8293185a6f373677018ff3e37f8391602"
DIGEST = "e9e0aba0a1f2bf424be28aa62156704a4a46ddeecdf173bbdea58f93533d5fdb"      # of the sorted list of file hashes
TABLETOP_DIGEST = "f984f500a67989c586707db24a2c418613ba80e57f10a476759de3fa69d348b7"


def files(suites=LIBERO_PRO):
    return sorted(f"{kind}_files/{suite}/{stem}.{end}" for suite in suites for stem in PRO_FILES[suite.split("_")[1]]
                  for kind, end in (("bddl", "bddl"), ("init", "pruned_init")))


def digest(folder, suites=LIBERO_PRO):
    return hashlib.sha256("".join(f"{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}\n"
                                  for name in files(suites)).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    everything = files() + files(TABLETOP)
    for name in everything:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with urllib.request.urlopen(f"https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/resolve/{REVISION}/{name}") as page:
                path.write_bytes(page.read())
    if (digest(folder), digest(folder, TABLETOP)) != (DIGEST, TABLETOP_DIGEST):
        raise SystemExit("The files differ from the ones used in the published run.")
    print(f"{len(everything)} files are in place")


if __name__ == "__main__":
    main()
