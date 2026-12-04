"""CLI.  `python -m mm.cli demo`  -> end-to-end run on sample data (< 1 min).
         `python -m mm.cli bench --seeds 30` -> full benchmark."""
from __future__ import annotations

import argparse
import sys

from . import bench


def main() -> None:
    ap = argparse.ArgumentParser(prog="mm")
    ap.add_argument("cmd", choices=["demo", "bench"])
    a, rest = ap.parse_known_args()
    if a.cmd == "demo":
        print("== Yubi MM demo: 3 strategies, 4 scenarios, 10 unseen seeds, then head-to-head ==\n")
        bench.main(["--seeds", "10", "--steps", "2500", "--out", "results"] + rest)
    else:
        bench.main(rest)


if __name__ == "__main__":
    sys.exit(main())
