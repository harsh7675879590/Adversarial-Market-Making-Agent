"""Thin wrapper: `python benchmarks/run_benchmarks.py --seeds 30` == `python -m mm.cli bench --seeds 30`."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mm.bench import main  # noqa: E402

if __name__ == "__main__":
    main()
