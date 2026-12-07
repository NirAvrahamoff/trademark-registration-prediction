"""Run every step of the project: clean -> label lag -> features -> tuning -> final models.

    python scripts/run_pipeline.py          # reuse cached steps
    python scripts/run_pipeline.py --force  # recompute everything

Results go to outputs/ (metrics, parameters) and data/processed/ (features, predictions).
The notebooks read the same cached files and add the analysis and figures.
"""
import argparse

from tmpred import pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="recompute every cached step")
    pipeline.run_all(force=parser.parse_args().force)
