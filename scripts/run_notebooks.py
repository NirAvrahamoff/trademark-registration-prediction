"""Execute every notebook in notebooks/ in order, saving the outputs in place.

    python scripts/run_notebooks.py            # all notebooks
    python scripts/run_notebooks.py 04 05      # only notebooks whose name starts with these prefixes

Stops at the first notebook that raises an error. Run scripts/run_pipeline.py first (or let
notebook 04 trigger the cached pipeline steps itself).
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"

if __name__ == "__main__":
    prefixes = sys.argv[1:]
    for path in sorted(NOTEBOOKS.glob("[0-9][0-9]_*.ipynb")):
        if prefixes and not path.name.startswith(tuple(prefixes)):
            continue
        start = time.time()
        print(f"running {path.name} ...", flush=True)
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOKS)}}).execute()
        nbformat.write(nb, path)
        print(f"  done in {(time.time() - start) / 60:.1f} min", flush=True)
