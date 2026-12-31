"""Execute notebooks top to bottom in place, one after another, saving outputs.

    uv run python scripts/run_notebook.py 01_looped_transformers [03_legible_vs_monitorable ...]

Progress goes to results/pipeline_status.json (shown by scripts/progress.py).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "results" / "pipeline_status.json"


def set_status(name, text):
    s = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    s[name] = text
    STATUS.write_text(json.dumps(s, indent=1))
    print(f"{time.strftime('%H:%M')} {name}: {text}", flush=True)


ok = True
for name in sys.argv[1:]:
    path = ROOT / "notebooks" / f"{name}.ipynb"
    nb = nbformat.read(path, 4)
    set_status(name, f"running (started {time.strftime('%H:%M')})")
    t0 = time.time()
    try:
        NotebookClient(nb, timeout=10800, kernel_name="inkling2",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        set_status(name, f"DONE in {(time.time() - t0) / 60:.0f} min")
    except CellExecutionError as e:
        ok = False
        set_status(name, f"FAILED after {(time.time() - t0) / 60:.0f} min: {str(e).strip().splitlines()[-1][:150]}")
    finally:
        nbformat.write(nb, path)
subprocess.run(["pkill", "-f", "llama-server.*--port 80"])
sys.exit(0 if ok else 1)
