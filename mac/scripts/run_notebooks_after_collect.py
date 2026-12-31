"""Wait for scripts/collect.py to finish, then execute notebooks 02 and 03 in place (outputs saved).

Writes each notebook's state to results/pipeline_status.json and prints one line per event.
"""
import json
import subprocess
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "results" / "pipeline_status.json"
NOTEBOOKS = ["02_cot_compression_legibility", "03_legible_vs_monitorable"]


def set_status(name, text):
    s = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    s[name] = text
    STATUS.write_text(json.dumps(s, indent=1))
    print(f"{time.strftime('%H:%M')} {name}: {text}", flush=True)


def collecting():
    return subprocess.run(["pgrep", "-f", "scripts/collect.py"], capture_output=True).returncode == 0


for nb in NOTEBOOKS:
    set_status(nb, "waiting for collection")
while collecting():
    time.sleep(30)
print(f"{time.strftime('%H:%M')} collection finished", flush=True)

for name in NOTEBOOKS:
    path = ROOT / "notebooks" / f"{name}.ipynb"
    nb = nbformat.read(path, 4)
    set_status(name, f"running (started {time.strftime('%H:%M')})")
    t0 = time.time()
    try:
        NotebookClient(nb, timeout=7200, kernel_name="inkling2",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        set_status(name, f"DONE in {(time.time() - t0) / 60:.0f} min")
    except CellExecutionError as e:
        set_status(name, f"FAILED after {(time.time() - t0) / 60:.0f} min: {str(e).splitlines()[-1][:120]}")
    finally:
        nbformat.write(nb, path)   # save outputs either way, so the failing cell is visible
subprocess.run(["pkill", "-f", "llama-server.*--port 80"])
print(f"{time.strftime('%H:%M')} all done", flush=True)
