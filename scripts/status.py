"""Where are the runs? Prints the live phase (results/status.json) and row counts of every raw file."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scaled.paths import RESULTS  # noqa: E402

st = RESULTS / "status.json"
if st.exists():
    print("live phase:", json.dumps(json.loads(st.read_text())))
for f in sorted(RESULTS.glob("*/raw/*.jsonl")):
    n = sum(1 for line in f.open() if line.strip())
    print(f"{n:7d}  {f.relative_to(RESULTS)}")
err = RESULTS / "logs" / "errors.jsonl"
if err.exists():
    print(f"errors logged: {sum(1 for _ in err.open())} (results/logs/errors.jsonl)")
