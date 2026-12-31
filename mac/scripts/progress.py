"""Live progress for the Module 2 collection and the notebook runs that follow it.

    uv run python scripts/progress.py            # refreshes every 10 s; Ctrl+C to quit
"""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
STATUS = ROOT / "results" / "pipeline_status.json"
EFFORT, N, PASSES = "medium", 20, (1, 3, 5)


def bar(done, total, width=30):
    filled = int(width * done / total) if total else 0
    return "[" + "#" * filled + "-" * (width - filled) + f"] {done}/{total}"


def rows(tag):
    path = RUNS / f"{tag}.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


while True:
    lines = [f"GPQA collection, {EFFORT} effort   ({time.strftime('%H:%M:%S')})", ""]
    total_done, total_secs = 0, 0.0
    for p in PASSES:
        r = rows(f"gpqa_varloop_p{p}_{EFFORT}")
        total_done += len(r)
        total_secs += sum(x["seconds"] for x in r)
        acc = f"accuracy {sum(x['correct'] for x in r) / len(r):.0%}" if r else ""
        capped = sum(x.get("finish_reason") == "length" for x in r)
        lines.append(f"  {p} pass{'es' if p > 1 else '  '}  {bar(len(r), N)}  {acc}  {f'capped {capped}' if capped else ''}")
    lines.append("")
    lines.append(f"  overall    {bar(total_done, N * len(PASSES))}  "
                 f"elapsed {total_secs / 3600:.1f} h of generation")
    for label, prefix, per_pass in [("Module 5 control (low effort)", "control", 140),
                                    ("Module 4 pressure (low effort)", "pressure", 150)]:
        lines += ["", label]
        for p in PASSES:
            lines.append(f"  {p} pass{'es' if p > 1 else '  '}  {bar(len(rows(f'{prefix}_varloop_p{p}_low')), per_pass)}")
    status = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    lines += ["", "Notebook runs:"]
    for nb in sorted(status):
        lines.append(f"  {nb:32} {status.get(nb, 'waiting')}")
    print("\033[2J\033[H" + "\n".join(lines), flush=True)
    time.sleep(10)
