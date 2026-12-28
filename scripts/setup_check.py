"""Check that this machine is ready: GPUs, llama-server (CUDA), model files, datasets, disk. Prints PASS/FAIL lines."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scaled.paths import DATA_DIR, MODEL_FILES, RESULTS, model_path  # noqa: E402

ok = True


def report(passed: bool, what: str, detail: str = ""):
    global ok
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  {what}{('  ' + detail) if detail else ''}")


report(sys.version_info >= (3, 12), "python >= 3.12", sys.version.split()[0])

smi = shutil.which("nvidia-smi")
if smi:
    out = subprocess.run([smi, "--query-gpu=index,name,memory.total,memory.used,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    gpus = [line for line in out.splitlines() if line.strip()]
    report(len(gpus) >= 1, f"{len(gpus)} NVIDIA GPU(s)", "; ".join(gpus))
    busy = [g for g in gpus if int(g.split(",")[3].strip().split()[0]) > 2000]
    report(not busy, "GPUs idle (< 2 GB used)", "; ".join(busy) if busy else "")
else:
    report(False, "nvidia-smi found", "no NVIDIA driver? (fine only for the Mac smoke test)")

try:
    from scaled.servers import llama_server_exe
    exe = llama_server_exe()
    ver = subprocess.run([exe, "--version"], capture_output=True, text=True)
    txt = (ver.stdout + ver.stderr).strip().replace("\n", " | ")
    report(True, "llama-server", f"{exe}: {txt[:300]}")
    report("12977" in txt or "1579b025" in txt, "llama.cpp build 12977 (same as the Mac study)",
           "" if ("12977" in txt) else "different build: results may differ slightly; record it")
except Exception as e:  # noqa: BLE001
    report(False, "llama-server", str(e))

for name in MODEL_FILES:
    p = model_path(name)
    need = name in ("varloop", "qwen38", "gemma4")
    if p.exists():
        report(p.stat().st_size > 10e9, f"model {name}", f"{p.stat().st_size / 1e9:.1f} GB")
    elif need:
        report(False, f"model {name}", f"missing {p} (bash scripts/download_models.sh {name})")
    else:
        print(f"skip  model {name} (optional, not downloaded)")

g = DATA_DIR / "gpqa" / "gpqa_diamond.csv"
report(g.exists(), "GPQA Diamond", str(g) if g.exists() else "missing (bash scripts/download_data.sh)")
for f in ("mmlu_pro_mini_w_keyword.csv", "gpqa_w_keyword.csv"):
    p = DATA_DIR / "cotcontrol" / f
    report(p.exists(), f"CoT-Control {f}")
if g.exists():
    from scaled.tasks import load_cotcontrol, load_gpqa
    report(len(load_gpqa()) == 198, "GPQA loads 198 questions")
    report(len(load_cotcontrol("mmlu_pro_mini")) == 289, "MMLU-Pro mini loads 289 keyword items")

RESULTS.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(RESULTS).free / 1e9
report(free > 20, "free disk for results > 20 GB", f"{free:.0f} GB")
print("\nALL GOOD" if ok else "\nFIX THE FAIL LINES ABOVE")
sys.exit(0 if ok else 1)
