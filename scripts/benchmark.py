"""Measure throughput for candidate server layouts and write the best one to configs/fleet.toml.

    python scripts/benchmark.py                 # full benchmark, about 30 to 45 minutes
    python scripts/benchmark.py --quick         # fewer layouts, about 15 minutes
    python scripts/benchmark.py --no-write      # measure only

For each layout (mode, slots) it starts the servers, fills every slot with a request, and measures:
  decode  aggregate generated tokens per second (400-token chains of thought, low effort)
  prefill aggregate prompt tokens per second (a 3,000-word reasoning prefix, 1 generated token)
A layout that fails to start (usually out of memory) is skipped. Results: results/benchmark.json.
Then run scripts/eta.py for the time estimate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scaled.client import ask  # noqa: E402
from scaled.paths import CONFIGS, RESULTS  # noqa: E402
from scaled.servers import Fleet, FleetSpec, load_fleet_spec  # noqa: E402
from scaled.tasks import load_gpqa  # noqa: E402


def measure(eps, prompt: str, filler: str, decode_tokens: int = 400) -> dict:
    urls = [ep.url for ep in eps for _ in range(ep.slots)]
    ask(urls[0], "Say OK.", effort="none", max_tokens=4)   # warm-up

    def dec(i):
        return ask(urls[i], prompt, effort="low", max_tokens=decode_tokens, temperature=0.7, seed=i)

    def pre(i):   # distinct prefixes so the prompt cache cannot help
        return ask(urls[i], prompt, reasoning_prefix=f"[{i}] " + filler, prefill="ANSWER:", effort="none", max_tokens=1)

    out = {}
    for name, fn, field in [("decode", dec, "completion_tokens"), ("prefill", pre, "prompt_tokens")]:
        t0 = time.time()
        with ThreadPoolExecutor(len(urls)) as ex:
            rs = list(ex.map(fn, range(len(urls))))
        wall = time.time() - t0
        out[f"{name}_tok_per_s"] = round(sum(r[field] for r in rs) / wall, 1)
        if name == "decode":
            out["single_stream_tok_per_s"] = round(sum(r["decode_tok_per_s"] or 0 for r in rs) / len(rs), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--gpus", type=int, nargs="*", default=None)
    a = ap.parse_args()
    base = load_fleet_spec("varloop")
    gpus = a.gpus if a.gpus is not None else base.gpus
    it = load_gpqa(1)[0]
    filler = " ".join(["the reaction proceeds through an intermediate and we compare options"] * 300)  # ~3,000 words
    layouts = [("per_gpu", 2), ("per_gpu", 4), ("per_gpu", 8), ("split", 8), ("split", 16)]
    if a.quick:
        layouts = [("per_gpu", 4), ("split", 8)]
    plan = {"varloop": [1, 3, 5], "qwen38": [None], "gemma4": [None]}
    results = []
    for model, passes_list in plan.items():
        for mode, slots in layouts:
            for passes in passes_list:
                spec = FleetSpec(mode=mode, gpus=gpus, slots=slots, ctx_per_slot=base.ctx_per_slot,
                                 cache_type=base.cache_type, flash_attn=base.flash_attn, base_port=base.base_port)
                rec = dict(model=model, passes=passes, mode=mode, slots=slots, ctx_per_slot=spec.ctx_per_slot,
                           cache_type=spec.cache_type)
                try:
                    with Fleet(model, passes=passes, spec=spec, ) as eps:
                        rec.update(measure(eps, it["prompt"], filler))
                        rec["ok"] = True
                except Exception as e:  # noqa: BLE001
                    rec.update(ok=False, error=str(e)[:300])
                print(json.dumps(rec), flush=True)
                results.append(rec)
                if not rec["ok"]:
                    break   # a layout that does not fit at one pass count will not fit at others
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "benchmark.json").write_text(json.dumps(results, indent=1))

    # choose the best layout per model by decode throughput (varloop: at 3 passes)
    best = {}
    for model in plan:
        ok = [r for r in results if r["model"] == model and r["ok"] and r["passes"] in (3, None)]
        if ok:
            best[model] = max(ok, key=lambda r: r["decode_tok_per_s"])
    print("\nbest layouts:")
    for m, r in best.items():
        print(f"  {m}: {r['mode']} x {r['slots']} slots -> decode {r['decode_tok_per_s']} tok/s, prefill {r['prefill_tok_per_s']} tok/s")
    if best and not a.no_write:
        lines = ["# written by scripts/benchmark.py on " + time.strftime("%F %T"), "", "[default]",
                 f'mode = "{base.mode}"', f"gpus = {gpus}", f"slots = {base.slots}", f"ctx_per_slot = {base.ctx_per_slot}",
                 f'cache_type = "{base.cache_type}"', f'flash_attn = "{base.flash_attn}"', f"base_port = {base.base_port}", ""]
        for m, r in best.items():
            lines += [f"[{m}]", f'mode = "{r["mode"]}"', f"slots = {r['slots']}", ""]
        (CONFIGS / "fleet.toml").write_text("\n".join(lines))
        print("wrote configs/fleet.toml; now run: uv run python scripts/eta.py")


if __name__ == "__main__":
    main()
