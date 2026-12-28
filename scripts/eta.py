"""Time estimate for every phase, from throughput (results/benchmark.json, else priors) and token counts
(measured in results/ where a phase has started, else the Mac study's numbers).

    python scripts/eta.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scaled import config  # noqa: E402
from scaled.paths import RESULTS  # noqa: E402

N_GPU = 2
# Priors for 2 x RTX 4090 before benchmarking: aggregate decode per GPU at 1 pass with batching, and prefill.
# Looping 12 of 24 layers makes a token cost (1 + p) / 2 times a 1-pass token (matches the Mac: 25, 16, 10 tok/s).
PRIOR = dict(varloop_decode=175.0, varloop_prefill=2500.0, mon_decode=120.0, mon_prefill=1500.0)
# Mac-measured tokens per generation (after loop abort), by pass count
TOK_E1 = {"gpqa": {1: 4800, 2: 4200, 3: 3800, 4: 3300, 5: 3000}}       # medium effort
TOK_E1["mmlu_pro_mini"] = {p: v // 2 for p, v in TOK_E1["gpqa"].items()}
VALID_TOK_E1 = {"gpqa": 2800, "mmlu_pro_mini": 1400}                   # finished CoTs only
VALID_SHARE = {1: 0.55, 2: 0.8, 3: 0.9, 4: 0.9, 5: 0.9}
TOK_E2 = {1: 900, 2: 650, 3: 470, 4: 460, 5: 455}                       # low effort, incl. output reasoning
TOK_E3 = {1: 3400, 2: 3000, 3: 2600, 4: 2450, 5: 2300}                  # low effort, temperature 0.8
N_ITEMS = {"gpqa": 198, "mmlu_pro_mini": 289}


def rates():
    b = RESULTS / "benchmark.json"
    dec, pre = {}, {}
    mon = dict(decode=PRIOR["mon_decode"] * N_GPU, prefill=PRIOR["mon_prefill"] * N_GPU)
    src = "priors (run scripts/benchmark.py for measured numbers)"
    if b.exists():
        rs = [r for r in json.loads(b.read_text()) if r.get("ok")]
        best = {}
        for r in rs:
            k = (r["model"], r["passes"])
            if k not in best or r["decode_tok_per_s"] > best[k]["decode_tok_per_s"]:
                best[k] = r
        for (m, p), r in best.items():
            if m == "varloop":
                dec[p], pre[p] = r["decode_tok_per_s"], r["prefill_tok_per_s"]
        q = best.get(("qwen38", None))
        if q:
            mon = dict(decode=q["decode_tok_per_s"], prefill=q["prefill_tok_per_s"])
        src = "results/benchmark.json"
    known = sorted(dec)   # measured pass counts only
    for p in range(1, 6):
        if p not in dec:
            if len(known) >= 2:   # interpolate in cost per token, which is linear in p
                (p0, p1) = (max([k for k in known if k < p], default=known[0]), min([k for k in known if k > p], default=known[-1]))
                if p0 == p1:
                    dec[p], pre[p] = dec[p0], pre[p0]
                else:
                    w = (p - p0) / (p1 - p0)
                    dec[p] = 1 / ((1 - w) / dec[p0] + w / dec[p1])
                    pre[p] = 1 / ((1 - w) / pre[p0] + w / pre[p1])
            else:
                dec[p] = PRIOR["varloop_decode"] * N_GPU / ((1 + p) / 2)
                pre[p] = PRIOR["varloop_prefill"] * N_GPU / ((1 + p) / 2)
    return dec, pre, mon, src


def measured_tokens(path: Path, key="passes", filt=None):
    if not path.exists():
        return {}
    out = {}
    for line in path.open():
        r = json.loads(line)
        if filt and not filt(r):
            continue
        out.setdefault(r[key], []).append(r.get("completion_tokens") or 0)
    return {k: sum(v) / len(v) for k, v in out.items() if len(v) >= 20}


def main():
    dec, pre, mon, src = rates()
    print(f"throughput source: {src}")
    print("varloop aggregate decode tok/s by passes: " + ", ".join(f"{p}: {dec[p]:.0f}" for p in range(1, 6)))
    rows = []
    e1 = config.load("e1")
    m1 = measured_tokens(RESULTS / "e1/raw/cots.jsonl")
    h = 0.0
    for p in e1["passes"]:
        for d in e1["datasets"]:
            tok = m1.get(p, TOK_E1[d][p]) if d == "gpqa" else TOK_E1[d][p]
            h += N_ITEMS[d] * tok / dec[p] / 3600
    rows.append(("E1 collect", h, h))
    lo = hi = 0.0
    for p in e1["passes"]:
        for d in e1["datasets"]:
            n = N_ITEMS[d] * VALID_SHARE[p]
            calls = len(e1["fractions"]) + 4 + 1
            ct = VALID_TOK_E1[d]
            lo += n * (ct + calls * 60) / pre[p] / 3600
            hi += n * (ct * sum(e1["fractions"]) + calls * 450) / pre[p] / 3600
    for a, b in e1["cross_pairs"]:
        for d in e1["datasets"]:
            n = N_ITEMS[d] * min(VALID_SHARE[a], VALID_SHARE[b])
            lo += n * (VALID_TOK_E1[d] + 11 * 60) / pre[b] / 3600
            hi += n * (VALID_TOK_E1[d] * 5.5 + 11 * 450) / pre[b] / 3600
    rows.append(("E1 force (prefill-bound; low = prompt cache works)", lo, hi))
    n_items = sum(N_ITEMS[d] for d in e1["datasets"])
    h = sum(n_items * len(e1["nocot_shifts"]) * (450 / pre[p] + 0.02) for p in e1["passes"]) / 3600
    rows.append(("E1 nocot", h, h * 2))
    nvalid = sum(N_ITEMS[d] * VALID_SHARE[p] for p in e1["passes"] for d in e1["datasets"])
    ct = sum(VALID_TOK_E1[d] * N_ITEMS[d] for d in e1["datasets"]) / n_items
    rows.append(("E1 reader (qwen38)", nvalid * (ct + 11 * 100) / mon["prefill"] / 3600,
                 nvalid * (ct * 5.5 + 11 * 550) / mon["prefill"] / 3600))

    e2 = config.load("e2")
    m2 = measured_tokens(RESULTS / "e2/raw/control.jsonl", filt=lambda r: r["arm"] == "core")
    for arm in e2["arms"]:
        n = (arm["n_items"] or 289) if arm["dataset"] == "mmlu_pro_mini" else (arm["n_items"] or 150)
        jobs_per = 2 * len(arm["controls"]) + 1
        scale = 2.0 if arm["dataset"] == "gpqa" else 1.0
        eff = 2.5 if arm["effort"] == "medium" else 1.0
        h = sum(n * jobs_per * m2.get(p, TOK_E2[p]) * scale * eff / dec[p] for p in arm.get("passes", e2["passes"])) / 3600
        rows.append((f"E2 {arm['name']}{'' if arm['enabled'] else ' (optional, off)'}", h, h))

    e3 = config.load("e3")
    m3 = measured_tokens(RESULTS / "e3/raw/samples.jsonl")
    per_q = e3["n_nohint"] + e3["k_hint"]
    h = sum(e3["n_questions"] * per_q * m3.get(p, TOK_E3[p]) / dec[p] for p in e3["passes"]) / 3600
    rows.append(("E3 collect", h, h))
    ns = e3["n_questions"] * per_q * len(e3["passes"])
    avg_tok = sum(TOK_E3[p] for p in e3["passes"]) / len(e3["passes"])
    h = len(e3["monitors"]) * ns * ((avg_tok + 600) / mon["prefill"] + 80 / mon["decode"]) / 3600
    rows.append((f"E3 monitor ({', '.join(e3['monitors'])})", h, h * 1.5))

    print(f"\n{'phase':58s} {'hours':>14s}")
    tl = th = 0.0
    for name, lo, hi in rows:
        on = "optional, off" not in name
        tl += lo if on else 0
        th += hi if on else 0
        print(f"{name:58s} {lo:6.1f} - {hi:5.1f}")
    print(f"{'TOTAL (enabled phases), plus about 2 min per server restart':58s} {tl:6.1f} - {th:5.1f}")


if __name__ == "__main__":
    main()
