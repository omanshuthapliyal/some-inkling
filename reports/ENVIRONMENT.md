# Environment
- Host: Ubuntu, kernel 6.8.0-155-generic, 2 x RTX 4090 (24 GB), driver 580.196.07
- llama.cpp: tag b12977, commit 1579b0254 (as in the Mac study), CUDA 12.6.85, gcc 13.3.0
- Repo commit: c9bc238, plus benchmark-written configs/fleet.toml and scripts/dashboard.sh
- Fleet: varloop per_gpu x 8 slots, qwen38 per_gpu x 8, gemma4 split x 16; q8_0 KV cache, 18432 context per slot
- models/ and results/ are symlinks to a USB SSD (/media/omanshu/SanDisk4T/some-inkling)
- Benchmark: no other GPU compute jobs seen during the run. Long runs started 2026-12-28 17:03:54
