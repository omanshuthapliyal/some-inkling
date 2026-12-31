"""Start llama-server processes for one model at one loop count, across the available GPUs.

Modes (chosen in configs/fleet.toml, normally written by scripts/benchmark.py):
  per_gpu  one server per GPU (CUDA_VISIBLE_DEVICES=i), each with `slots` parallel sequences. Doubles throughput
           when the model plus its KV cache fits on one 24 GB card.
  split    one server across all GPUs (--split-mode layer). More room for KV cache, so more slots, but the GPUs
           take turns, so per-slot speed is lower.
  single   one server, no CUDA_VISIBLE_DEVICES (Mac / Metal, used for the smoke test).

The loop count of an inkling2_loop model is fixed at load, so a new pass count means a restart.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import tomllib
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .paths import CONFIGS, LOOPED, MAX_PASSES, RESULTS, model_path


@dataclass
class Endpoint:
    url: str          # http://127.0.0.1:PORT/v1
    slots: int
    label: str


@dataclass
class FleetSpec:
    mode: str = "per_gpu"
    gpus: list[int] = field(default_factory=lambda: [0, 1])
    slots: int = 4
    ctx_per_slot: int = 18432
    cache_type: str = "f16"           # f16 | q8_0 (q8_0 halves KV memory; needs flash attention)
    flash_attn: str = "auto"          # on | off | auto
    base_port: int = 8100
    extra_args: list[str] = field(default_factory=list)


def llama_server_exe() -> str:
    exe = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server")
    if not exe:
        for cand in [Path.home() / "llama.cpp/build/bin/llama-server", Path("/opt/llama.cpp/build/bin/llama-server")]:
            if cand.exists():
                exe = str(cand)
    if not exe:
        raise RuntimeError("llama-server not found. Build it (scripts/build_llama_cpp.sh) and put it on PATH, "
                           "or set LLAMA_SERVER=/path/to/llama-server.")
    return exe


def load_fleet_spec(model: str, overrides: dict | None = None) -> FleetSpec:
    """Read configs/fleet.toml: a [default] table plus optional per-model tables ([varloop], [qwen38], ...)."""
    path = Path(os.environ.get("SIE_FLEET", CONFIGS / "fleet.toml"))
    cfg = tomllib.loads(path.read_text()) if path.exists() else {}
    merged = {**cfg.get("default", {}), **cfg.get(model, {}), **(overrides or {})}
    return FleetSpec(**merged)


def _healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _port_free(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


class Fleet:
    """Context manager: with Fleet("varloop", passes=3) as eps: ... (eps is a list of Endpoint)."""

    def __init__(self, model: str, passes: int | None = None, spec: FleetSpec | None = None, **overrides):
        self.model, self.passes = model, passes
        self.spec = spec or load_fleet_spec(model, overrides)
        self.procs: list[subprocess.Popen] = []
        self.endpoints: list[Endpoint] = []

    def _cmd(self, port: int, slots: int) -> list[str]:
        s = self.spec
        path = model_path(self.model)
        if not path.exists():
            raise FileNotFoundError(f"{path} (run scripts/download_models.sh)")
        cmd = [llama_server_exe(), "-m", str(path), "--host", "127.0.0.1", "--port", str(port),
               "--ctx-size", str(slots * s.ctx_per_slot), "--parallel", str(slots), "-ngl", "999",
               "--jinja", "--reasoning-format", "deepseek", "--no-webui", "-fa", s.flash_attn]
        if s.cache_type != "f16":
            cmd += ["-ctk", s.cache_type, "-ctv", s.cache_type]
        if self.model in LOOPED and self.passes is not None:
            if not 1 <= self.passes <= MAX_PASSES:
                raise ValueError(f"passes must be 1..{MAX_PASSES}, got {self.passes}")
            cmd += ["--override-kv", f"inkling2_loop.loop.count=int:{self.passes}"]
        return cmd + list(s.extra_args)

    def start(self, timeout: float = 900) -> list[Endpoint]:
        s = self.spec
        if s.mode == "per_gpu":
            groups = [[g] for g in s.gpus]
        elif s.mode == "split":
            groups = [list(s.gpus)]
        elif s.mode == "single":
            groups = [None]
        else:
            raise ValueError(s.mode)
        logs = RESULTS / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        for i, g in enumerate(groups):
            port = s.base_port + i
            if not _port_free(port):
                raise RuntimeError(f"port {port} busy: a llama-server is probably still running. "
                                   f"Run `python scripts/stop_servers.py` and retry.")
            cmd = self._cmd(port, s.slots)
            env = dict(os.environ)
            if g is not None:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, g))
            if s.mode == "split":
                cmd += ["--split-mode", "layer"]
            log = logs / f"{self.model}_p{self.passes}_port{port}.log"
            self.procs.append(subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env))
            self.endpoints.append(Endpoint(f"http://127.0.0.1:{port}/v1", s.slots,
                                           f"{self.model}/p{self.passes}/gpu{g if g is not None else '-'}"))
        t0 = time.time()
        while time.time() - t0 < timeout:
            for p, ep in zip(self.procs, self.endpoints):
                if p.poll() is not None:
                    self.stop()
                    raise RuntimeError(f"llama-server for {ep.label} exited at startup. "
                                       f"See results/logs/ (often: out of GPU memory, lower slots or ctx_per_slot, "
                                       f"or set cache_type = 'q8_0' in configs/fleet.toml).")
            if all(_healthy(int(ep.url.split(":")[2].split("/")[0])) for ep in self.endpoints):
                print(f"[fleet] {self.model} passes={self.passes} up: "
                      f"{len(self.endpoints)} server(s) x {s.slots} slots ({time.time() - t0:.0f}s)", flush=True)
                return self.endpoints
            time.sleep(2)
        self.stop()
        raise TimeoutError("servers not healthy in time; see results/logs/")

    def stop(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
        self.procs, self.endpoints = [], []

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
