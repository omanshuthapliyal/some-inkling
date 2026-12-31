"""Start and stop a local llama.cpp server for a looped model at a chosen pass count.

The loop count of inkling2_loop models is fixed when the model loads, so changing
passes means restarting the server. This module only does that plumbing; talking
to the model is left to the notebooks.
"""
from __future__ import annotations

import atexit
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "varloop": ROOT / "models/varloop/TML-d24-varloop-research-IQ4_NL.gguf",       # looped, passes 1-6
    "inkling2mini": ROOT / "models/inkling2mini/Inkling-2-Mini-IQ4_NL.gguf",        # looped, fixed 3 passes
    "qwen38": ROOT / "models/qwen38/Qwen3.8-27B-UD-Q4_K_M.gguf",                    # dense, not looped
    "gemma4": ROOT / "models/gemma4/gemma-4-31B_q4_0-it.gguf",                      # dense, not looped
}
LOOPED = {"varloop"}  # models whose pass count can be overridden
MAX_PASSES = 6        # llama.cpp limit for inkling2_loop: 7+ crashes the server at load (GGML_ASSERT)
LOG_DIR = ROOT / "results/logs"


class LoopServer:
    """A llama-server process serving one model at one pass count.

    Usage:
        with LoopServer("varloop", passes=1) as srv:
            print(srv.base_url)   # http://127.0.0.1:8080/v1
    """

    def __init__(self, model: str = "varloop", passes: int | None = 3, port: int = 8080,
                 ctx_size: int = 32768, extra_args: tuple[str, ...] = ()):
        self.model, self.passes, self.port = model, passes, port
        self.ctx_size, self.extra_args = ctx_size, extra_args
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self, timeout: float = 300) -> "LoopServer":
        exe = shutil.which("llama-server")
        if exe is None:
            raise RuntimeError("llama-server not found; install with `brew install llama.cpp`")
        path = MODELS.get(self.model, Path(self.model))
        if not Path(path).exists():
            raise FileNotFoundError(path)
        if _port_in_use(self.port):
            raise RuntimeError(f"port {self.port} is already in use, probably by another llama-server "
                               "(another notebook or script). Stop it first (server.stop_all() in that "
                               "notebook) or use a different port.")
        cmd = [exe, "-m", str(path), "--port", str(self.port), "--ctx-size", str(self.ctx_size),
               "-ngl", "99", "--jinja", "--reasoning-format", "deepseek", "--no-webui"]
        if self.passes is not None and self.model in LOOPED:
            if not 1 <= self.passes <= MAX_PASSES:
                raise ValueError(f"passes must be between 1 and {MAX_PASSES} for {self.model}; got {self.passes}. "
                                 "llama.cpp crashes at load above 6 (and the model was trained with 1 to 5).")
            cmd += ["--override-kv", f"inkling2_loop.loop.count=int:{self.passes}"]
        cmd += list(self.extra_args)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = LOG_DIR / f"{self.model}_p{self.passes}_port{self.port}.log"
        self.proc = subprocess.Popen(cmd, stdout=open(self.log_path, "w"), stderr=subprocess.STDOUT)
        atexit.register(self.stop)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited; see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200 and self.proc.poll() is None:
                        return self
            except Exception:
                time.sleep(1)
        self.stop()
        raise TimeoutError(f"server not healthy after {timeout}s; see {self.log_path}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


_current: LoopServer | None = None
PORT = 8080  # default port for use_passes / use_model; lab.llm talks to the same port


def _port_in_use(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def use_model(model: str, passes: int | None = None, **kw) -> LoopServer:
    """Like use_passes, for any model in MODELS. passes only applies to looped models."""
    return use_passes(passes, model=model, **kw)


def use_passes(passes: int | None, model: str = "varloop", **kw) -> LoopServer:
    """Make sure exactly one server is running, with the requested pass count.

    Restarts the server only if the pass count or model changed. Returns it.
    """
    global _current
    if _current and _current.proc and _current.passes == passes and _current.model == model:
        return _current
    if _current:
        _current.stop()
    if "port" not in kw:
        # reuse our previous port if we had one, else the first free port from PORT upward,
        # so several notebooks or scripts can each run their own server without colliding
        prev = _current.port if _current else None
        kw["port"] = prev if prev and not _port_in_use(prev) else next(
            p for p in range(PORT, PORT + 20) if not _port_in_use(p))
    _current = LoopServer(model, passes=passes, **kw).start()
    return _current


def stop_all() -> None:
    global _current
    if _current:
        _current.stop()
    _current = None


def list_servers() -> list[dict]:
    """Every llama-server running on this machine: pid, port, model file."""
    import re as _re
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    servers = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if "llama-server" in cmd.split(" ")[0]:
            port = _re.search(r"--port (\d+)", cmd)
            model = _re.search(r"-m (\S+)", cmd)
            servers.append(dict(pid=int(pid), port=int(port.group(1)) if port else None,
                                model=Path(model.group(1)).name if model else "?"))
    return servers


def kill_port(port: int) -> None:
    """Force-stop whatever llama-server listens on `port`, even one this kernel did not start
    (for example one left over from before a kernel restart). Frees its memory."""
    import os
    import signal
    for s in list_servers():
        if s["port"] == port:
            os.kill(s["pid"], signal.SIGKILL)
            print(f"killed llama-server pid {s['pid']} on port {port} ({s['model']})")
            return
    print(f"no llama-server on port {port}")
