"""Run many independent requests across all endpoints, resumably.

Every result is one JSON line in a .jsonl file, keyed by a tuple of fields. Rerunning the same command skips
keys already saved, so a crash, reboot or Ctrl-C loses at most the requests in flight.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .paths import RESULTS


class Store:
    def __init__(self, path: Path, key: tuple[str, ...]):
        self.path, self.key = Path(path), key
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:   # a line cut off by a crash; it will be redone
                    pass
        return out

    def keyof(self, row: dict) -> tuple:
        return tuple(row[k] for k in self.key)

    def done(self) -> set:
        return {self.keyof(r) for r in self.rows()}

    def append(self, row: dict) -> None:
        with self.lock, open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


def _status(name: str, done: int, total: int, t0: float, tokens: int) -> None:
    el = time.time() - t0
    rate = done / el if el else 0
    eta = (total - done) / rate if rate else float("nan")
    s = dict(phase=name, done=done, total=total, elapsed_min=round(el / 60, 1),
             eta_min=round(eta / 60, 1) if rate else None, tok_per_s=round(tokens / el, 1) if el else None,
             updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    (RESULTS / "status.json").write_text(json.dumps(s, indent=1))
    print(f"[{name}] {done}/{total}  {el / 60:.0f} min elapsed  "
          f"eta {s['eta_min']} min  {s['tok_per_s']} tok/s", flush=True)


def run(name: str, jobs: list[dict], store: Store, work, endpoints, every_s: float = 60, retries: int = 3) -> None:
    """work(url, job) -> row dict (must contain the store's key fields). Rows are appended as they finish."""
    done = store.done()
    todo = [j for j in jobs if tuple(j[k] for k in store.key) not in done]
    print(f"[{name}] {len(jobs) - len(todo)} already done, {len(todo)} to do", flush=True)
    if not todo:
        return
    tokens_q: queue.Queue = queue.Queue()
    for ep in endpoints:
        for _ in range(ep.slots):
            tokens_q.put(ep.url)
    errors = RESULTS / "logs" / "errors.jsonl"
    errors.parent.mkdir(parents=True, exist_ok=True)

    def one(job):
        url = tokens_q.get()
        try:
            for attempt in range(retries):
                try:
                    return work(url, job)
                except Exception as e:  # noqa: BLE001
                    if attempt == retries - 1:
                        with open(errors, "a") as f:
                            f.write(json.dumps(dict(phase=name, job={k: job[k] for k in store.key},
                                                    error=repr(e), tb=traceback.format_exc()[-2000:])) + "\n")
                        return None
                    time.sleep(10 * (attempt + 1))
        finally:
            tokens_q.put(url)

    t0, last, n, tok, failed = time.time(), 0.0, 0, 0, 0
    workers = sum(ep.slots for ep in endpoints)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for fut in as_completed(futs):
            row = fut.result()
            n += 1
            if row is None:
                failed += 1
            else:
                store.append(row)
                tok += int(row.get("completion_tokens") or 0)
            if time.time() - last > every_s or n == len(todo):
                _status(name, n, len(todo), t0, tok)
                last = time.time()
    if failed:
        print(f"[{name}] {failed} jobs failed after {retries} tries; see results/logs/errors.jsonl. "
              f"Rerun the same command to retry them.", flush=True)
