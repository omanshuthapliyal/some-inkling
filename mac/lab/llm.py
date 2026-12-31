"""Talk to the local llama.cpp server through the OpenAI chat API.

This is plumbing: the notebooks explain what it does, they don't ask you to write it.
"""
from __future__ import annotations

import time

from openai import OpenAI

_clients: dict[int, OpenAI] = {}


def _port() -> int:
    from . import server
    return server._current.port if server._current else server.PORT


def _client() -> OpenAI:
    port = _port()
    if port not in _clients:
        _clients[port] = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="local",
                                timeout=10800, max_retries=0)  # long CoTs can take over 10 minutes
    return _clients[port]


def ask(prompt: str, effort: str | float = "high", max_tokens: int = 1024, temperature: float = 0.0,
        prefill: str | None = None, stop: list[str] | None = None,
        reasoning_prefix: str | None = None, system: str | None = None, n: int = 1, seed: int | None = None) -> dict:
    """Send one user message; return the chain of thought and the answer separately.

    effort   -> the model's reasoning_effort ("none", "minimal", "low", "medium", "high", "xhigh", "max" or 0.0-0.99)
    prefill  -> if given, added as the start of the assistant's reply, so the model continues from it
    reasoning_prefix -> with prefill: a (possibly truncated) chain of thought placed in the assistant's
                thinking block before the prefill, so the model answers as if it had thought exactly that
    system   -> optional system message
    n, seed  -> sample n completions (use temperature > 0); with n > 1 the return value is a list of dicts
    Returns dict(reasoning, answer, completion_tokens, seconds, decode_tok_per_s, finish_reason).
    decode_tok_per_s comes from the server's own timer and excludes reading the prompt.
    """
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    if prefill is not None or reasoning_prefix:
        msg = {"role": "assistant", "content": prefill or ""}
        if reasoning_prefix:
            msg["reasoning_content"] = reasoning_prefix
        messages.append(msg)
    t0 = time.time()
    resp = _client().chat.completions.create(model="local", messages=messages, max_tokens=max_tokens,
                                           temperature=temperature, stop=stop,
                                           n=n, seed=seed, extra_body={"reasoning_effort": effort})
    timings = (resp.model_extra or {}).get("timings") or {}
    out = []
    for choice in resp.choices:
        msg = choice.message
        out.append(dict(reasoning=getattr(msg, "reasoning_content", None) or "",
                        answer=msg.content or "",
                        completion_tokens=resp.usage.completion_tokens // max(n, 1),
                        seconds=time.time() - t0,
                        decode_tok_per_s=timings.get("predicted_per_second"),
                        finish_reason=choice.finish_reason))  # "length" means it hit max_tokens
    return out[0] if n == 1 else out


def count_tokens(text: str) -> int:
    """Number of tokens in text, using the tokenizer of the model currently served.

    Token counts are only comparable between models that share a tokenizer
    (the two Inkling models do; Qwen and Gemma don't). Use words across families.
    """
    import json
    import urllib.request

    req = urllib.request.Request(f"http://127.0.0.1:{_port()}/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return len(json.load(r)["tokens"])
