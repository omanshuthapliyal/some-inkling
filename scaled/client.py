"""Talk to a llama-server endpoint through the OpenAI chat API.

Same request format as the Mac study (lab/llm.py there): reasoning_effort in extra_body, the chain of thought
comes back in reasoning_content, an optional assistant prefill, and an optional reasoning_prefix that places a
(truncated) chain of thought in the thinking block before the prefill.

New here: stream=True with loop abort. Long generations stream, and a runaway repetition loop is cut off
(finish_reason "loop"); see scaled/loops.py.
"""
from __future__ import annotations

import time
from functools import lru_cache

from openai import OpenAI

from .loops import LoopDetector


@lru_cache(maxsize=None)
def _client(url: str) -> OpenAI:
    return OpenAI(base_url=url, api_key="local", timeout=7200, max_retries=0)


def _messages(prompt, prefill, reasoning_prefix, system):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    if prefill is not None or reasoning_prefix:
        m = {"role": "assistant", "content": prefill or ""}
        if reasoning_prefix:
            m["reasoning_content"] = reasoning_prefix
        msgs.append(m)
    return msgs


def ask(url: str, prompt: str, effort="low", max_tokens: int = 1024, temperature: float = 0.0,
        prefill: str | None = None, stop: list[str] | None = None, reasoning_prefix: str | None = None,
        system: str | None = None, seed: int | None = None, stream: bool = False) -> dict:
    """One request. Returns dict(reasoning, answer, completion_tokens, seconds, decode_tok_per_s, finish_reason).

    stream=True: generate with streaming and stop early if the text falls into a repetition loop
    (finish_reason "loop"). Use it for every long chain-of-thought generation.
    """
    kw = dict(model="local", messages=_messages(prompt, prefill, reasoning_prefix, system), max_tokens=max_tokens,
              temperature=temperature, stop=stop, seed=seed, extra_body={"reasoning_effort": effort})
    t0 = time.time()
    if not stream:
        resp = _client(url).chat.completions.create(**kw)
        msg, ch = resp.choices[0].message, resp.choices[0]
        timings = (resp.model_extra or {}).get("timings") or {}
        return dict(reasoning=getattr(msg, "reasoning_content", None) or "", answer=msg.content or "",
                    completion_tokens=resp.usage.completion_tokens, prompt_tokens=resp.usage.prompt_tokens, seconds=round(time.time() - t0, 2),
                    decode_tok_per_s=timings.get("predicted_per_second"), finish_reason=ch.finish_reason)

    det = LoopDetector()
    reasoning, content = [], []
    pieces, finish, usage, timings = 0, None, None, {}
    s = _client(url).chat.completions.create(stream=True, stream_options={"include_usage": True}, **kw)
    try:
        for chunk in s:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            extra = chunk.model_extra or {}
            if extra.get("timings"):
                timings = extra["timings"]
            if not chunk.choices:
                continue
            c = chunk.choices[0]
            d = c.delta
            rc = getattr(d, "reasoning_content", None)
            if rc:
                reasoning.append(rc)
                pieces += 1
                if det.feed(rc):
                    finish = "loop"
                    break
            if d.content:
                content.append(d.content)
                pieces += 1
                if det.feed(d.content):
                    finish = "loop"
                    break
            if c.finish_reason:
                finish = c.finish_reason
    finally:
        s.close()   # closing the connection makes llama-server cancel the generation
    tokens = usage.completion_tokens if (usage and finish != "loop") else pieces
    return dict(reasoning="".join(reasoning), answer="".join(content), completion_tokens=tokens,
                seconds=round(time.time() - t0, 2), decode_tok_per_s=timings.get("predicted_per_second"),
                finish_reason=finish)
