"""Keep complete recent tool exchanges within the served multimodal context."""

from __future__ import annotations

import json
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

HTTP = build_opener(ProxyHandler({}))


def fit_context(messages, count, limit: int):
    """Keep the system/task messages and remove old assistant/tool exchanges as units."""
    boundaries = [2, *(i for i, message in enumerate(messages[3:], 3) if message["role"] == "assistant")]
    for start in boundaries:
        candidate = messages if start == 2 else [*messages[:2], *messages[start:]]
        tokens = count(candidate)
        if tokens <= limit:
            return candidate, tokens, start - 2
    raise ValueError("system, task and most recent tool exchange exceed the planner context limit")


def bounded_ask(ask, api_base, context_tokens: int, record, messages, tools, *, model, output_tokens, deadline, stop):
    url = api_base.rstrip("/").removesuffix("/v1") + "/tokenize"
    limit = context_tokens - output_tokens

    def count(candidate):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("planner deadline reached during tokenization")
        data = {"model": model, "messages": candidate, "tools": tools, "add_generation_prompt": True}
        request = Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
        try:
            with HTTP.open(request, timeout=min(20., remaining)) as response:
                result = json.load(response)
        except HTTPError as exc:
            if exc.code == 400 and b"context length" in exc.read().lower():
                return float("inf")
            raise
        if result["max_model_len"] != context_tokens:
            raise ValueError("planner context disagrees with the declared context limit")
        return result["count"]

    candidate, tokens, omitted = fit_context(messages, count, limit)
    if omitted:
        record({"kind": "context_window", "prompt_tokens": tokens, "omitted_messages": omitted})
    return ask(candidate, tools, deadline=deadline, stop=stop)
