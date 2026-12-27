import json
import os
import re

import httpx

from .observability import generation, traced


@traced("qwen", "generation")
def complete(msgs, functions=None, model=None, *, choices=None, usage=None, max_tokens=300, timeout=60):
    name = model or os.getenv("LLM_MODEL", "stockpilot")
    payload = {
        "model": name,
        "messages": msgs,
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if choices:
        payload["structured_outputs"] = {"choice": choices}
    if functions:
        payload.update(tools=functions, tool_choice="auto", parallel_tool_calls=False)
    url = os.environ["LLM_URL"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": "Bearer " + os.getenv("LLM_API_KEY", "local")}
    with httpx.Client(trust_env=False, timeout=timeout) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
    result = response.json()
    generation(name, result.get("usage", {}))
    if usage is not None:
        for key in ("prompt_tokens", "completion_tokens"):
            usage[key] = usage.get(key, 0) + result.get("usage", {}).get(key, 0)
    reply = result["choices"][0]["message"]
    if functions:
        calls = reply.get("tool_calls") or []
        if len(calls) != 1:
            raise ValueError("需要恰好一个工具调用")
        call = calls[0]["function"]
        return {"route": call["name"], **json.loads(call["arguments"])}
    if not isinstance(reply.get("content"), str):
        raise TypeError("模型没有返回文本")
    return re.sub(r"^```(?:sql|postgresql)?\s*|\s*```$", "", reply["content"].strip(), flags=re.IGNORECASE)
