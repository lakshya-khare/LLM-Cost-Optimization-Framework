import time
from typing import Any

import httpx

from app.metrics import estimate_tokens


class LLMClientError(RuntimeError):
    """Raised when an upstream LLM API call fails."""


def compute_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> float:
    """Compute exact USD cost from token counts and per-1M token pricing."""
    cost = (
        prompt_tokens * float(input_price_per_1m)
        + completion_tokens * float(output_price_per_1m)
    ) / 1_000_000.0
    return round(cost, 8)


def call_chat_completion(
    model_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 512,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat completions endpoint and return text + telemetry."""
    base_url = model_cfg["base_url"].rstrip("/")
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {model_cfg['api_key']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_cfg["model_id"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
    except httpx.RequestError as exc:
        raise LLMClientError(f"Network error contacting {base_url}: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if resp.status_code >= 400:
        detail = resp.text[:300]
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and "error" in err_json:
                err_obj = err_json["error"]
                detail = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
        except Exception:
            pass
        raise LLMClientError(f"API error ({resp.status_code}): {detail}")

    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise LLMClientError("API returned no choices.")

    content = choices[0].get("message", {}).get("content", "")
    if content is None:
        content = ""
    content = content.strip()

    usage = data.get("usage") or {}
    prompt_tokens = int(
        usage.get("prompt_tokens")
        or sum(estimate_tokens(m.get("content", "")) for m in messages)
    )
    completion_tokens = int(
        usage.get("completion_tokens") or estimate_tokens(content)
    )
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

    cost_usd = compute_cost_usd(
        prompt_tokens,
        completion_tokens,
        model_cfg.get("input_price_per_1m", 0.0),
        model_cfg.get("output_price_per_1m", 0.0),
    )
    tokens_per_sec = (
        round(completion_tokens / (latency_ms / 1000.0), 2)
        if latency_ms > 0 and completion_tokens > 0
        else 0.0
    )

    return {
        "answer": content,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
        "latency_ms": latency_ms,
        "tokens_per_sec": tokens_per_sec,
        "model_id": model_cfg["model_id"],
        "model_name": model_cfg["name"],
    }


def test_connection(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """Send a minimal ping to verify API credentials, endpoint, and latency."""
    result = call_chat_completion(
        model_cfg=model_cfg,
        messages=[{"role": "user", "content": "Reply with OK."}],
        temperature=0.0,
        max_tokens=8,
        timeout=20.0,
    )
    return {
        "ok": True,
        "model_name": model_cfg["name"],
        "model_id": model_cfg["model_id"],
        "latency_ms": result["latency_ms"],
        "reply": result["answer"],
    }
