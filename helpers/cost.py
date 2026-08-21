"""Optional LiteLLM cost lookup without a transport-plugin dependency."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def estimate_cost_usd(model: str, usage: Mapping[str, Any]) -> float:
    try:
        from litellm import completion_cost

        return float(
            completion_cost(
                model=model,
                prompt_tokens=_int(usage.get("prompt_tokens")),
                completion_tokens=_int(usage.get("completion_tokens")),
            )
            or 0.0
        )
    except Exception:
        return 0.0


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
