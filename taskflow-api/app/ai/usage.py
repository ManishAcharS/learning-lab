"""LLM token usage, pricing configuration, and persistence helpers.

Pricing configuration
---------------------
Pricing is read from the ``TASKFLOW_LLM_PRICING`` environment variable as a
JSON object keyed by exact model name. Rates are decimal strings (or numbers)
per one million tokens:

```
{
  "gemini-3.5-flash-lite": {
    "input_price_per_million": "0.10",
    "output_price_per_million": "0.40",
    "currency": "USD"
  }
}
```

If the variable is absent, malformed, or has no entry for a call's model, no
cost is calculated and ``estimated_cost``/``currency`` are stored as NULL. If
the provider response omits token usage, token columns and cost are NULL. Cost
is never invented from local estimates.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from observability import get_logger

logger = get_logger()

LLM_PRICING_ENV_VAR = "TASKFLOW_LLM_PRICING"
DEFAULT_CURRENCY = "USD"
TOKENS_PER_MILLION = Decimal("1000000")

# Provider response field names supported for token extraction. The current
# Interactions API uses ``total_input_tokens``/``total_output_tokens``; the
# aliases keep extraction safe if a compatible response uses the older names.
_PROMPT_TOKEN_FIELDS = (
    "total_input_tokens",
    "prompt_token_count",
    "input_tokens",
)
_COMPLETION_TOKEN_FIELDS = (
    "total_output_tokens",
    "response_token_count",
    "output_tokens",
)
_TOTAL_TOKEN_FIELDS = ("total_tokens", "total_token_count")


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Per-million-token pricing for one exact model name."""

    input_price_per_million: Decimal
    output_price_per_million: Decimal
    currency: str = DEFAULT_CURRENCY


@dataclass(frozen=True, slots=True)
class LLMCallMetrics:
    """Safe metadata for one successful provider LLM call."""

    model_name: str
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


def _configured_non_negative_int(value: Any) -> int | None:
    """Return a non-negative integer, or None for missing/invalid metadata."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def _usage_field(usage: Any, field: str) -> Any:
    if isinstance(usage, Mapping):
        return usage.get(field)
    return getattr(usage, field, None)


def extract_token_usage(
    interaction: Any,
) -> tuple[int | None, int | None, int | None]:
    """Extract provider-reported prompt/completion/total tokens safely.

    Missing, non-integer, boolean, or negative values become ``None``. The
    total is summed from reported prompt/completion values only when the
    provider did not report a total itself.
    """
    usage = getattr(interaction, "usage", None)
    if usage is None and isinstance(interaction, Mapping):
        usage = interaction.get("usage")
    if usage is None:
        return None, None, None

    prompt_tokens = None
    for field in _PROMPT_TOKEN_FIELDS:
        prompt_tokens = _configured_non_negative_int(
            _usage_field(usage, field)
        )
        if prompt_tokens is not None:
            break

    completion_tokens = None
    for field in _COMPLETION_TOKEN_FIELDS:
        completion_tokens = _configured_non_negative_int(
            _usage_field(usage, field)
        )
        if completion_tokens is not None:
            break

    total_tokens = None
    for field in _TOTAL_TOKEN_FIELDS:
        total_tokens = _configured_non_negative_int(_usage_field(usage, field))
        if total_tokens is not None:
            break

    if (
        total_tokens is None
        and prompt_tokens is not None
        and completion_tokens is not None
    ):
        total_tokens = prompt_tokens + completion_tokens

    return prompt_tokens, completion_tokens, total_tokens


def _parse_rate(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        rate = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not rate.is_finite() or rate < 0:
        return None
    return rate


def load_pricing_config() -> dict[str, ModelPricing]:
    """Load model pricing from ``TASKFLOW_LLM_PRICING`` safely.

    Missing configuration returns an empty mapping. Invalid JSON or invalid
    individual entries are ignored with a safe warning; raw configuration is
    never logged.
    """
    raw = os.getenv(LLM_PRICING_ENV_VAR, "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning(
            "llm_usage.pricing_config_invalid reason=invalid_json",
            extra={"usage_pricing_outcome": "invalid_json"},
        )
        return {}
    if not isinstance(parsed, dict):
        logger.warning(
            "llm_usage.pricing_config_invalid reason=not_an_object",
            extra={"usage_pricing_outcome": "not_an_object"},
        )
        return {}

    pricing: dict[str, ModelPricing] = {}
    for model_name, entry in parsed.items():
        if not isinstance(model_name, str) or not model_name.strip():
            continue
        if not isinstance(entry, Mapping):
            logger.warning(
                "llm_usage.pricing_config_invalid reason=invalid_entry",
                extra={"usage_pricing_outcome": "invalid_entry"},
            )
            continue
        input_rate = _parse_rate(entry.get("input_price_per_million"))
        output_rate = _parse_rate(entry.get("output_price_per_million"))
        currency = entry.get("currency", DEFAULT_CURRENCY)
        if (
            input_rate is None
            or output_rate is None
            or not isinstance(currency, str)
            or not currency.strip()
            or len(currency.strip()) > 16
        ):
            logger.warning(
                "llm_usage.pricing_config_invalid reason=invalid_entry",
                extra={"usage_pricing_outcome": "invalid_entry"},
            )
            continue
        pricing[model_name.strip()] = ModelPricing(
            input_price_per_million=input_rate,
            output_price_per_million=output_rate,
            currency=currency.strip(),
        )
    return pricing


def estimate_cost(
    prompt_tokens: int | None,
    completion_tokens: int | None,
    *,
    input_price_per_million: Decimal | str | int | float,
    output_price_per_million: Decimal | str | int | float,
) -> Decimal | None:
    """Compute estimated cost using per-million prompt/completion rates.

    Returns ``None`` when either token count or rate is unavailable/invalid.
    """
    prompt = _configured_non_negative_int(prompt_tokens)
    completion = _configured_non_negative_int(completion_tokens)
    input_rate = _parse_rate(input_price_per_million)
    output_rate = _parse_rate(output_price_per_million)
    if (
        prompt is None
        or completion is None
        or input_rate is None
        or output_rate is None
    ):
        return None
    return (
        Decimal(prompt) * input_rate
        + Decimal(completion) * output_rate
    ) / TOKENS_PER_MILLION


def record_llm_call(
    db: Any,
    *,
    user_id: int,
    metrics: LLMCallMetrics,
    pricing: dict[str, ModelPricing] | None = None,
) -> Any:
    """Persist one successful LLM call row in the caller's session.

    The caller owns failure handling so tracking errors cannot break the
    business response. Pricing is loaded from configuration when not supplied.
    """
    # Imported lazily so the metrics/calculation helpers stay usable without
    # requiring the ORM package during simple unit tests.
    from app.models.llm_call import LlmCall

    if pricing is None:
        pricing = load_pricing_config()
    model_pricing = pricing.get(metrics.model_name)
    estimated_cost = None
    currency = None
    if model_pricing is not None:
        currency = model_pricing.currency
        estimated_cost = estimate_cost(
            metrics.prompt_tokens,
            metrics.completion_tokens,
            input_price_per_million=model_pricing.input_price_per_million,
            output_price_per_million=model_pricing.output_price_per_million,
        )

    row = LlmCall(
        user_id=user_id,
        model_name=metrics.model_name,
        prompt_tokens=_configured_non_negative_int(metrics.prompt_tokens),
        completion_tokens=_configured_non_negative_int(
            metrics.completion_tokens
        ),
        total_tokens=_configured_non_negative_int(metrics.total_tokens),
        latency_ms=max(0, int(metrics.latency_ms)),
        estimated_cost=estimated_cost,
        currency=currency,
    )
    db.add(row)
    db.commit()
    return row


__all__ = [
    "DEFAULT_CURRENCY",
    "LLM_PRICING_ENV_VAR",
    "LLMCallMetrics",
    "ModelPricing",
    "estimate_cost",
    "extract_token_usage",
    "load_pricing_config",
    "record_llm_call",
]
