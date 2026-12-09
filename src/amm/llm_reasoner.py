"""Zero-dependency OpenAI-compatible HTTP/JSON LLM adapter for Hybrid supervisory agents."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
import threading
import time
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

from amm.hybrid import ALLOWED_REGIMES, ALLOWED_STRATEGIES, WindowTelemetry

logger = logging.getLogger(__name__)

_ROLE_SCHEMAS: dict[str, str] = {
    "market_analyst": (
        f'Return strict JSON only: {{"regime": one of {list(ALLOWED_REGIMES)}, '
        '"confidence": float in [0,1], "toxicity_score": float in [0,1.5], "rationale": short string}'
    ),
    "strategy_selector": (
        f'Return strict JSON only: {{"strategy_name": one of {list(ALLOWED_STRATEGIES)}, "rationale": short string}}'
    ),
    "adaptive_parameter": (
        'Return strict JSON only: {"gamma_base": float, "toxicity_spread_coeff": float, '
        '"vpin_defensive_threshold": float, "vpin_halt_threshold": float, "base_order_qty": int, "rationale": short string}'
    ),
    "risk_supervisor": (
        'Return strict JSON only: {"approved": bool, "force_halt": bool, '
        '"max_inventory_cap": int, "max_drawdown_cap": float, "veto_reason": string or null}'
    ),
}


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse raw JSON text or strip optional markdown code fences cleanly."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("LLM response did not contain a JSON object")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Parsed LLM JSON payload must be an object")
    return parsed


@dataclass(slots=True)
class LLMClientConfig:
    """Configuration for the supervisory LLM REST gateway."""

    api_key: str
    base_url: str = "https://api.openai.com/v1/chat/completions"
    model: str = "gpt-4o-mini"
    timeout_seconds: float = 2.0
    temperature: float = 0.0
    max_tokens: int = 250

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("api_key must be non-empty")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")

    def __repr__(self) -> str:
        # Redact API key from logs and tracebacks.
        return f"LLMClientConfig(base_url={self.base_url!r}, model={self.model!r}, timeout={self.timeout_seconds})"

    @classmethod
    def from_env(cls) -> LLMClientConfig:
        """Load LLM client settings from AMM_LLM_* environment variables."""
        key = os.environ.get("AMM_LLM_API_KEY", "").strip()
        if not key:
            raise ValueError("AMM_LLM_API_KEY environment variable is required")
        return cls(
            api_key=key,
            base_url=os.environ.get("AMM_LLM_BASE_URL", "https://api.openai.com/v1/chat/completions").strip(),
            model=os.environ.get("AMM_LLM_MODEL", "gpt-4o-mini").strip(),
            timeout_seconds=float(os.environ.get("AMM_LLM_TIMEOUT_SEC", "2.0")),
        )


class LLMRoleReasoner:
    """Thread-safe OpenAI-compatible RoleReasoner enforcing strict numeric prompts and timeouts."""

    def __init__(self, config: LLMClientConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self.total_calls: int = 0
        self.failed_calls: int = 0
        self.total_latency_ms: float = 0.0

    def stats(self) -> dict[str, float | int]:
        with self._lock:
            avg_ms = (self.total_latency_ms / self.total_calls) if self.total_calls > 0 else 0.0
            return {
                "total_calls": self.total_calls,
                "failed_calls": self.failed_calls,
                "avg_latency_ms": round(avg_ms, 2),
            }

    def infer(self, role: str, telemetry: WindowTelemetry, context: dict[str, Any]) -> dict[str, Any]:
        """Call chat completions with strict numeric-only telemetry and return validated JSON dict."""
        schema_hint = _ROLE_SCHEMAS.get(role)
        if schema_hint is None:
            raise ValueError(f"Unsupported supervisory role: {role!r}")

        numeric_telemetry = {
            "window_index": telemetry.window_index,
            "start_step": telemetry.start_step,
            "end_step": telemetry.end_step,
            "mean_vpin": round(telemetry.mean_vpin, 4),
            "max_vpin": round(telemetry.max_vpin, 4),
            "mean_sigma_ticks": round(telemetry.mean_sigma_ticks, 4),
            "mean_abs_ofi": round(telemetry.mean_abs_ofi, 4),
            "mean_adverse_markout": round(telemetry.mean_adverse_markout, 4),
            "mean_c2t": round(telemetry.mean_c2t, 4),
            "mean_spread_ticks": round(telemetry.mean_spread_ticks, 3),
            "end_inventory": telemetry.end_inventory,
            "max_abs_inventory": telemetry.max_abs_inventory,
            "window_pnl_ticks": round(telemetry.window_pnl_ticks, 2),
            "drawdown_ticks": round(telemetry.drawdown_ticks, 2),
            "fills_count": telemetry.fills_count,
            "active_strategy": telemetry.active_strategy,
        }
        user_payload = json.dumps({"role": role, "telemetry": numeric_telemetry, "context": context}, sort_keys=True)
        body = json.dumps(
            {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "messages": [
                    {
                        "role": "system",
                        "content": f"You are the {role} supervisory agent for a quantitative market maker. {schema_hint}",
                    },
                    {"role": "user", "content": user_payload},
                ],
            }
        ).encode("utf-8")

        req = urlrequest.Request(
            self.config.base_url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
        )
        t0 = time.perf_counter()
        try:
            with urlrequest.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw_bytes = resp.read()
            parsed_resp = json.loads(raw_bytes.decode("utf-8"))
            content = parsed_resp["choices"][0]["message"]["content"]
            result = _extract_json_object(str(content))
        except (urlerror.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.total_calls += 1
                self.failed_calls += 1
                self.total_latency_ms += elapsed_ms
            logger.warning("LLM inference failed for role=%s (%s)", role, type(exc).__name__)
            raise RuntimeError(f"LLM inference failed for role={role}") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.total_calls += 1
            self.total_latency_ms += elapsed_ms
        return result
