"""Zero-dependency OpenAI-compatible & native Gemini REST LLM adapter for Hybrid supervisory agents."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
import threading
import time
from typing import Any, Literal
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from amm.hybrid import ALLOWED_REGIMES, ALLOWED_STRATEGIES, WindowTelemetry

logger = logging.getLogger(__name__)

ProviderType = Literal["openai", "gemini"]

_DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
_DEFAULT_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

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
        '"max_inventory_cap": positive int >= 1 (keep <= Q_max; use force_halt=true to halt), '
        '"max_drawdown_cap": positive float, "veto_reason": string or null}. '
        'Only set force_halt=true on severe drawdown approaching max_drawdown_ticks.'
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


def _infer_provider(api_key: str, base_url: str | None, explicit: str | None) -> ProviderType:
    if explicit:
        norm = explicit.strip().lower()
        if norm in ("openai", "gemini"):
            return norm  # type: ignore[return-value]
        raise ValueError(f"Unsupported AMM_LLM_PROVIDER: {explicit!r}")
    if base_url and "generativelanguage.googleapis.com" in base_url:
        return "gemini"
    if base_url and base_url != _DEFAULT_OPENAI_URL:
        return "openai"
    if api_key.startswith(("AQ.", "AIza")):
        return "gemini"
    return "openai"


@dataclass(slots=True)
class LLMClientConfig:
    """Configuration for the supervisory LLM REST gateway (OpenAI-compatible or Gemini REST)."""

    api_key: str
    base_url: str = _DEFAULT_OPENAI_URL
    model: str = "gpt-4o-mini"
    provider: ProviderType | Literal["auto"] = "auto"
    timeout_seconds: float = 12.0
    temperature: float = 0.0
    max_tokens: int = 300

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("api_key must be non-empty")
        if self.provider == "auto":
            inferred = _infer_provider(self.api_key, self.base_url, None)
            self.provider = inferred
            if inferred == "gemini" and self.base_url == _DEFAULT_OPENAI_URL:
                self.base_url = _DEFAULT_GEMINI_BASE
                if self.model == "gpt-4o-mini":
                    self.model = "gemini-2.5-flash"
        elif self.provider == "gemini" and self.base_url == _DEFAULT_OPENAI_URL:
            self.base_url = _DEFAULT_GEMINI_BASE
            if self.model == "gpt-4o-mini":
                self.model = "gemini-2.5-flash"

        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")

    def __repr__(self) -> str:
        # Redact API key from logs and tracebacks.
        return (
            f"LLMClientConfig(provider={self.provider!r}, base_url={self.base_url!r}, "
            f"model={self.model!r}, timeout={self.timeout_seconds})"
        )

    @classmethod
    def from_env(cls) -> LLMClientConfig:
        """Load LLM client settings from AMM_LLM_* (or GEMINI_API_KEY) environment variables."""
        key = (os.environ.get("AMM_LLM_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise ValueError("AMM_LLM_API_KEY or GEMINI_API_KEY environment variable is required")
        env_url = os.environ.get("AMM_LLM_BASE_URL", "").strip()
        env_prov = os.environ.get("AMM_LLM_PROVIDER", "").strip() or None
        prov = _infer_provider(key, env_url or None, env_prov)
        default_url = _DEFAULT_GEMINI_BASE if prov == "gemini" else _DEFAULT_OPENAI_URL
        default_model = "gemini-2.5-flash" if prov == "gemini" else "gpt-4o-mini"
        return cls(
            api_key=key,
            base_url=env_url or default_url,
            model=os.environ.get("AMM_LLM_MODEL", default_model).strip(),
            provider=prov,
            timeout_seconds=float(os.environ.get("AMM_LLM_TIMEOUT_SEC", "12.0")),
        )


class LLMRoleReasoner:
    """Thread-safe REST RoleReasoner supporting Gemini native REST and OpenAI-compatible gateways."""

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
        """Call the configured LLM endpoint with numeric-only telemetry and return validated JSON dict."""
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
        system_prompt = f"You are the {role} supervisory agent for a quantitative market maker. {schema_hint}"
        user_payload = json.dumps({"role": role, "telemetry": numeric_telemetry, "context": context}, sort_keys=True)

        if self.config.provider == "gemini":
            base = self.config.base_url.rstrip("/")
            endpoint = base if base.endswith(":generateContent") else f"{base}/{self.config.model}:generateContent"
            sep = "&" if "?" in endpoint else "?"
            url = f"{endpoint}{sep}{urlparse.urlencode({'key': self.config.api_key})}"
            headers = {"Content-Type": "application/json"}
            gen_cfg: dict[str, Any] = {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
                "responseMimeType": "application/json",
            }
            if "2.5" in self.config.model:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            body = json.dumps(
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
                    "generationConfig": gen_cfg,
                }
            ).encode("utf-8")
        else:
            url = self.config.base_url
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            }
            body = json.dumps(
                {
                    "model": self.config.model,
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_payload},
                    ],
                }
            ).encode("utf-8")

        req = urlrequest.Request(url, data=body, method="POST", headers=headers)
        t0 = time.perf_counter()
        try:
            with urlrequest.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw_bytes = resp.read()
            parsed_resp = json.loads(raw_bytes.decode("utf-8"))
            if self.config.provider == "gemini":
                content = parsed_resp["candidates"][0]["content"]["parts"][0]["text"]
            else:
                content = parsed_resp["choices"][0]["message"]["content"]
            result = _extract_json_object(str(content))
        except (urlerror.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.total_calls += 1
                self.failed_calls += 1
                self.total_latency_ms += elapsed_ms
            logger.warning("LLM inference failed for role=%s provider=%s (%s)", role, self.config.provider, type(exc).__name__)
            raise RuntimeError(f"LLM inference failed for role={role}") from exc

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.total_calls += 1
            self.total_latency_ms += elapsed_ms
        return result
