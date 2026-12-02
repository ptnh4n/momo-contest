"""
config.py — Cấu hình cho LLM Orchestrator (Model-Agnostic) & nạp backend/.env an toàn.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
from typing import Literal

from dotenv import load_dotenv

OrchestratorMode = Literal["auto", "llm", "deterministic"]
DemoCacheMode = Literal["proactive", "fallback", "off"]

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_ENV_PATH = _BACKEND_DIR / ".env"

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.5-flash-lite",)
DEFAULT_THINKING_LEVEL = "MINIMAL"
DEFAULT_KEY_COOLDOWN_429_SEC = 60.0
DEFAULT_KEY_COOLDOWN_AUTH_SEC = 900.0
DEFAULT_DEMO_CACHE_MODE: DemoCacheMode = "proactive"
DEFAULT_DEMO_CACHE_TTL_SEC = 900.0
DEFAULT_DEMO_CACHE_MAX_ENTRIES = 256


def load_backend_env(env_path: str | Path | None = None, *, force: bool = False) -> bool:
    """
    Nạp biến môi trường từ `backend/.env` (override=False).

    Khi chạy pytest (`PYTEST_CURRENT_TEST` có mặt) hoặc `SAFEPAY_LOAD_DOTENV=0`,
    bỏ qua tự động nạp `.env` nếu `force=False` để các unit test T04/T01
    chạy hoàn toàn cục bộ và xác định (không vô tình gọi Gemini API thật).
    """
    if not force:
        if "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ:
            return False
        if os.environ.get("SAFEPAY_LOAD_DOTENV", "1").strip() == "0":
            return False

    target = Path(env_path) if env_path is not None else _DEFAULT_ENV_PATH
    if not target.exists():
        return False
    return bool(load_dotenv(dotenv_path=target, override=False))


def _parse_api_keys() -> tuple[str, ...]:
    keys: list[str] = []
    multi = os.environ.get("GEMINI_API_KEYS", "")
    if multi:
        keys.extend(k.strip() for k in re.split(r"[,;\r\n]+", multi) if k.strip())
    single = os.environ.get("GEMINI_API_KEY", "").strip()
    if single:
        keys.append(single)
    for idx in range(1, 11):
        numbered = os.environ.get(f"GEMINI_API_KEY_{idx}", "").strip()
        if numbered:
            keys.append(numbered)
    return tuple(dict.fromkeys(keys))


def _parse_fallback_models() -> tuple[str, ...]:
    if "GEMINI_FALLBACK_MODELS" in os.environ:
        raw = os.environ.get("GEMINI_FALLBACK_MODELS", "")
        return tuple(dict.fromkeys(m.strip() for m in raw.split(",") if m.strip()))
    return DEFAULT_FALLBACK_MODELS


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _parse_float_env(name: str, default: float, *, min_value: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_value, float(raw.strip()))
    except ValueError:
        return default


def _parse_int_env(name: str, default: int, *, min_value: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_value, int(raw.strip()))
    except ValueError:
        return default


@dataclass(frozen=True)
class OrchestratorConfig:
    mode: OrchestratorMode = "auto"
    api_keys: tuple[str, ...] = ()
    model: str = DEFAULT_GEMINI_MODEL
    fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS
    thinking_level: str | None = None
    temperature: float = 0.0
    max_tool_steps: int = 6
    max_retries: int = 1
    key_cooldown_429_sec: float = DEFAULT_KEY_COOLDOWN_429_SEC
    key_cooldown_auth_sec: float = DEFAULT_KEY_COOLDOWN_AUTH_SEC
    # Dataclass default giữ 'off' / False để các unit test inject ScriptedPlannerClient chạy trực tiếp.
    # Khi chạy server thực tế qua `from_env()`, mặc định bật `proactive` + deterministic fallback (T13).
    demo_cache_mode: DemoCacheMode = "off"
    demo_cache_ttl_sec: float = DEFAULT_DEMO_CACHE_TTL_SEC
    demo_cache_max_entries: int = DEFAULT_DEMO_CACHE_MAX_ENTRIES
    deterministic_fallback_on_error: bool = False

    @property
    def has_api_key(self) -> bool:
        return len(self.api_keys) > 0

    @property
    def model_chain(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys([self.model, *self.fallback_models]))

    @classmethod
    def from_env(cls, mode_override: str | None = None) -> "OrchestratorConfig":
        raw_mode = (mode_override or os.environ.get("SAFEPAY_ORCHESTRATOR_MODE", "auto")).strip().lower()
        if raw_mode not in ("auto", "llm", "deterministic"):
            raw_mode = "auto"

        raw_thinking = os.environ.get("GEMINI_THINKING_LEVEL", DEFAULT_THINKING_LEVEL).strip().upper()
        if raw_thinking in ("", "NONE", "OFF"):
            thinking_level: str | None = "MINIMAL"
        elif raw_thinking == "DEFAULT":
            thinking_level = None
        else:
            thinking_level = raw_thinking

        model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

        raw_cache_mode = os.environ.get("SAFEPAY_DEMO_CACHE_MODE", DEFAULT_DEMO_CACHE_MODE).strip().lower()
        if raw_cache_mode not in ("proactive", "fallback", "off"):
            raw_cache_mode = DEFAULT_DEMO_CACHE_MODE

        return cls(
            mode=raw_mode,  # type: ignore[arg-type]
            api_keys=_parse_api_keys(),
            model=model,
            fallback_models=_parse_fallback_models(),
            thinking_level=thinking_level,
            key_cooldown_429_sec=_parse_float_env(
                "SAFEPAY_GEMINI_COOLDOWN_429_SEC", DEFAULT_KEY_COOLDOWN_429_SEC, min_value=0.0
            ),
            key_cooldown_auth_sec=_parse_float_env(
                "SAFEPAY_GEMINI_COOLDOWN_AUTH_SEC", DEFAULT_KEY_COOLDOWN_AUTH_SEC, min_value=0.0
            ),
            demo_cache_mode=raw_cache_mode,  # type: ignore[arg-type]
            demo_cache_ttl_sec=_parse_float_env(
                "SAFEPAY_DEMO_CACHE_TTL_SEC", DEFAULT_DEMO_CACHE_TTL_SEC, min_value=1.0
            ),
            demo_cache_max_entries=_parse_int_env(
                "SAFEPAY_DEMO_CACHE_MAX_ENTRIES", DEFAULT_DEMO_CACHE_MAX_ENTRIES, min_value=16
            ),
            deterministic_fallback_on_error=_parse_bool_env(
                "SAFEPAY_DETERMINISTIC_FALLBACK", True
            ),
        )
