"""
test_t13_resilience.py — Bộ kiểm thử toàn diện cho T13:
1. Keep-alive /health: hỗ trợ cả GET và HEAD, không phá vỡ hợp đồng OpenAPI 6 operations.
2. Multi-key Rotation + Cooldown thread-safe:
   - Parse nhiều API key (GEMINI_API_KEYS, GEMINI_API_KEY, GEMINI_API_KEY_1..N).
   - Key gặp 429 bị cooldown (hỗ trợ Retry-After), tự bỏ qua ở request kế tiếp, tự hồi phục khi hết hạn.
   - Key lỗi auth 401/403 bị cooldown dài và xoay sang key khỏe.
   - Toàn bộ key trên model chính đang cooldown -> nhảy thẳng sang model dự phòng (0 request thừa).
   - Chạy song song 12 luồng (mô phỏng nhiều giám khảo bấm cùng lúc) không race condition, không lộ key.
3. Zero-PII Demo Plan Cache (Chế độ `proactive` + `fallback`):
   - Kịch bản demo mẫu & Quick Actions chạy 0 request Gemini nhưng vẫn tạo `tx_id` riêng cho mỗi giám khảo,
     vẫn trừ tiền thật cho `PASS_AUTO`, vẫn chạy thật Hard Guardrails (Blacklist, OCR_ALWAYS_HITL)
     và Gatekeeper Hook (`gatekeeper_latency_ms`).
   - Bảo toàn dấu tiếng Việt (không nhầm "Năm" thành "Nam").
   - Dynamic LRU+TTL Cache: chỉ lưu plan Zero-PII (`<ACCT_1>`), không lưu STK thô, tự hết hạn theo TTL,
     không ghi đè/nhầm hội thoại nhiều lượt.
4. Graceful Degradation khi toàn bộ Gemini key/model đều 429/503:
   - Tự fallback về Demo Plan Cache hoặc Local Deterministic Parser mà vẫn giữ đủ Guardrails + Gatekeeper.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
import pytest

from app.db.connection import get_conn, init_db
from app.db.seed import DEMO_PIN, DEMO_USER_ID, seed_demo
from app.orchestrator.config import OrchestratorConfig
from app.orchestrator.demo_cache import DemoPlanCache
from app.orchestrator.gatekeeper_hook import GatekeeperResult
from app.orchestrator.graph import SafePayOrchestrator
from app.orchestrator.llm_client import (
    BasePlannerClient,
    GeminiPlannerClient,
    PlannerTurnResult,
    PlannerUnavailableError,
    ToolCall,
)
from app.orchestrator.ocr import ImageStagingStore, OcrReceiptService
from app.orchestrator.pending_alias import PendingAliasStore
from app.orchestrator.privacy_guard import OutboundAuditLog, PrivacyGuard
from app.orchestrator.tools import build_gemini_tool_declarations
from app.wallet.api import create_app
from app.wallet.privacy_proxy import PrivacyProxy
from app.wallet.service import ClarifyContextStore

_RECEIPT_OCR_006 = Path(__file__).resolve().parents[2] / "qa" / "receipts" / "ocr-006.png"


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _CountingGatekeeperHook:
    """Mock GatekeeperHook để xác minh mọi giao dịch từ cache vẫn đi qua lớp Gatekeeper."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    @property
    def is_loaded(self) -> bool:
        return True

    def evaluate(self, conn, **kwargs) -> GatekeeperResult:
        self.calls.append(dict(kwargs))
        return GatekeeperResult(
            decision="PASS_AUTO",
            risk_score=0.08,
            xai_reasons=["MOCK_GK_OK: Đã kiểm duyệt cục bộ."],
            latency_ms=2.35,
        )


class _CountingScriptedPlanner(BasePlannerClient):
    """Planner giả lập đếm chính xác số lượt gọi LLM."""

    def __init__(
        self,
        turns: list[PlannerTurnResult | Exception],
        privacy_guard: PrivacyGuard,
        audit_log: OutboundAuditLog,
    ) -> None:
        self._turns = list(turns)
        self.privacy_guard = privacy_guard
        self.audit_log = audit_log
        self.call_count = 0

    def plan_step(
        self,
        *,
        session_id: str,
        history: list[dict[str, Any]],
        tool_declarations: Any,
        extra_forbidden_pii: set[str] | None = None,
    ) -> PlannerTurnResult:
        self.call_count += 1
        preview = self.privacy_guard.assert_zero_pii_outbound(
            session_id,
            history,
            extra_forbidden=extra_forbidden_pii,
        )
        self.audit_log.record(session_id, "scripted-t13", preview)
        if not self._turns:
            return PlannerTurnResult(text="Phản hồi mặc định từ LLM.")
        nxt = self._turns.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture
def db_file(tmp_path):
    path = str(tmp_path / "t13_test.db")
    init_db(path)
    conn = get_conn(path)
    seed_demo(conn, DEMO_USER_ID)
    conn.close()
    return path


def _build_resilient_app(
    db_file: str,
    turns: list[PlannerTurnResult | Exception],
    *,
    demo_cache_mode: str = "proactive",
    deterministic_fallback_on_error: bool = True,
    clock: _FakeClock | None = None,
    ttl_sec: float = 900.0,
):
    proxy = PrivacyProxy()
    guard = PrivacyGuard(proxy)
    clarify_store = ClarifyContextStore()
    pending_alias_store = PendingAliasStore()
    audit_log = OutboundAuditLog()
    gk_hook = _CountingGatekeeperHook()
    planner = _CountingScriptedPlanner(turns, privacy_guard=guard, audit_log=audit_log)
    fake_clock = clock or _FakeClock()
    demo_cache = DemoPlanCache(ttl_seconds=ttl_sec, max_entries=64, clock=fake_clock)
    orch = SafePayOrchestrator(
        config=OrchestratorConfig(
            mode="llm",
            api_keys=("fake-key-1", "fake-key-2"),
            demo_cache_mode=demo_cache_mode,  # type: ignore[arg-type]
            demo_cache_ttl_sec=ttl_sec,
            deterministic_fallback_on_error=deterministic_fallback_on_error,
        ),
        privacy_guard=guard,
        clarify_store=clarify_store,
        pending_alias_store=pending_alias_store,
        ocr_service=OcrReceiptService(privacy_guard=guard, image_store=ImageStagingStore()),
        planner_client=planner,
        gatekeeper_hook=gk_hook,
        audit_log=audit_log,
        demo_cache=demo_cache,
    )
    app = create_app(
        db_path=db_file,
        seed_if_empty=False,
        orchestrator=orch,
        gatekeeper_hook=gk_hook,
    )
    return app, orch, planner, gk_hook, demo_cache


class TestHealthAndConfigT13:
    def test_health_supports_get_and_head_without_breaking_openapi(self, db_file):
        gk_hook = _CountingGatekeeperHook()
        app = create_app(
            db_path=db_file,
            seed_if_empty=False,
            orchestrator_mode="deterministic",
            gatekeeper_hook=gk_hook,
        )
        with TestClient(app) as client:
            r_get = client.get("/health")
            assert r_get.status_code == 200
            assert r_get.json() == {"status": "ok", "gatekeeper_loaded": True}

            r_head = client.head("/health")
            assert r_head.status_code == 200
            assert r_head.text == ""

            # HEAD /health không xuất hiện trong OpenAPI schema (giữ nguyên hợp đồng 6 endpoints)
            schema = app.openapi()
            assert "get" in schema["paths"]["/health"]
            assert "head" not in schema["paths"]["/health"]

    def test_config_parses_multi_keys_and_defaults_proactive_in_from_env(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEYS", "k1, k2; k3\nk2")
        monkeypatch.setenv("GEMINI_API_KEY", "k4")
        monkeypatch.setenv("GEMINI_API_KEY_1", "k5")
        monkeypatch.delenv("SAFEPAY_DEMO_CACHE_MODE", raising=False)
        monkeypatch.delenv("SAFEPAY_DETERMINISTIC_FALLBACK", raising=False)

        cfg = OrchestratorConfig.from_env()
        assert cfg.api_keys == ("k1", "k2", "k3", "k4", "k5")
        assert cfg.demo_cache_mode == "proactive"
        assert cfg.deterministic_fallback_on_error is True
        assert cfg.key_cooldown_429_sec == 60.0

        # Dataclass default giữ off/False để không phá unit test T05/T12 inject mock planner
        raw_cfg = OrchestratorConfig(mode="llm", api_keys=("k1",))
        assert raw_cfg.demo_cache_mode == "off"
        assert raw_cfg.deterministic_fallback_on_error is False


class TestMultiKeyRotationAndCooldown:
    def _make_ok_response(self, text: str = "OK"):
        cand = SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))
        return SimpleNamespace(function_calls=[], candidates=[cand], text=text)

    def test_429_puts_key_on_cooldown_and_recovers_after_expiry(self):
        clock = _FakeClock()
        guard = PrivacyGuard(PrivacyProxy())
        audit = OutboundAuditLog()
        cfg = OrchestratorConfig(
            mode="llm",
            api_keys=("secret-key-1", "secret-key-2", "secret-key-3"),
            model="gemini-3.6-flash",
            fallback_models=("gemini-3.5-flash-lite",),
            key_cooldown_429_sec=60.0,
        )
        client = GeminiPlannerClient(cfg, guard, audit, clock=clock)
        hits: list[str] = []
        k1_should_fail = {"flag": True}

        def _fake(tag: str):
            def _gen(model: str, contents: Any, config: Any):
                hits.append(f"{tag}:{model}")
                if tag == "k1" and k1_should_fail["flag"]:
                    raise genai_errors.ClientError(
                        429,
                        {"error": {"code": 429, "message": "Quota exceeded. Please retry in 30s."}},
                    )
                return self._make_ok_response(f"from-{tag}")

            return SimpleNamespace(models=SimpleNamespace(generate_content=_gen))

        client._clients = [_fake("k1"), _fake("k2"), _fake("k3")]
        tools = build_gemini_tool_declarations()

        # Request 1: k1 dính 429 (cooldown 30s theo Retry-After) -> xoay ngay sang k2
        r1 = client.plan_step(session_id="s1", history=[{"role": "user", "text": "hi"}], tool_declarations=tools)
        assert r1.text == "from-k2"
        assert hits == ["k1:gemini-3.6-flash", "k2:gemini-3.6-flash"]

        # Request 2 & 3 trong vòng 30s: bỏ qua hoàn toàn k1 (0 request thừa vào k1)
        r2 = client.plan_step(session_id="s2", history=[{"role": "user", "text": "hi"}], tool_declarations=tools)
        r3 = client.plan_step(session_id="s3", history=[{"role": "user", "text": "hi"}], tool_declarations=tools)
        assert r2.text == "from-k3"
        assert r3.text == "from-k2"
        assert hits.count("k1:gemini-3.6-flash") == 1

        # get_pool_status báo đúng số slot đang cooldown và tuyệt đối không lộ key
        status = client.get_pool_status()
        assert status["total_keys"] == 3
        assert status["models"]["gemini-3.6-flash"] == {"available": 2, "cooling_down": 1}
        assert "secret-key" not in str(status)

        # Sau 31s: k1 hồi phục và được đưa trở lại vòng quay
        k1_should_fail["flag"] = False
        clock.advance(31.0)
        r4 = client.plan_step(session_id="s4", history=[{"role": "user", "text": "hi"}], tool_declarations=tools)
        r5 = client.plan_step(session_id="s5", history=[{"role": "user", "text": "hi"}], tool_declarations=tools)
        assert "from-k1" in {r4.text, r5.text}

    def test_all_keys_429_on_primary_skips_directly_to_fallback_model(self):
        clock = _FakeClock()
        guard = PrivacyGuard(PrivacyProxy())
        audit = OutboundAuditLog()
        cfg = OrchestratorConfig(
            mode="llm",
            api_keys=("k1", "k2"),
            model="gemini-3.6-flash",
            fallback_models=("gemini-3.5-flash-lite",),
            key_cooldown_429_sec=60.0,
        )
        client = GeminiPlannerClient(cfg, guard, audit, clock=clock)
        hits: list[str] = []

        def _fake(tag: str):
            def _gen(model: str, contents: Any, config: Any):
                hits.append(f"{tag}:{model}")
                if model == "gemini-3.6-flash":
                    raise genai_errors.ClientError(429, {"error": {"code": 429, "message": "429"}})
                return self._make_ok_response(f"{tag}:{model}")

            return SimpleNamespace(models=SimpleNamespace(generate_content=_gen))

        client._clients = [_fake("k1"), _fake("k2")]
        tools = build_gemini_tool_declarations()

        # Lượt 1: thử k1, k2 trên 3.6-flash (cả 2 đều 429) -> fallback sang 3.5-flash-lite
        r1 = client.plan_step(session_id="s1", history=[{"role": "user", "text": "a"}], tool_declarations=tools)
        assert r1.text.endswith(":gemini-3.5-flash-lite")
        primary_hits_after_1 = sum(1 for h in hits if h.endswith(":gemini-3.6-flash"))
        assert primary_hits_after_1 == 2

        # Lượt 2 trong 60s: 3.6-flash bị bỏ qua hoàn toàn (0 call thừa), gọi thẳng 3.5-flash-lite
        r2 = client.plan_step(session_id="s2", history=[{"role": "user", "text": "b"}], tool_declarations=tools)
        assert r2.text.endswith(":gemini-3.5-flash-lite")
        assert sum(1 for h in hits if h.endswith(":gemini-3.6-flash")) == primary_hits_after_1

    def test_concurrent_multi_judge_key_rotation_is_thread_safe(self):
        clock = _FakeClock()
        guard = PrivacyGuard(PrivacyProxy())
        audit = OutboundAuditLog()
        cfg = OrchestratorConfig(
            mode="llm",
            api_keys=("k1", "k2", "k3"),
            model="gemini-3.6-flash",
            fallback_models=("gemini-3.5-flash-lite",),
            key_cooldown_429_sec=60.0,
        )
        client = GeminiPlannerClient(cfg, guard, audit, clock=clock)

        def _fake(tag: str, fail_429: bool):
            def _gen(model: str, contents: Any, config: Any):
                if fail_429:
                    raise genai_errors.ClientError(429, {"error": {"code": 429, "message": "429"}})
                return self._make_ok_response(f"ok-{tag}")

            return SimpleNamespace(models=SimpleNamespace(generate_content=_gen))

        client._clients = [_fake("k1", True), _fake("k2", False), _fake("k3", False)]
        tools = build_gemini_tool_declarations()

        def _worker(i: int) -> str:
            res = client.plan_step(
                session_id=f"judge-{i}",
                history=[{"role": "user", "text": f"cau hoi {i}"}],
                tool_declarations=tools,
            )
            return res.text

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(12)))

        assert len(results) == 12
        assert all(r in {"ok-k2", "ok-k3"} for r in results)

    def test_auth_error_403_disables_bad_key_and_rotates_to_healthy_key(self):
        clock = _FakeClock()
        guard = PrivacyGuard(PrivacyProxy())
        audit = OutboundAuditLog()
        cfg = OrchestratorConfig(
            mode="llm",
            api_keys=("bad-key", "good-key"),
            model="gemini-3.6-flash",
            fallback_models=("gemini-3.5-flash-lite",),
            key_cooldown_auth_sec=900.0,
        )
        client = GeminiPlannerClient(cfg, guard, audit, clock=clock)
        hits: list[str] = []

        def _bad(model: str, contents: Any, config: Any):
            hits.append("bad")
            raise genai_errors.ClientError(403, {"error": {"code": 403, "message": "API key invalid"}})

        def _good(model: str, contents: Any, config: Any):
            hits.append("good")
            return self._make_ok_response("ok-good")

        client._clients = [
            SimpleNamespace(models=SimpleNamespace(generate_content=_bad)),
            SimpleNamespace(models=SimpleNamespace(generate_content=_good)),
        ]
        tools = build_gemini_tool_declarations()

        r1 = client.plan_step(session_id="a1", history=[{"role": "user", "text": "x"}], tool_declarations=tools)
        r2 = client.plan_step(session_id="a2", history=[{"role": "user", "text": "y"}], tool_declarations=tools)
        assert r1.text == "ok-good"
        assert r2.text == "ok-good"
        # Key lỗi chỉ bị gọi đúng 1 lần, lần 2 bỏ qua hẳn trong 900s
        assert hits == ["bad", "good", "good"]

    def test_400_api_key_invalid_disables_bad_key_across_all_models_and_rotates(self):
        clock = _FakeClock()
        guard = PrivacyGuard(PrivacyProxy())
        audit = OutboundAuditLog()
        cfg = OrchestratorConfig(
            mode="llm",
            api_keys=("invalid-key", "good-key"),
            model="gemini-3.6-flash",
            fallback_models=("gemini-3.5-flash-lite",),
            key_cooldown_auth_sec=900.0,
        )
        client = GeminiPlannerClient(cfg, guard, audit, clock=clock)
        hits: list[str] = []

        def _bad(model: str, contents: Any, config: Any):
            hits.append(f"bad:{model}")
            raise genai_errors.ClientError(
                400,
                {
                    "error": {
                        "code": 400,
                        "message": "API key not valid. Please pass a valid API key.",
                        "status": "INVALID_ARGUMENT",
                    }
                },
            )

        def _good(model: str, contents: Any, config: Any):
            hits.append(f"good:{model}")
            return self._make_ok_response("ok-good")

        client._clients = [
            SimpleNamespace(models=SimpleNamespace(generate_content=_bad)),
            SimpleNamespace(models=SimpleNamespace(generate_content=_good)),
        ]
        tools = build_gemini_tool_declarations()

        r1 = client.plan_step(session_id="k1", history=[{"role": "user", "text": "x"}], tool_declarations=tools)
        r2 = client.plan_step(session_id="k2", history=[{"role": "user", "text": "y"}], tool_declarations=tools)
        assert r1.text == "ok-good"
        assert r2.text == "ok-good"
        assert hits == ["bad:gemini-3.6-flash", "good:gemini-3.6-flash", "good:gemini-3.6-flash"]
        # Key lỗi bị cooldown trên CẢ 2 model
        status = client.get_pool_status()
        assert status["models"]["gemini-3.6-flash"]["cooling_down"] == 1
        assert status["models"]["gemini-3.5-flash-lite"]["cooling_down"] == 1


class TestProactiveZeroPiiDemoCache:
    def test_static_demo_scenarios_hit_cache_with_zero_llm_calls_and_real_guardrails(self, db_file):
        # Không cung cấp turn nào cho planner -> nếu gọi nhầm LLM sẽ thấy call_count > 0
        app, _orch, planner, gk_hook, demo_cache = _build_resilient_app(
            db_file,
            turns=[],
            demo_cache_mode="proactive",
        )

        with TestClient(app) as client:
            # 1) Hai giám khảo cùng bấm "Chuyển 500k cho thằng Nam" -> 2 tx_id KHÁC NHAU, 0 gọi LLM, chạy thật Gatekeeper
            r1 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-A",
                    "message": "Chuyển 500k cho thằng Nam",
                },
            )
            r2 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-B",
                    "message": "Chuyển 500k cho thằng Nam",
                },
            )
            assert r1.status_code == 200 and r2.status_code == 200
            b1, b2 = r1.json(), r2.json()
            assert b1["decision"] == "REQUIRE_HITL" and b2["decision"] == "REQUIRE_HITL"
            assert b1["draft"]["tx_id"] != b2["draft"]["tx_id"]
            assert b1["draft"]["recipient_account"] == "9001234567"
            assert b1["gatekeeper_latency_ms"] == 2.35
            assert planner.call_count == 0

            # 2) "Chuyển 50k cho sếp" -> REQUIRE_HITL (không còn tự trừ tiền), tạo 2 tx_id độc lập
            p1 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-C",
                    "message": "Chuyển 50k cho sếp",
                },
            ).json()
            p2 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-D",
                    "message": "Chuyển 50k cho sếp",
                },
            ).json()
            assert p1["decision"] == "REQUIRE_HITL" and p1["draft"]["status"] == "DRAFT" and p1["new_balance"] is None
            assert p2["decision"] == "REQUIRE_HITL" and p2["draft"]["status"] == "DRAFT" and p2["new_balance"] is None
            assert p1["draft"]["tx_id"] != p2["draft"]["tx_id"]
            assert planner.call_count == 0

            # 3) "Chuyển 500k cho Minh" -> CLARIFY trùng tên với intent_id riêng, chọn xong tạo Draft (0 gọi LLM)
            minh_intent = str(uuid4())
            m1 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": minh_intent,
                    "conversation_id": "judge-E",
                    "message": "Chuyển 500k cho Minh",
                },
            ).json()
            assert m1["decision"] == "CLARIFY"
            assert m1["clarify_options"]["kind"] == "CONTACT"
            assert len(m1["clarify_options"]["options"]) == 2
            m2 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-E",
                    "message": "Chọn Lê Quang Minh",
                    "clarify_choice": {"ref_intent_id": minh_intent, "contact_id": "C_003"},
                },
            ).json()
            assert m2["decision"] == "REQUIRE_HITL"
            assert m2["draft"]["recipient_account"] == "9001112222"
            assert planner.call_count == 0

            # 4) Blacklist STK vs STK sạch trên CÙNG template -> De-mask & Hard Veto chạy theo từng request
            bl = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-F",
                    "message": "Chuyển 2 triệu tới STK 0000000001 MB",
                },
            ).json()
            assert bl["decision"] == "BLOCK_ANOMALY"
            assert bl["draft"]["status"] == "BLOCKED"
            assert any("BLACKLIST_HARD_VETO" in x for x in bl["xai_reasons"])

            clean = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-G",
                    "message": "Chuyển 2 triệu tới STK 9001234567 MB",
                },
            ).json()
            assert clean["decision"] == "REQUIRE_HITL"
            assert clean["draft"]["recipient_account"] == "9001234567"
            assert clean["draft"]["recipient_name"] == "Nguyễn Văn Nam"

            # 5) Thanh toán hóa đơn điện mẫu & chào hỏi mẫu
            elec = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-H",
                    "message": "Thanh toán hóa đơn điện 485k tới STK 9900887766 VCB",
                },
            ).json()
            assert elec["decision"] == "REQUIRE_HITL"
            assert elec["draft"]["amount"] == 485_000
            assert elec["draft"]["recipient_account"] == "9900887766"

            greet = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-I",
                    "message": "Xin chào!",
                },
            ).json()
            assert greet["decision"] == "CLARIFY"
            assert "SafePay Agent" in greet["reply_text"]

            assert planner.call_count == 0
            assert len(gk_hook.calls) >= 7
            assert demo_cache.stats()["hits_static"] >= 9

    def test_ocr_bill_split_demo_hits_cache_with_real_rapidocr_and_ocr_always_hitl(self, db_file):
        assert _RECEIPT_OCR_006.is_file()
        img_b64 = base64.b64encode(_RECEIPT_OCR_006.read_bytes()).decode("ascii")
        app, _orch, planner, gk_hook, _cache = _build_resilient_app(
            db_file,
            turns=[],
            demo_cache_mode="proactive",
        )
        with TestClient(app) as client:
            res = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-ocr",
                    "message": "Chia hóa đơn cho 4 người rồi chuyển cho thằng Nam",
                    "image_base64": img_b64,
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert body["decision"] == "REQUIRE_HITL"
            assert body["draft"]["amount"] == 100_000
            assert body["draft"]["source_type"] == "OCR_RECEIPT"
            assert body["draft"]["suggested_alias"] is None
            assert any("OCR_ALWAYS_HITL" in r for r in body["xai_reasons"])
            assert body["gatekeeper_latency_ms"] == 2.35
            assert planner.call_count == 0
            assert len(gk_hook.calls) == 1

    def test_diacritic_mismatch_does_not_collide_with_cached_demo_prompt(self, db_file):
        turns = [
            PlannerTurnResult(text="Ý bạn có phải là thằng Nam (MB ****567) không?"),
        ]
        app, _orch, planner, _gk, _cache = _build_resilient_app(
            db_file,
            turns=turns,
            demo_cache_mode="proactive",
        )
        with TestClient(app) as client:
            res = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "judge-diacritic",
                    "message": "Chuyển 500k cho thằng Năm",
                },
            )
            assert res.status_code == 200
            assert res.json()["draft"] is None
            assert planner.call_count == 1  # Không hit nhầm cache của "thằng Nam"

    def test_dynamic_cache_learns_zero_pii_plans_and_expires_after_ttl(self, db_file):
        clock = _FakeClock()
        turns = [
            # Judge 1 hỏi câu tự do (chưa có trong static cache)
            PlannerTurnResult(text="Chuyển tiền nội bộ trên SafePay hoàn toàn miễn phí bạn nhé!"),
            # Judge 1 chạy chuyển STK mới (chưa có trong static cache) -> lưu plan với <ACCT_1>
            PlannerTurnResult(
                tool_calls=[
                    ToolCall(
                        "create_draft_transfer",
                        {
                            "intent_id": "ignored",
                            "recipient_ref": "<ACCT_1>",
                            "bank_code": "VCB",
                            "amount": 150_000,
                            "note": "Trả tiền sách",
                            "source_type": "CHAT_RAW_ACCT",
                        },
                    )
                ]
            ),
            # Sau khi hết TTL -> gọi lại Gemini
            PlannerTurnResult(text="Phí chuyển tiền nội bộ hiện là 0 VNĐ."),
        ]
        app, _orch, planner, _gk, demo_cache = _build_resilient_app(
            db_file,
            turns=turns,
            demo_cache_mode="proactive",
            clock=clock,
            ttl_sec=60.0,
        )
        with TestClient(app) as client:
            # 1) Q&A tự do: lần 1 gọi LLM, lần 2 hit dynamic cache (0 gọi LLM)
            q1 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "qa-1",
                    "message": "Phí chuyển tiền nội bộ là bao nhiêu?",
                },
            ).json()
            assert "miễn phí" in q1["reply_text"]
            assert planner.call_count == 1

            q2 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "qa-2",
                    "message": "Phí chuyển tiền nội bộ là bao nhiêu?",
                },
            ).json()
            assert q2["reply_text"] == q1["reply_text"]
            assert planner.call_count == 1  # Hit dynamic cache!

            # 2) Raw STK dynamic cache: không chứa STK thô, Judge 2 truyền STK blacklist vẫn bị chặn!
            t1 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "raw-1",
                    "message": "Chuyển 150k trả tiền sách tới STK 8888777766 VCB",
                },
            ).json()
            assert t1["decision"] == "REQUIRE_HITL"
            assert t1["draft"]["recipient_account"] == "8888777766"
            assert planner.call_count == 2

            # Xác nhận 0% STK thô nằm trong bộ nhớ dynamic cache
            cache_dump = str(demo_cache._dynamic_plans)
            assert "8888777766" not in cache_dump
            assert "<acct_1>" in cache_dump.lower()

            # Judge 2 dùng cùng mẫu câu nhưng STK là 0000000002 VCB (blacklist) -> hit cache + bị chặn!
            t2 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "raw-2",
                    "message": "Chuyển 150k trả tiền sách tới STK 0000000002 VCB",
                },
            ).json()
            assert t2["decision"] == "BLOCK_ANOMALY"
            assert t2["draft"]["recipient_account"] == "0000000002"
            assert any("BLACKLIST_HARD_VETO" in x for x in t2["xai_reasons"])
            assert planner.call_count == 2  # Hit dynamic cache!

            # 3) Sau khi vượt TTL 60s -> gọi lại LLM
            clock.advance(61.0)
            q3 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "qa-3",
                    "message": "Phí chuyển tiền nội bộ là bao nhiêu?",
                },
            ).json()
            assert "0 VNĐ" in q3["reply_text"]
            assert planner.call_count == 3


class TestFallbackOnTotalGeminiOutage:
    def test_fallback_mode_uses_demo_cache_then_deterministic_parser_on_429(self, db_file):
        turns: list[PlannerTurnResult | Exception] = [
            PlannerUnavailableError("429 all keys exhausted"),
            PlannerUnavailableError("429 all keys exhausted"),
        ]
        app, _orch, planner, gk_hook, demo_cache = _build_resilient_app(
            db_file,
            turns=turns,
            demo_cache_mode="fallback",
            deterministic_fallback_on_error=True,
        )
        with TestClient(app) as client:
            # 1) Kịch bản demo mẫu: gọi Gemini trước -> 429 -> fallback DemoPlanCache
            r1 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "fb-1",
                    "message": "Chuyển 500k cho thằng Nam",
                },
            )
            assert r1.status_code == 200
            b1 = r1.json()
            assert b1["decision"] == "REQUIRE_HITL"
            assert b1["draft"]["amount"] == 500_000
            assert b1["draft"]["recipient_account"] == "9001234567"
            assert planner.call_count == 1
            assert demo_cache.stats()["hits_static"] == 1

            # 2) Lệnh chuyển khoản mới không có trong static cache: Gemini 429 -> fallback Local Deterministic Parser
            r2 = client.post(
                "/api/chat",
                json={
                    "user_id": DEMO_USER_ID,
                    "intent_id": str(uuid4()),
                    "conversation_id": "fb-2",
                    "message": "Chuyển 320k cho thằng Nam tiền cà phê",
                },
            )
            assert r2.status_code == 200
            b2 = r2.json()
            assert b2["decision"] == "REQUIRE_HITL"
            assert b2["draft"]["amount"] == 320_000
            assert b2["draft"]["recipient_account"] == "9001234567"
            assert b2["gatekeeper_latency_ms"] == 2.35
            assert planner.call_count == 2
            assert len(gk_hook.calls) == 2

            # Xác nhận PIN thật vẫn hoạt động bình thường sau fallback
            conf = client.post(
                f"/api/drafts/{b2['draft']['tx_id']}/confirm",
                json={"user_id": DEMO_USER_ID, "pin_code": DEMO_PIN},
            )
            assert conf.status_code == 200
            assert conf.json()["new_balance"] == 9_680_000
