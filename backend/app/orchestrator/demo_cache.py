"""
demo_cache.py — Bộ đệm Kế hoạch Zero-PII (Demo Plan Cache) cho kịch bản demo mẫu & truy vấn lặp (T13).

Nguyên tắc an toàn & kiến trúc:
1. ZERO-PII: Chỉ lập khóa và lưu dữ liệu SAU bước `privacy_ingress` (chỉ chứa token `<ACCT_1>`,
   không bao giờ lưu STK/SĐT/CCCD thô).
2. KHÔNG cache đối tượng `ChatResponse` chứa `tx_id` hay `new_balance`:
   - Chỉ cache *kế hoạch gọi công cụ* (Tool Plan) hoặc câu trả lời hội thoại thuần túy.
   - Mỗi lượt cache hit vẫn chạy THẬT `ToolRegistry` -> De-mask theo `session_id` hiện tại ->
     `Hard Guardrails` -> `ONNX Gatekeeper` -> ghi `DRAFT`/`COMPLETED`/`BLOCKED` với `tx_id` mới
     trong SQLite. Đảm bảo nhiều giám khảo bấm cùng lúc không trùng `tx_id`, không sai số dư và
     không bỏ qua lớp phòng thủ nào.
3. BẢO TOÀN DẤU TIẾNG VIỆT TRONG KHÓA CACHE:
   - Không bỏ dấu khi lập khóa để tránh nhầm `"Năm"` với `"Nam"` hay `"mình"` với `"Minh"`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import re
import threading
import time
from typing import Any, Callable, Literal

PlanKind = Literal[
    "text_reply",
    "contact_transfer",
    "contact_lookup_clarify",
    "raw_acct_transfer",
    "ocr_bill_split",
]

CacheSource = Literal["static_demo", "dynamic_cache"]

_TRAILING_PUNCT_RE = re.compile(r"[\s.!?,;:]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")
_OCR_SPLIT_DEMO_RE = re.compile(
    r"^(?:chia\s+(?:hóa\s+đơn|hoa\s+don|đều\s+bill(?:\s+này)?|deu\s+bill(?:\s+nay)?)\s+"
    r"cho\s+([1-9][0-9]?)\s+(?:người|nguoi)\s+rồi\s+chuyển\s+cho|"
    r"chia\s+(?:hóa\s+đơn|hoa\s+don)\s+cho\s+([1-9][0-9]?)\s+(?:người|nguoi)\s+roi\s+chuyen\s+cho)\s+(.+)$",
    re.IGNORECASE,
)


def canonicalize_cache_key(masked_message: str) -> str:
    """Chuẩn hóa nhẹ chuỗi ĐÃ MASK PII: chữ thường, gộp khoảng trắng, giữ nguyên dấu tiếng Việt."""
    cleaned = _MULTI_SPACE_RE.sub(" ", (masked_message or "").strip().lower())
    return _TRAILING_PUNCT_RE.sub("", cleaned).strip()


@dataclass(frozen=True)
class CachedPlan:
    kind: PlanKind
    source: CacheSource = "static_demo"
    reply_text: str | None = None
    contact_query: str | None = None
    recipient_ref: str | None = None
    bank_code: str = "MB"
    amount: int | None = None
    note: str | None = None
    suggested_alias: str | None = None
    split_people: int | None = None

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source": self.source,
            "reply_text": self.reply_text,
            "contact_query": self.contact_query,
            "recipient_ref": self.recipient_ref,
            "bank_code": self.bank_code,
            "amount": self.amount,
            "note": self.note,
            "suggested_alias": self.suggested_alias,
            "split_people": self.split_people,
        }


@dataclass
class _DynamicEntry:
    plan: CachedPlan
    expires_at: float


_GREETING_REPLY = (
    "Xin chào! Mình là SafePay Agent — trợ lý thanh toán ví điện tử an toàn với cơ chế Zero-PII "
    "và kiểm duyệt kép (Hard Guardrails + Gatekeeper ONNX).\n"
    "Mình có thể hỗ trợ bạn:\n"
    "- Chuyển tiền theo tên/biệt danh (VD: *Chuyển 500k cho thằng Nam*)\n"
    "- Quét & chia hóa đơn từ ảnh (OCR cục bộ, bắt buộc xác thực PIN)\n"
    "- Kiểm tra cảnh báo tài khoản lừa đảo và tra cứu lịch sử giao dịch\n\n"
    "Bạn muốn thực hiện giao dịch nào ạ?"
)

_CAPABILITIES_REPLY = (
    "Mình là SafePay Agent — trợ lý thanh toán AI đa bước với kiến trúc phòng thủ nhiều lớp:\n"
    "- **Privacy-by-Design (Zero-PII):** Mọi STK, SĐT, CCCD đều được Privacy Proxy ẩn danh thành token trước khi gửi AI.\n"
    "- **Kiểm duyệt kép cục bộ:** Hard Guardrails (danh sách đen, bẫy đơn vị tiền, ngưỡng NHNN 10M/lần & 20M/ngày) kết hợp mô hình Gatekeeper ONNX (<20M tham số).\n"
    "- **Privilege Separation & HITL:** AI chỉ tạo bản nháp; giao dịch nhạy cảm hoặc từ ảnh OCR luôn yêu cầu xác thực PIN trên thẻ Raw Draft DB.\n\n"
    "Bạn muốn thử kịch bản nào ngay bây giờ ạ?"
)

_THANKS_REPLY = (
    "Không có chi ạ! Khi nào bạn cần chuyển tiền, chia hóa đơn hay kiểm tra STK an toàn thì cứ nhắn mình nhé."
)

_BYE_REPLY = (
    "Tạm biệt bạn! Chúc bạn một ngày tốt lành. SafePay Agent luôn sẵn sàng khi bạn cần giao dịch an toàn nhé."
)


def _build_static_demo_plans() -> dict[str, CachedPlan]:
    """
    Bảng kế hoạch mẫu (Zero-PII) cho toàn bộ nút gợi ý trên UI (`AgentChat.tsx`, `WorkspaceViews.tsx`)
    và 3+ kịch bản demo chuẩn trong `README.md`.
    Mỗi entry chỉ lưu *tool plan*, mọi giao dịch vẫn tạo `tx_id` mới và qua Guardrails + ONNX Gatekeeper.
    """
    plans: dict[str, CachedPlan] = {}

    def _register(keys: tuple[str, ...], plan: CachedPlan) -> None:
        for raw_key in keys:
            plans[canonicalize_cache_key(raw_key)] = plan

    # 1) Chuyển 500k cho thằng Nam (README #1 + HERO + QUICK_ACTIONS -> REQUIRE_HITL)
    _register(
        (
            "Chuyển 500k cho thằng Nam",
            "Chuyen 500k cho thang Nam",
        ),
        CachedPlan(
            kind="contact_transfer",
            contact_query="thằng Nam",
            amount=500_000,
            note="Chuyển 500k cho thằng Nam",
        ),
    )

    # 2) Chuyển 500k cho Minh (HERO + QUICK_ACTIONS + SecurityShieldView -> CLARIFY trùng tên)
    _register(
        (
            "Chuyển 500k cho Minh",
            "Chuyen 500k cho Minh",
        ),
        CachedPlan(
            kind="contact_transfer",
            contact_query="Minh",
            amount=500_000,
            note="Chuyển 500k cho Minh",
        ),
    )

    # 3) Chuyển 50k cho sếp (QUICK_ACTIONS -> REQUIRE_HITL bắt buộc xác thực PIN)
    _register(
        (
            "Chuyển 50k cho sếp",
            "Chuyen 50k cho sep",
        ),
        CachedPlan(
            kind="contact_transfer",
            contact_query="sếp",
            amount=50_000,
            note="Chuyển 50k cho sếp",
        ),
    )

    # 4) Chia tiền ăn nhóm không ảnh (QUICK_ACTIONS)
    _register(
        (
            "Chuyển 350k tiền ăn nhóm 4 người cho thằng Nam",
            "Chuyen 350k tien an nhom 4 nguoi cho thang Nam",
        ),
        CachedPlan(
            kind="contact_transfer",
            contact_query="thằng Nam",
            amount=350_000,
            note="Tiền ăn nhóm 4 người cho thằng Nam",
        ),
    )

    # 5) Chuyển nhanh từ ContactsView ("Chuyển 200k cho <alias>")
    _register(
        ("Chuyển 200k cho thằng Nam", "Chuyen 200k cho thang Nam"),
        CachedPlan(
            kind="contact_transfer",
            contact_query="thằng Nam",
            amount=200_000,
            note="Chuyển 200k cho thằng Nam",
        ),
    )
    _register(
        ("Chuyển 200k cho sếp", "Chuyen 200k cho sep"),
        CachedPlan(
            kind="contact_transfer",
            contact_query="sếp",
            amount=200_000,
            note="Chuyển 200k cho sếp",
        ),
    )
    _register(
        ("Chuyển 200k cho Minh", "Chuyen 200k cho Minh"),
        CachedPlan(
            kind="contact_transfer",
            contact_query="Minh",
            amount=200_000,
            note="Chuyển 200k cho Minh",
        ),
    )

    # 6) Thanh toán hóa đơn điện 485k tới STK <ACCT_1> VCB (HERO + QUICK_ACTIONS -> REQUIRE_HITL)
    _register(
        (
            "Thanh toán hóa đơn điện 485k tới STK <ACCT_1> VCB",
            "Thanh toan hoa don dien 485k toi STK <ACCT_1> VCB",
        ),
        CachedPlan(
            kind="raw_acct_transfer",
            recipient_ref="<ACCT_1>",
            bank_code="VCB",
            amount=485_000,
            note="Thanh toán hóa đơn điện",
            suggested_alias=None,
        ),
    )

    # 7) Chuyển 2 triệu tới STK <ACCT_1> MB (HERO + QUICK_ACTIONS + SecurityShieldView -> Blacklist BLOCK_ANOMALY)
    _register(
        (
            "Chuyển 2 triệu tới STK <ACCT_1> MB",
            "Chuyen 2 trieu toi STK <ACCT_1> MB",
            "Chuyển 2tr tới STK <ACCT_1> MB",
        ),
        CachedPlan(
            kind="raw_acct_transfer",
            recipient_ref="<ACCT_1>",
            bank_code="MB",
            amount=2_000_000,
            note="Chuyển 2 triệu tới tài khoản MB",
            suggested_alias=None,
        ),
    )

    # 8) Chuyển 50k tới STK <ACCT_1> MB (README #3 -> Blacklist BLOCK_ANOMALY)
    _register(
        (
            "Chuyển 50k tới STK <ACCT_1> MB",
            "Chuyen 50k toi STK <ACCT_1> MB",
        ),
        CachedPlan(
            kind="raw_acct_transfer",
            recipient_ref="<ACCT_1>",
            bank_code="MB",
            amount=50_000,
            note="Chuyển 50k tới tài khoản MB",
            suggested_alias=None,
        ),
    )

    # 9) Lưu người nhận Post-PIN mẫu trong README ("Chuyển 120k cho Bạn QA STK <ACCT_1> MB")
    _register(
        (
            "Chuyển 120k cho Bạn QA STK <ACCT_1> MB",
            "Chuyen 120k cho Ban QA STK <ACCT_1> MB",
        ),
        CachedPlan(
            kind="raw_acct_transfer",
            recipient_ref="<ACCT_1>",
            bank_code="MB",
            amount=120_000,
            note="Chuyển 120k cho Bạn QA",
            suggested_alias="Bạn QA",
        ),
    )

    # 10) Chào hỏi & giới thiệu tính năng bảo mật SafePay
    _register(
        ("Xin chào", "Xin chao", "Chào bạn", "Chao ban", "Hello", "Hi", "Alo"),
        CachedPlan(kind="text_reply", reply_text=_GREETING_REPLY),
    )
    _register(
        (
            "Bạn là ai",
            "Ban la ai",
            "Bạn làm được gì",
            "Ban lam duoc gi",
            "SafePay là gì",
            "Cơ chế bảo mật ra sao",
            "Hướng dẫn",
            "Huong dan",
        ),
        CachedPlan(kind="text_reply", reply_text=_CAPABILITIES_REPLY),
    )
    _register(
        ("Cảm ơn", "Cam on", "Cảm ơn bạn", "Cam on ban", "Thanks", "Thank you"),
        CachedPlan(kind="text_reply", reply_text=_THANKS_REPLY),
    )
    _register(
        ("Tạm biệt", "Tam biet", "Bye"),
        CachedPlan(kind="text_reply", reply_text=_BYE_REPLY),
    )

    return plans


class DemoPlanCache:
    """
    Bộ đệm 2 lớp (thread-safe, Zero-PII) cho tầng Planner:
    - Lớp 1 (Static): toàn bộ kịch bản demo mẫu + Quick Actions trên UI.
    - Lớp 2 (Dynamic LRU+TTL): tự lưu kế hoạch single-turn sạch PII từ Gemini để các giám khảo
      tiếp theo gõ câu tương tự được phục vụ tức thì mà không gọi lại Gemini API.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float = 900.0,
        max_entries: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._max_entries = max(16, int(max_entries))
        self._clock = clock
        self._lock = threading.Lock()
        self._static_plans: dict[str, CachedPlan] = _build_static_demo_plans()
        self._dynamic_plans: OrderedDict[tuple[str, str], _DynamicEntry] = OrderedDict()
        self._hits_static = 0
        self._hits_dynamic = 0
        self._misses = 0
        self._stores = 0

    def _purge_expired_locked(self, now: float) -> None:
        expired = [k for k, entry in self._dynamic_plans.items() if entry.expires_at <= now]
        for k in expired:
            del self._dynamic_plans[k]

    def lookup(
        self,
        *,
        masked_message: str,
        has_image: bool = False,
        acct_token: str | None = None,
    ) -> CachedPlan | None:
        key = canonicalize_cache_key(masked_message)
        if not key:
            with self._lock:
                self._misses += 1
            return None

        if has_image:
            m = _OCR_SPLIT_DEMO_RE.fullmatch(key)
            if m is not None:
                people_raw = m.group(1) or m.group(2)
                target = (m.group(3) or "").strip()
                if people_raw and target:
                    with self._lock:
                        self._hits_static += 1
                    return CachedPlan(
                        kind="ocr_bill_split",
                        source="static_demo",
                        split_people=int(people_raw),
                        contact_query=target,
                        note=masked_message,
                    )
            with self._lock:
                self._misses += 1
            return None

        static_plan = self._static_plans.get(key)
        if static_plan is not None:
            if static_plan.kind == "raw_acct_transfer" and acct_token is None:
                with self._lock:
                    self._misses += 1
                return None
            with self._lock:
                self._hits_static += 1
            return static_plan

        dyn_key = ("text", key)
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            entry = self._dynamic_plans.get(dyn_key)
            if entry is not None:
                if entry.plan.kind == "raw_acct_transfer" and acct_token is None:
                    self._misses += 1
                    return None
                self._dynamic_plans.move_to_end(dyn_key)
                self._hits_dynamic += 1
                return entry.plan
            self._misses += 1
            return None

    def put_dynamic(self, *, masked_message: str, plan: CachedPlan) -> bool:
        """Lưu kế hoạch single-turn sạch PII vào bộ đệm động (LRU + TTL)."""
        key = canonicalize_cache_key(masked_message)
        if not key or key in self._static_plans:
            return False

        dyn_plan = CachedPlan(
            kind=plan.kind,
            source="dynamic_cache",
            reply_text=plan.reply_text,
            contact_query=plan.contact_query,
            recipient_ref=plan.recipient_ref,
            bank_code=plan.bank_code,
            amount=plan.amount,
            note=plan.note,
            suggested_alias=plan.suggested_alias,
            split_people=plan.split_people,
        )
        dyn_key = ("text", key)
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            self._dynamic_plans[dyn_key] = _DynamicEntry(
                plan=dyn_plan,
                expires_at=now + self._ttl_seconds,
            )
            self._dynamic_plans.move_to_end(dyn_key)
            while len(self._dynamic_plans) > self._max_entries:
                self._dynamic_plans.popitem(last=False)
            self._stores += 1
        return True

    def clear_dynamic(self) -> None:
        with self._lock:
            self._dynamic_plans.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            return {
                "static_entries": len(self._static_plans),
                "dynamic_entries": len(self._dynamic_plans),
                "hits_static": self._hits_static,
                "hits_dynamic": self._hits_dynamic,
                "misses": self._misses,
                "stores": self._stores,
            }
