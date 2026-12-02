"""
conversation_memory.py — Bộ nhớ hội thoại nhiều lượt Zero-PII lưu tạm trong RAM.

Nguyên tắc bảo mật:
- Chỉ lưu nội dung đã qua PrivacyGuard (0% PII thô).
- Không bao giờ lưu văn bản trích từ OCR hóa đơn (`masked_ocr_text`) để tránh Prompt Injection lan sang lượt sau.
- Có TTL tự hết hạn (mặc định 300s) và giới hạn số lượt (sliding window).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Callable

from app.wallet.privacy_proxy import DEFAULT_TTL_SECONDS


@dataclass
class ConversationState:
    messages: list[dict[str, str]] = field(default_factory=list)
    pending_recipient_query: str | None = None
    pending_acct_token: str | None = None
    pending_bank_code: str | None = None
    pending_suggested_alias: str | None = None
    resolved_contact_id: str | None = None
    pending_session_id: str | None = None
    awaiting_amount: bool = False
    awaiting_contact_choice: bool = False
    pending_confirm_transfer: bool = False
    pending_confirm_amount: int | None = None
    last_draft_contact_id: str | None = None
    expires_at: float = 0.0


class ConversationMemoryStore:
    """Lưu lịch sử hội thoại Zero-PII & slot chờ bổ sung theo conversation key trong RAM."""

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_turns: int = 8,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_turns = max(1, max_turns)
        self._clock = clock
        self._lock = threading.Lock()
        self._items: dict[str, ConversationState] = {}

    def _purge(self) -> None:
        now = self._clock()
        expired = [k for k, v in self._items.items() if v.expires_at <= now]
        for k in expired:
            del self._items[k]

    def get_history(self, conv_key: str) -> list[dict[str, str]]:
        with self._lock:
            self._purge()
            st = self._items.get(conv_key)
            if st is None:
                return []
            return [dict(m) for m in st.messages]

    def get_meta(self, conv_key: str) -> ConversationState | None:
        with self._lock:
            self._purge()
            st = self._items.get(conv_key)
            if st is None:
                return None
            return ConversationState(
                messages=[dict(m) for m in st.messages],
                pending_recipient_query=st.pending_recipient_query,
                pending_acct_token=st.pending_acct_token,
                pending_bank_code=st.pending_bank_code,
                pending_suggested_alias=st.pending_suggested_alias,
                resolved_contact_id=st.resolved_contact_id,
                pending_session_id=st.pending_session_id,
                awaiting_amount=st.awaiting_amount,
                awaiting_contact_choice=st.awaiting_contact_choice,
                pending_confirm_transfer=st.pending_confirm_transfer,
                pending_confirm_amount=st.pending_confirm_amount,
                last_draft_contact_id=st.last_draft_contact_id,
                expires_at=st.expires_at,
            )

    def append_turn(
        self,
        conv_key: str,
        *,
        user_text: str,
        model_text: str,
        awaiting_amount: bool = False,
        awaiting_contact_choice: bool = False,
        pending_recipient_query: str | None = None,
        pending_acct_token: str | None = None,
        pending_bank_code: str | None = None,
        pending_suggested_alias: str | None = None,
        resolved_contact_id: str | None = None,
        pending_session_id: str | None = None,
        pending_confirm_transfer: bool = False,
        pending_confirm_amount: int | None = None,
        last_draft_contact_id: str | None = None,
        update_last_draft_contact: bool = False,
        clear_pending: bool = False,
    ) -> None:
        with self._lock:
            self._purge()
            st = self._items.get(conv_key)
            if st is None:
                st = ConversationState()
                self._items[conv_key] = st

            if user_text:
                st.messages.append({"role": "user", "text": user_text})
            if model_text:
                st.messages.append({"role": "model", "text": model_text})

            max_msgs = self._max_turns * 2
            if len(st.messages) > max_msgs:
                st.messages = st.messages[-max_msgs:]

            if clear_pending:
                st.awaiting_amount = False
                st.awaiting_contact_choice = False
                st.pending_recipient_query = None
                st.pending_acct_token = None
                st.pending_bank_code = None
                st.pending_suggested_alias = None
                st.resolved_contact_id = None
                st.pending_session_id = None
                st.pending_confirm_transfer = False
                st.pending_confirm_amount = None
            else:
                st.awaiting_amount = awaiting_amount
                st.awaiting_contact_choice = awaiting_contact_choice
                st.pending_recipient_query = pending_recipient_query
                st.pending_acct_token = pending_acct_token
                st.pending_bank_code = pending_bank_code
                st.pending_suggested_alias = pending_suggested_alias
                st.resolved_contact_id = resolved_contact_id
                st.pending_session_id = pending_session_id
                st.pending_confirm_transfer = pending_confirm_transfer
                st.pending_confirm_amount = pending_confirm_amount

            if update_last_draft_contact:
                st.last_draft_contact_id = last_draft_contact_id

            st.expires_at = self._clock() + self._ttl_seconds

    def clear(self, conv_key: str) -> None:
        with self._lock:
            self._items.pop(conv_key, None)

    def clear_user(self, user_id: str) -> None:
        prefix = f"{user_id}:"
        with self._lock:
            keys = [k for k in self._items if k.startswith(prefix)]
            for k in keys:
                del self._items[k]
