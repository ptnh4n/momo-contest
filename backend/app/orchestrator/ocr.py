"""
ocr.py — Dịch vụ OCR hóa đơn 100% cục bộ (RapidOCR + PrivacyGuard).

Nguyên tắc bảo mật:
- Ảnh base64 chỉ lưu tạm trong RAM (`ImageStagingStore`, TTL 300s), KHÔNG lưu đĩa.
- Trích xuất chữ trên Backend bằng RapidOCR -> lập tức mask qua `PrivacyGuard`
  -> chỉ trả văn bản đã mask (`<ACCT_k>`, `<PHONE_k>`, `<CCCD_k>`) cho Gemini.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import gc
import io
import os
import re
import threading
import time
from typing import Any, Callable
import unicodedata
from uuid import uuid4

from app.core.text_norm import normalize_text
from app.orchestrator.privacy_guard import PrivacyGuard
from app.wallet.currency_parser import parse_currency
from app.wallet.privacy_proxy import DEFAULT_TTL_SECONDS

_DATA_URL_PREFIX_RE = re.compile(r"^data:image/[^;]+;base64,", re.IGNORECASE)
_ACCT_TOKEN_RE = re.compile(r"<ACCT_\d+>")
_PLACEHOLDER_RE = re.compile(r"<(?:ACCT|PHONE|CCCD)_\d+>", re.IGNORECASE)
_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_ALNUM_CODE_RE = re.compile(
    r"\b(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]+\b"
)
_FORMATTED_OR_EXPLICIT_RE = re.compile(
    r"(?<!\d)(?:"
    r"\d+\s*(?:tr|triệu|trieu)\s*\d{1,3}\b"
    r"|\d+(?:[.,]\d+)?\s*(?:tr|triệu|trieu)\b"
    r"|\d+(?:[.,]\d+)?\s*(?:k|nghìn|nghin|ngàn|ngan)\b"
    r"|(?:\d{1,3}(?:[.,]\d{3})+|\d+)\s*(?:vnđ|vnd|đồng|dong|đ|d)\b"
    r"|\d{1,3}(?:\.\d{3})+(?!\d)"
    r"|\d{1,3}(?:,\d{3})+(?!\d)"
    r")",
    re.IGNORECASE,
)
_BARE_INT_RE = re.compile(r"(?<![A-Za-z0-9_/\\-])(\d{1,7})(?![A-Za-z0-9_/\\-])")

_PRIORITY_1_TOTAL_LABELS: tuple[str, ...] = (
    "tong thanh toan",
    "can thanh toan",
    "tong cong",
    "tong tien",
    "phai tra",
    "thanh toan",
    "grand total",
    "amount due",
    "total",
)
_PRIORITY_2_TOTAL_LABELS: tuple[str, ...] = (
    "thanh tien",
    "cong tien hang",
    "tam tinh",
    "subtotal",
)
_METADATA_LINE_LABELS: tuple[str, ...] = (
    "dh:",
    "ma don",
    "chuyen:",
    "sdt",
    "dt:",
    "ngay",
    "gio",
    "httt:",
    "khach gui",
    "khach nhan",
    "hang hoa",
    "don gia",
)

_BANK_ALIASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:vietcombank|vcb)\b", re.IGNORECASE), "VCB"),
    (re.compile(r"\b(?:techcombank|tcb)\b", re.IGNORECASE), "TCB"),
    (re.compile(r"\b(?:mbbank|mb\s*bank|mb)\b", re.IGNORECASE), "MB"),
    (re.compile(r"\b(?:acb)\b", re.IGNORECASE), "ACB"),
    (re.compile(r"\b(?:bidv)\b", re.IGNORECASE), "BIDV"),
    (re.compile(r"\b(?:vietinbank|vtb)\b", re.IGNORECASE), "VTB"),
    (re.compile(r"\b(?:tpbank|tpb)\b", re.IGNORECASE), "TPB"),
    (re.compile(r"\b(?:vpbank|vpb)\b", re.IGNORECASE), "VPB"),
    (re.compile(r"\b(?:sacombank|stb)\b", re.IGNORECASE), "STB"),
    (re.compile(r"\b(?:vib)\b", re.IGNORECASE), "VIB"),
    (re.compile(r"\b(?:momo)\b", re.IGNORECASE), "MOMO"),
)


@dataclass
class _StagedImage:
    user_id: str
    image_bytes: bytes
    expires_at: float


class ImageStagingStore:
    """Lưu tạm bytes ảnh hóa đơn trong RAM theo TTL (không ghi xuống đĩa)."""

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._items: dict[str, _StagedImage] = {}

    def _purge(self) -> None:
        now = self._clock()
        expired = [k for k, v in self._items.items() if v.expires_at <= now]
        for k in expired:
            del self._items[k]

    def put(self, user_id: str, image_bytes: bytes) -> str:
        image_id = f"img_{uuid4().hex[:12]}"
        with self._lock:
            self._purge()
            self._items[image_id] = _StagedImage(
                user_id=user_id,
                image_bytes=image_bytes,
                expires_at=self._clock() + self._ttl_seconds,
            )
        return image_id

    def get(self, image_id: str, user_id: str) -> bytes | None:
        with self._lock:
            self._purge()
            item = self._items.get(image_id)
            if item is None or item.user_id != user_id:
                return None
            return item.image_bytes


def decode_base64_image(image_base64: str) -> bytes:
    """Giải mã chuỗi base64 (hỗ trợ cả `data:image/...;base64,...`)."""
    raw = (image_base64 or "").strip()
    if not raw:
        raise ValueError("Chuỗi image_base64 rỗng.")
    raw = _DATA_URL_PREFIX_RE.sub("", raw)
    try:
        data = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError("Chuỗi image_base64 không hợp lệ.") from exc
    if not data:
        raise ValueError("Dữ liệu ảnh sau giải mã rỗng.")
    return data


_ocr_lock = threading.Lock()
_ocr_engine: Any = None


def _get_ocr_max_side() -> int:
    raw = os.environ.get("SAFEPAY_OCR_MAX_SIDE", "1280").strip()
    try:
        return max(512, int(raw))
    except ValueError:
        return 1280


def _get_ocr_threads() -> int:
    raw = os.environ.get("SAFEPAY_OCR_THREADS", "2").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


def _prepare_image_bytes(image_bytes: bytes, max_side: int) -> bytes:
    """Chuẩn hóa hướng EXIF và thu nhỏ ảnh quá lớn để giữ Peak RAM thấp khi OCR."""
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(image_bytes)) as img:
            exif = img.getexif()
            orientation = exif.get(0x0112, 1) if exif is not None else 1
            needs_transpose = orientation not in (None, 1)
            needs_resize = max(img.size) > max_side
            if not needs_transpose and not needs_resize:
                return image_bytes

            prepared = ImageOps.exif_transpose(img) if needs_transpose else img
            if max(prepared.size) > max_side:
                prepared = prepared.copy()
                prepared.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            if prepared.mode != "RGB":
                prepared = prepared.convert("RGB")
            buf = io.BytesIO()
            prepared.save(buf, format="JPEG", quality=90)
            return buf.getvalue()
    except Exception:
        return image_bytes


def _get_rapidocr_engine() -> Any:
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    with _ocr_lock:
        if _ocr_engine is None:
            from rapidocr import RapidOCR

            max_side = _get_ocr_max_side()
            threads = _get_ocr_threads()
            _ocr_engine = RapidOCR(
                params={
                    "Global.use_cls": False,
                    "Global.max_side_len": max_side,
                    "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                    "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                    "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
                    "Rec.rec_batch_num": 2,
                }
            )
    return _ocr_engine


@dataclass
class _OcrBoxItem:
    x_min: float
    y_mid: float
    height: float
    text: str


def _group_ocr_boxes_into_lines(boxes: Any, txts: Any) -> list[str]:
    """Nhóm các box OCR cùng hàng ngang theo tọa độ (y, x) để giữ nguyên bảng hóa đơn."""
    if not txts:
        return []

    flat_lines = [str(line).strip() for line in txts if str(line).strip()]
    if boxes is None:
        return flat_lines

    try:
        if len(boxes) != len(txts):
            return flat_lines
    except TypeError:
        return flat_lines

    items: list[_OcrBoxItem] = []
    try:
        for box, raw_txt in zip(boxes, txts):
            text = str(raw_txt).strip()
            if not text:
                continue
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            if not xs or not ys:
                return flat_lines
            y_min, y_max = min(ys), max(ys)
            items.append(
                _OcrBoxItem(
                    x_min=min(xs),
                    y_mid=(y_min + y_max) / 2.0,
                    height=max(1.0, y_max - y_min),
                    text=text,
                )
            )
    except (TypeError, ValueError, IndexError):
        return flat_lines

    if not items:
        return []

    items.sort(key=lambda it: (it.y_mid, it.x_min))
    rows: list[list[_OcrBoxItem]] = []
    row_y_mids: list[float] = []
    row_avg_heights: list[float] = []

    for item in items:
        if rows:
            threshold = 0.5 * max(row_avg_heights[-1], item.height)
            if abs(item.y_mid - row_y_mids[-1]) <= threshold:
                rows[-1].append(item)
                n = len(rows[-1])
                row_y_mids[-1] = sum(it.y_mid for it in rows[-1]) / n
                row_avg_heights[-1] = sum(it.height for it in rows[-1]) / n
                continue
        rows.append([item])
        row_y_mids.append(item.y_mid)
        row_avg_heights.append(item.height)

    grouped: list[str] = []
    for row in rows:
        row.sort(key=lambda it: it.x_min)
        joined = "  ".join(it.text for it in row).strip()
        if joined:
            grouped.append(joined)
    return grouped


def run_rapidocr_bytes(image_bytes: bytes) -> tuple[str, list[str], float]:
    """Chạy RapidOCR cục bộ trên bytes ảnh, trả về (text_gộp, các_dòng, latency_ms)."""
    prepared_bytes = _prepare_image_bytes(image_bytes, max_side=_get_ocr_max_side())
    engine = _get_rapidocr_engine()
    t0 = time.perf_counter()
    out = engine(prepared_bytes, use_cls=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    txts = getattr(out, "txts", None)
    boxes = getattr(out, "boxes", None)
    lines = _group_ocr_boxes_into_lines(boxes, txts)
    gc.collect()
    return "\n".join(lines), lines, elapsed_ms


def _strip_accents_1to1(text: str) -> str:
    """Bỏ dấu từng ký tự nhưng giữ nguyên độ dài chuỗi để cắt đúng vị trí sau nhãn."""
    out_chars: list[str] = []
    for ch in text:
        low = ch.lower().replace("đ", "d")
        decomposed = unicodedata.normalize("NFD", low)
        base = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
        out_chars.append(base[0] if base else " ")
    return "".join(out_chars)


def _extract_line_amounts(line: str) -> tuple[list[int], list[int]]:
    """
    Trích các số tiền trên 1 dòng theo thứ tự trái -> phải:
    - formatted_or_explicit: có đơn vị (k/tr/đ/vnd) hoặc phân cách hàng nghìn (150.000)
    - bare_amounts: số nguyên trần >= 10_000 đã loại mã đơn/chuyến & ngày tháng
    """
    cleaned = _PLACEHOLDER_RE.sub(" ", line or "")
    cleaned = _DATE_RE.sub(" ", cleaned)

    formatted_or_explicit: list[int] = []
    masked_spans = list(cleaned)
    for m in _FORMATTED_OR_EXPLICIT_RE.finditer(cleaned):
        if m.end() < len(cleaned) and cleaned[m.end()] in "-_/":
            continue
        cur = parse_currency(m.group(0))
        if cur.status == "OK" and cur.amount is not None and cur.amount > 0:
            formatted_or_explicit.append(cur.amount)
            for idx in range(m.start(), m.end()):
                masked_spans[idx] = " "

    bare_source = _ALNUM_CODE_RE.sub(" ", "".join(masked_spans))
    bare_amounts: list[int] = []
    for m in _BARE_INT_RE.finditer(bare_source):
        val = int(m.group(1))
        if val >= 10_000:
            bare_amounts.append(val)

    return formatted_or_explicit, bare_amounts


def _find_total_label_end(line: str, labels: tuple[str, ...]) -> int | None:
    norm_1to1 = _strip_accents_1to1(line)
    best_end: int | None = None
    for lbl in labels:
        pat = r"\b" + re.escape(lbl).replace(r"\ ", r"\s+") + r"\b"
        for m in re.finditer(pat, norm_1to1):
            if best_end is None or m.end() > best_end:
                best_end = m.end()
    return best_end


def _is_metadata_line(line: str) -> bool:
    norm = normalize_text(line)
    return any(lbl in norm for lbl in _METADATA_LINE_LABELS)


def _pick_amount_for_label_line(
    lines: list[str],
    idx: int,
    label_end: int,
    *,
    allow_next_line_peek: bool,
) -> int | None:
    after_label = lines[idx][label_end:]
    fmt_after, bare_after = _extract_line_amounts(after_label)
    if fmt_after:
        return fmt_after[-1]
    if bare_after:
        return bare_after[-1]

    fmt_line, bare_line = _extract_line_amounts(lines[idx])
    if fmt_line:
        return fmt_line[-1]
    if bare_line:
        return bare_line[-1]

    if allow_next_line_peek and idx + 1 < len(lines):
        next_line = lines[idx + 1]
        if not _is_metadata_line(next_line):
            fmt_next, bare_next = _extract_line_amounts(next_line)
            if fmt_next:
                return fmt_next[-1]
            if bare_next:
                return bare_next[-1]
    return None


def parse_receipt_hints(masked_text: str, *, require_total_label: bool = False) -> dict[str, Any]:
    """Trích gợi ý có cấu trúc từ văn bản hóa đơn ĐÃ ĐƯỢC MASK PII."""
    account_tokens = list(dict.fromkeys(_ACCT_TOKEN_RE.findall(masked_text)))

    bank_codes: list[str] = []
    for pat, code in _BANK_ALIASES:
        if pat.search(masked_text) and code not in bank_codes:
            bank_codes.append(code)

    lines = [ln.strip() for ln in masked_text.splitlines() if ln.strip()]
    detected_total_vnd: int | None = None

    # Tầng 1: Nhãn tổng thanh toán cuối cùng (ưu tiên match cuối cùng trên hóa đơn)
    for idx, line in enumerate(lines):
        label_end = _find_total_label_end(line, _PRIORITY_1_TOTAL_LABELS)
        if label_end is not None:
            cand = _pick_amount_for_label_line(
                lines, idx, label_end, allow_next_line_peek=True
            )
            if cand is not None:
                detected_total_vnd = cand

    # Tầng 2: Nhãn thành tiền / tạm tính (bỏ qua dòng tiêu đề bảng)
    if detected_total_vnd is None:
        for idx, line in enumerate(lines):
            label_end = _find_total_label_end(line, _PRIORITY_2_TOTAL_LABELS)
            if label_end is not None:
                cand = _pick_amount_for_label_line(
                    lines,
                    idx,
                    label_end,
                    allow_next_line_peek=not _is_metadata_line(line),
                )
                if cand is not None:
                    detected_total_vnd = cand

    # Tầng 3: Fallback nếu hóa đơn không có nhãn tổng (ưu tiên số có định dạng tiền tệ)
    if detected_total_vnd is None and not require_total_label:
        all_formatted: list[int] = []
        all_bare: list[int] = []
        for line in lines:
            if _is_metadata_line(line):
                continue
            fmt, bare = _extract_line_amounts(line)
            all_formatted.extend(fmt)
            all_bare.extend(bare)
        if all_formatted:
            detected_total_vnd = max(all_formatted)
        elif all_bare:
            detected_total_vnd = max(all_bare)

    return {
        "account_tokens": account_tokens,
        "bank_codes": bank_codes,
        "detected_total_vnd": detected_total_vnd,
    }


OcrCallable = Callable[[bytes], tuple[str, list[str], float]]


class OcrReceiptService:
    """Quản lý staging ảnh và chạy OCR cục bộ kèm mask Zero-PII trước khi trả cho LLM."""

    def __init__(
        self,
        privacy_guard: PrivacyGuard,
        image_store: ImageStagingStore | None = None,
        ocr_fn: OcrCallable | None = None,
    ) -> None:
        self.privacy_guard = privacy_guard
        self.image_store = image_store or ImageStagingStore()
        self._ocr_fn = ocr_fn or run_rapidocr_bytes

    def stage_image(self, user_id: str, image_base64: str) -> str:
        image_bytes = decode_base64_image(image_base64)
        return self.image_store.put(user_id, image_bytes)

    def prewarm(self) -> None:
        """Nạp sẵn RapidOCR engine lúc khởi động (tùy chọn qua SAFEPAY_PREWARM_OCR=1)."""
        if self._ocr_fn is run_rapidocr_bytes:
            _get_rapidocr_engine()

    def parse_receipt(
        self, user_id: str, session_id: str, image_id: str, *, require_total_label: bool = False
    ) -> dict[str, Any]:
        image_bytes = self.image_store.get(image_id, user_id)
        if image_bytes is None:
            return {
                "image_id": image_id,
                "source_type": "OCR_RECEIPT",
                "error": "Không tìm thấy ảnh hóa đơn hoặc phiên ảnh đã hết hạn.",
                "masked_ocr_text": "",
                "account_tokens": [],
                "bank_codes": [],
                "detected_total_vnd": None,
            }

        try:
            raw_text, _lines, elapsed_ms = self._ocr_fn(image_bytes)
        except Exception as exc:
            return {
                "image_id": image_id,
                "source_type": "OCR_RECEIPT",
                "error": f"Không thể đọc nội dung ảnh hóa đơn ({type(exc).__name__}).",
                "masked_ocr_text": "",
                "account_tokens": [],
                "bank_codes": [],
                "detected_total_vnd": None,
            }

        mask_res = self.privacy_guard.mask_text(session_id, raw_text)
        hints = parse_receipt_hints(mask_res.masked_text, require_total_label=require_total_label)
        return {
            "image_id": image_id,
            "source_type": "OCR_RECEIPT",
            "masked_ocr_text": mask_res.masked_text,
            "account_tokens": hints["account_tokens"],
            "bank_codes": hints["bank_codes"],
            "detected_total_vnd": hints["detected_total_vnd"],
            "ocr_latency_ms": round(elapsed_ms, 2),
        }
