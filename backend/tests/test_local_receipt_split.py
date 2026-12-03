"""Regression tests for the explicit, offline receipt-split flow."""
import base64
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from app.orchestrator.ocr import _group_ocr_boxes_into_lines, parse_receipt_hints
from app.wallet.api import create_app
from app.wallet.currency_parser import parse_currency

RECEIPT = Path(__file__).resolve().parents[2] / "qa/receipts/ocr-006.png"


def test_local_ocr_split_uses_receipt_total_and_needs_confirmation(tmp_path):
    app = create_app(db_path=str(tmp_path / "wallet.sqlite"), orchestrator_mode="deterministic")
    with TestClient(app) as client:
        data = {
            "user_id": "u_demo",
            "intent_id": str(uuid4()),
            "message": "Chia hóa đơn cho 4 người rồi chuyển cho thằng Nam",
            "image_base64": base64.b64encode(RECEIPT.read_bytes()).decode(),
        }
        response = client.post("/api/chat", json=data)
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["decision"] == "REQUIRE_HITL"
        assert payload["draft"]["amount"] == 100_000
        assert payload["draft"]["source_type"] == "OCR_RECEIPT"
        assert payload["draft"]["suggested_alias"] is None

        repeated = client.post("/api/chat", json=data).json()
        assert repeated["draft"]["tx_id"] == payload["draft"]["tx_id"]
        state = client.get("/api/wallet/state", params={"user_id": "u_demo"}).json()
        assert state["balance"] == 10_000_000

        data["intent_id"] = str(uuid4())
        data["image_base64"] = "invalid base64"
        assert client.post("/api/chat", json=data).status_code == 422


def test_alphanumeric_trip_code_not_parsed_as_currency():
    assert parse_currency("Chuyén: 260618QN-SG4-001").status == "NOT_FOUND"
    assert parse_currency("Nhập: 19/06/2026").status == "NOT_FOUND"


def test_group_ocr_boxes_into_lines_reconstructs_table_rows():
    boxes = [
        [[358.8, 1393.5], [702.1, 1393.5], [702.1, 1454.2], [358.8, 1454.2]],
        [[949.4, 1396.1], [990.4, 1396.1], [990.4, 1452.9], [949.4, 1452.9]],
        [[1436.3, 1389.7], [1659.2, 1389.7], [1659.2, 1460.6], [1436.3, 1460.6]],
        [[339.5, 1503.2], [501.0, 1503.2], [501.0, 1557.4], [339.5, 1557.4]],
        [[531.7, 1499.4], [782.8, 1499.4], [782.8, 1560.0], [531.7, 1560.0]],
        [[1045.5, 1495.5], [1295.3, 1495.5], [1295.3, 1556.1], [1045.5, 1556.1]],
        [[1432.4, 1485.2], [1656.7, 1485.2], [1656.7, 1558.7], [1432.4, 1558.7]],
    ]
    txts = ["TONG CÓNG:", "1", "150.000", "HTTT:", "Cưróc sau", "Thanh toán:", "150.000"]

    rows = _group_ocr_boxes_into_lines(boxes, txts)
    assert rows == [
        "TONG CÓNG:  1  150.000",
        "HTTT:  Cưróc sau  Thanh toán:  150.000",
    ]


def test_parse_receipt_hints_ignores_trip_code_and_extracts_real_total():
    grouped_text = "\n".join(
        [
            "CÔNG TY TNHH CHINH TUÁN TÚ",
            "DH:<ACCT_2>  Chuyén: 260618QN-SG4-001",
            "Nhâp: 19/06/2026",
            "TT  HÀNG HÓA  ĐVT  SL  DON GIÁ  THANH TIÉN",
            "1  1 tx  1  150.000  150.000",
            "TONG CÓNG:  1  150.000",
            "HTTT:  Cưróc sau  Thanh toán:  150.000",
        ]
    )
    hints = parse_receipt_hints(grouped_text, require_total_label=False)
    assert hints["detected_total_vnd"] == 150_000

    split_text = "\n".join(
        [
            "DH:<ACCT_2>",
            "Chuyén: 260618QN-SG4-001",
            "TONG CÓNG:",
            "1",
            "150.000",
            "HTTT:",
            "Cưróc sau",
            "Thanh toán:",
            "150.000",
        ]
    )
    split_hints = parse_receipt_hints(split_text, require_total_label=False)
    assert split_hints["detected_total_vnd"] == 150_000

