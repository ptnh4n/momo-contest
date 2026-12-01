"""
connection.py — SQLite connection factory cho SafePay Agent.

Quy tắc:
- Mỗi kết nối phải bật: foreign_keys=ON, WAL journal, busy_timeout=5000.
- isolation_level=None để tự điều khiển BEGIN IMMEDIATE / COMMIT / ROLLBACK.
- row_factory = sqlite3.Row để truy cập cột theo tên.
- Thời gian: luôn dùng 'YYYY-MM-DD HH:MM:SS' (UTC), khớp CURRENT_TIMESTAMP của SQLite.
  Không dùng datetime.isoformat() (có chữ 'T') để tránh lỗi so sánh chuỗi.
"""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------
_DEFAULT_DB_PATH = "./safepay.db"
_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def get_db_path() -> str:
    return os.environ.get("SAFEPAY_DB_PATH", _DEFAULT_DB_PATH)


# ---------------------------------------------------------------------------
# Factory kết nối
# ---------------------------------------------------------------------------
def get_conn(db_path: str | None = None) -> sqlite3.Connection:
    """
    Mở và trả về một kết nối SQLite đã cấu hình đầy đủ PRAGMA.
    Người gọi chịu trách nhiệm đóng kết nối.
    """
    path = db_path or get_db_path()
    conn = sqlite3.connect(path, isolation_level=None)  # autocommit off, tự quản transaction
    conn.row_factory = sqlite3.Row
    _apply_pragmas(conn)
    return conn


def _apply_pragmas(conn: sqlite3.Connection) -> None:
    """Áp dụng PRAGMA bắt buộc cho mỗi kết nối."""
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")


# ---------------------------------------------------------------------------
# Context manager: transaction nguyên tử
# ---------------------------------------------------------------------------
@contextmanager
def transaction(conn: sqlite3.Connection):
    """
    Context manager chạy BEGIN IMMEDIATE / COMMIT / ROLLBACK.

    Dùng:
        with transaction(conn):
            conn.execute(...)   # nếu raise → tự ROLLBACK
    """
    conn.execute("BEGIN IMMEDIATE;")
    try:
        yield conn
        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise


def _migrate_drop_legacy_trust_columns(conn: sqlite3.Connection) -> None:
    """
    Tự động dọn cột cũ `users.auto_approve_limit` và `contacts.trust_level`
    nếu mở file SQLite được tạo trước khi bỏ tính năng 'tin cậy'.
    """
    user_cols = {r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
    contact_cols = {r["name"] for r in conn.execute("PRAGMA table_info(contacts)").fetchall()}
    if "auto_approve_limit" not in user_cols and "trust_level" not in contact_cols:
        return

    conn.execute("PRAGMA foreign_keys = OFF;")
    try:
        conn.execute("BEGIN IMMEDIATE;")
        if "auto_approve_limit" in user_cols:
            conn.execute(
                """
                CREATE TABLE users_new (
                    user_id             TEXT PRIMARY KEY,
                    full_name           TEXT NOT NULL,
                    balance             INTEGER NOT NULL DEFAULT 10000000 CHECK (balance >= 0),
                    daily_transferred   INTEGER NOT NULL DEFAULT 0        CHECK (daily_transferred >= 0),
                    pin_hash            TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO users_new (user_id, full_name, balance, daily_transferred, pin_hash)
                SELECT user_id, full_name, balance, daily_transferred, pin_hash FROM users
                """
            )
            conn.execute("DROP TABLE users")
            conn.execute("ALTER TABLE users_new RENAME TO users")

        if "trust_level" in contact_cols:
            conn.execute(
                """
                CREATE TABLE contacts_new (
                    contact_id        TEXT PRIMARY KEY,
                    owner_id          TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    full_name         TEXT NOT NULL,
                    account_number    TEXT NOT NULL,
                    bank_code         TEXT NOT NULL,
                    transfer_count    INTEGER NOT NULL DEFAULT 0,
                    avg_amount        INTEGER NOT NULL DEFAULT 0,
                    last_transfer_at  TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                INSERT INTO contacts_new
                    (contact_id, owner_id, full_name, account_number, bank_code,
                     transfer_count, avg_amount, last_transfer_at)
                SELECT contact_id, owner_id, full_name, account_number, bank_code,
                       transfer_count, avg_amount, last_transfer_at
                FROM contacts
                """
            )
            conn.execute("DROP TABLE contacts")
            conn.execute("ALTER TABLE contacts_new RENAME TO contacts")

        conn.execute("COMMIT;")
    except Exception:
        conn.execute("ROLLBACK;")
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")


# ---------------------------------------------------------------------------
# Khởi tạo schema (idempotent — dùng CREATE TABLE IF NOT EXISTS)
# ---------------------------------------------------------------------------
def init_db(db_path: str | None = None) -> None:
    """
    Chạy schema.sql lên DB. An toàn gọi nhiều lần (idempotent).
    """
    path = db_path or get_db_path()
    sql = _SCHEMA_PATH.read_text(encoding="utf-8")
    conn = get_conn(path)
    try:
        # Chạy từng statement riêng lẻ (executescript tắt FK check tạm thời)
        # Thay bằng executescript nhưng bật lại FK sau
        conn.executescript(sql)
        # executescript tự COMMIT; bật lại FK (executescript tắt FK tạm)
        _apply_pragmas(conn)
        _migrate_drop_legacy_trust_columns(conn)
        _apply_pragmas(conn)
    finally:
        conn.close()
