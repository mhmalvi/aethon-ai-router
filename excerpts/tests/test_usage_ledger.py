"""Tests for the never-raise, concurrency-safe usage ledger."""
import sqlite3
import threading

import usage_ledger


def _rows():
    with sqlite3.connect(usage_ledger.DB_PATH) as conn:
        return conn.execute("SELECT model, in_tokens, out_tokens, cost_usd FROM usage").fetchall()


def test_log_tokens_writes_a_costed_row():
    # Arrange / Act
    usage_ledger.log_tokens("openrouter", "cloud-flash", "test", in_tokens=1_000_000, out_tokens=0)
    # Assert
    assert _rows() == [("cloud-flash", 1_000_000, 0, 0.10)]


def test_unknown_model_is_logged_at_zero_cost():
    # Arrange / Act
    usage_ledger.log_tokens("x", "never-heard-of-it", "test", in_tokens=5, out_tokens=5)
    # Assert
    assert _rows() == [("never-heard-of-it", 5, 5, 0.0)]


def test_ledger_uses_wal_mode():
    # Arrange
    usage_ledger.log_tokens("local", "task.classify", "test")
    # Act
    with sqlite3.connect(usage_ledger.DB_PATH) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    # Assert
    assert mode == "wal"


def test_logging_never_raises_when_the_ledger_is_unwritable(isolated_ledger, monkeypatch):
    # Arrange: DB path points INSIDE a regular file, so the directory can't exist
    blocker = isolated_ledger / "blocker"
    blocker.write_text("x")
    monkeypatch.setattr(usage_ledger, "DB_PATH", str(blocker / "usage.db"))
    # Act: must not raise into the caller
    usage_ledger.log_tokens("local", "task.classify", "test", in_tokens=1)
    # Assert: the failure is noted, not thrown
    assert "insert failed" in (isolated_ledger / "errors.log").read_text()


def test_concurrent_writers_do_not_lose_rows():
    # Arrange
    writers, per_writer = 8, 25

    def write():
        for _ in range(per_writer):
            usage_ledger.log_tokens("local", "task.classify", "test", in_tokens=1)

    threads = [threading.Thread(target=write) for _ in range(writers)]
    # Act
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Assert
    assert len(_rows()) == writers * per_writer


def test_thinking_tokens_count_as_output():
    # Arrange
    resp = {"usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 100,
                              "thoughtsTokenCount": 4000}}
    # Act / Assert
    assert usage_ledger.parse_gemini_usage(resp) == (1200, 4100)
    assert usage_ledger.parse_gemini_usage(None) == (0, 0)
