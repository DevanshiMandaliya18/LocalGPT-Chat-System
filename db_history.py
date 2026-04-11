import sqlite3
from datetime import datetime, timezone

def init_history_db(db_path: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS upload_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
def load_chat_history(db_path: str, user_email: str) -> list[dict]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT question, answer
            FROM chat_history
            WHERE user_email = ?
            ORDER BY id ASC
            """,
            (user_email,),
        ).fetchall()
    return [{"question": q, "answer": a} for q, a in rows]
def load_upload_history(db_path: str, user_email: str) -> list[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT filename
            FROM upload_history
            WHERE user_email = ?
            ORDER BY id ASC
            """,
            (user_email,),
        ).fetchall()
    return [name for (name,) in rows]
def add_chat_entry(db_path: str, user_email: str, question: str, answer: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_history (user_email, question, answer, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_email, question, answer, datetime.now(timezone.utc).isoformat()),
        )
def add_upload_entry(db_path: str, user_email: str, filename: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO upload_history (user_email, filename, created_at)
            VALUES (?, ?, ?)
            """,
            (user_email, filename, datetime.now(timezone.utc).isoformat()),
        )
def clear_user_history(db_path: str, user_email: str) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "DELETE FROM chat_history WHERE user_email = ?",
            (user_email,),
        )
        conn.execute(
            "DELETE FROM upload_history WHERE user_email = ?",
            (user_email,),
        )
