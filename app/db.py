import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "optimizer.db"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def mask_api_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}{'*' * min(12, len(key) - 8)}{key[-4:]}"


class Database:
    """SQLite persistence for saved LLM APIs, chat logs, and comparison runs."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path or os.getenv("OPTIMIZER_DB_PATH") or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    api_key TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    input_price_per_1m REAL NOT NULL DEFAULT 0.0,
                    output_price_per_1m REAL NOT NULL DEFAULT 0.0,
                    role TEXT NOT NULL DEFAULT 'general',
                    is_default INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    context_text TEXT DEFAULT '',
                    model_id_ref INTEGER,
                    model_name TEXT DEFAULT '',
                    framework_enabled INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    raw_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    cost_saved_usd REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    tokens_per_sec REAL NOT NULL DEFAULT 0.0,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    route_choice TEXT DEFAULT '',
                    pruned_ratio REAL NOT NULL DEFAULT 1.0,
                    trace_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS test_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    model_id INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    cheap_model_name TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'completed',
                    total_cases INTEGER NOT NULL DEFAULT 0,
                    completed_cases INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS test_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    case_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    question TEXT NOT NULL,
                    context_text TEXT NOT NULL,
                    expected_answer TEXT NOT NULL,
                    base_answer TEXT NOT NULL,
                    base_prompt_tokens INTEGER NOT NULL,
                    base_completion_tokens INTEGER NOT NULL,
                    base_total_tokens INTEGER NOT NULL,
                    base_cost_usd REAL NOT NULL,
                    base_latency_ms REAL NOT NULL,
                    base_f1 REAL NOT NULL,
                    fw_answer TEXT NOT NULL,
                    fw_prompt_tokens INTEGER NOT NULL,
                    fw_completion_tokens INTEGER NOT NULL,
                    fw_total_tokens INTEGER NOT NULL,
                    fw_cost_usd REAL NOT NULL,
                    fw_latency_ms REAL NOT NULL,
                    fw_f1 REAL NOT NULL,
                    fw_strategy TEXT NOT NULL,
                    tokens_saved INTEGER NOT NULL,
                    cost_saved_usd REAL NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES test_runs(id) ON DELETE CASCADE
                );
                """
            )

    # --- App Settings ---

    def get_settings(self) -> dict[str, Any]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        raw = {r["key"]: r["value"] for r in rows}
        return {
            "track_cost": raw.get("track_cost", "false").lower() == "true",
        }

    def update_settings(self, data: dict[str, Any]) -> dict[str, Any]:
        with self.connect() as conn:
            if "track_cost" in data:
                val = "true" if data["track_cost"] else "false"
                conn.execute(
                    "INSERT INTO app_settings (key, value) VALUES ('track_cost', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (val,),
                )
        return self.get_settings()

    # --- Models CRUD ---

    def list_models(self, include_secret: bool = False) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY is_default DESC, id DESC"
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["is_default"] = bool(item["is_default"])
            if not include_secret:
                item["api_key_masked"] = mask_api_key(item.pop("api_key"))
            result.append(item)
        return result

    def get_model(self, model_pk: int, include_secret: bool = False) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_pk,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["is_default"] = bool(item["is_default"])
        if not include_secret:
            item["api_key_masked"] = mask_api_key(item.pop("api_key"))
        return item

    def create_model(self, data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            existing_count = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
            is_default = 1 if (data.get("is_default") or existing_count == 0) else 0
            if is_default:
                conn.execute("UPDATE models SET is_default = 0")
            cur = conn.execute(
                """
                INSERT INTO models (
                    name, provider, base_url, api_key, model_id,
                    input_price_per_1m, output_price_per_1m, role, is_default, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["name"].strip(),
                    data["provider"].strip(),
                    data["base_url"].strip().rstrip("/"),
                    data["api_key"].strip(),
                    data["model_id"].strip(),
                    float(data.get("input_price_per_1m", 0.0)),
                    float(data.get("output_price_per_1m", 0.0)),
                    data.get("role", "general"),
                    is_default,
                    now,
                ),
            )
            new_id = cur.lastrowid
        return self.get_model(int(new_id))  # type: ignore[return-value]

    def update_model(self, model_pk: int, data: dict[str, Any]) -> dict[str, Any] | None:
        existing = self.get_model(model_pk, include_secret=True)
        if not existing:
            return None
        api_key = data.get("api_key")
        if not api_key or not api_key.strip():
            api_key = existing["api_key"]
        else:
            api_key = api_key.strip()

        is_default = 1 if data.get("is_default", existing["is_default"]) else 0
        with self.connect() as conn:
            if is_default:
                conn.execute("UPDATE models SET is_default = 0")
            conn.execute(
                """
                UPDATE models SET
                    name = ?, provider = ?, base_url = ?, api_key = ?, model_id = ?,
                    input_price_per_1m = ?, output_price_per_1m = ?, role = ?, is_default = ?
                WHERE id = ?
                """,
                (
                    data.get("name", existing["name"]).strip(),
                    data.get("provider", existing["provider"]).strip(),
                    data.get("base_url", existing["base_url"]).strip().rstrip("/"),
                    api_key,
                    data.get("model_id", existing["model_id"]).strip(),
                    float(data.get("input_price_per_1m", existing["input_price_per_1m"])),
                    float(data.get("output_price_per_1m", existing["output_price_per_1m"])),
                    data.get("role", existing["role"]),
                    is_default,
                    model_pk,
                ),
            )
        return self.get_model(model_pk)

    def set_default_model(self, model_pk: int) -> dict[str, Any] | None:
        if not self.get_model(model_pk):
            return None
        with self.connect() as conn:
            conn.execute("UPDATE models SET is_default = 0")
            conn.execute("UPDATE models SET is_default = 1 WHERE id = ?", (model_pk,))
        return self.get_model(model_pk)

    def delete_model(self, model_pk: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM models WHERE id = ?", (model_pk,))
            if cur.rowcount == 0:
                return False
            has_default = conn.execute(
                "SELECT id FROM models WHERE is_default = 1 LIMIT 1"
            ).fetchone()
            if not has_default:
                first = conn.execute("SELECT id FROM models ORDER BY id DESC LIMIT 1").fetchone()
                if first:
                    conn.execute("UPDATE models SET is_default = 1 WHERE id = ?", (first["id"],))
        return True

    # --- Conversations & Messages ---

    def list_conversations(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count,
                       COALESCE(SUM(m.total_tokens), 0) AS total_tokens,
                       COALESCE(SUM(m.tokens_saved), 0) AS tokens_saved,
                       COALESCE(SUM(m.cost_usd), 0.0) AS total_cost_usd
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def create_conversation(self, title: str = "New Chat") -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
                (title.strip() or "New Chat", now, now),
            )
            conv_id = cur.lastrowid
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def delete_conversation(self, conv_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        return cur.rowcount > 0

    def get_messages(self, conv_id: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conv_id,),
            ).fetchall()
        result = []
        for r in rows:
            item = dict(r)
            item["framework_enabled"] = bool(item["framework_enabled"])
            item["cache_hit"] = bool(item["cache_hit"])
            result.append(item)
        return result

    def add_message(self, data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (
                    conversation_id, role, content, context_text, model_id_ref, model_name,
                    framework_enabled, prompt_tokens, completion_tokens, total_tokens,
                    raw_prompt_tokens, tokens_saved, cost_usd, cost_saved_usd,
                    latency_ms, tokens_per_sec, cache_hit, route_choice, pruned_ratio,
                    trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["conversation_id"],
                    data["role"],
                    data["content"],
                    data.get("context_text", ""),
                    data.get("model_id_ref"),
                    data.get("model_name", ""),
                    1 if data.get("framework_enabled") else 0,
                    int(data.get("prompt_tokens", 0)),
                    int(data.get("completion_tokens", 0)),
                    int(data.get("total_tokens", 0)),
                    int(data.get("raw_prompt_tokens", 0)),
                    int(data.get("tokens_saved", 0)),
                    float(data.get("cost_usd", 0.0)),
                    float(data.get("cost_saved_usd", 0.0)),
                    float(data.get("latency_ms", 0.0)),
                    float(data.get("tokens_per_sec", 0.0)),
                    1 if data.get("cache_hit") else 0,
                    data.get("route_choice", ""),
                    float(data.get("pruned_ratio", 1.0)),
                    data.get("trace_json", "{}"),
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, data["conversation_id"]),
            )
            if data["role"] == "user":
                conv = conn.execute(
                    "SELECT title FROM conversations WHERE id = ?",
                    (data["conversation_id"],),
                ).fetchone()
                if conv and conv["title"] == "New Chat":
                    snippet = data["content"].strip().splitlines()[0][:44]
                    if len(data["content"].strip()) > 44:
                        snippet += "..."
                    conn.execute(
                        "UPDATE conversations SET title = ? WHERE id = ?",
                        (snippet or "New Chat", data["conversation_id"]),
                    )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
        item = dict(row)  # type: ignore[arg-type]
        item["framework_enabled"] = bool(item["framework_enabled"])
        item["cache_hit"] = bool(item["cache_hit"])
        return item

    def get_session_stats(self, conv_id: int | None = None) -> dict[str, Any]:
        where = "WHERE role = 'assistant'"
        params: tuple[Any, ...] = ()
        if conv_id is not None:
            where += " AND conversation_id = ?"
            params = (conv_id,)

        with self.connect() as conn:
            agg = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS turns,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(raw_prompt_tokens), 0) AS raw_prompt_tokens,
                    COALESCE(SUM(tokens_saved), 0) AS tokens_saved,
                    COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                    COALESCE(SUM(cost_saved_usd), 0.0) AS cost_saved_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(tokens_per_sec), 0.0) AS avg_tokens_per_sec,
                    COALESCE(SUM(cache_hit), 0) AS cache_hits
                FROM messages {where}
                """,
                params,
            ).fetchone()

            last_row = conn.execute(
                f"SELECT * FROM messages {where} ORDER BY id DESC LIMIT 1",
                params,
            ).fetchone()

        summary = dict(agg) if agg else {}
        summary["last_turn"] = dict(last_row) if last_row else None
        return summary

    # --- Test Runs & Results ---

    def create_test_run(
        self,
        name: str,
        model_id: int,
        model_name: str,
        cheap_model_name: str,
        total_cases: int,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO test_runs (
                    name, model_id, model_name, cheap_model_name, status, total_cases, completed_cases, created_at
                ) VALUES (?, ?, ?, ?, 'running', ?, 0, ?)
                """,
                (name, model_id, model_name, cheap_model_name, total_cases, utc_now()),
            )
            return int(cur.lastrowid)

    def add_test_result(self, run_id: int, r: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO test_results (
                    run_id, case_id, category, question, context_text, expected_answer,
                    base_answer, base_prompt_tokens, base_completion_tokens, base_total_tokens,
                    base_cost_usd, base_latency_ms, base_f1,
                    fw_answer, fw_prompt_tokens, fw_completion_tokens, fw_total_tokens,
                    fw_cost_usd, fw_latency_ms, fw_f1, fw_strategy,
                    tokens_saved, cost_saved_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    r["case_id"],
                    r["category"],
                    r["question"],
                    r["context_text"],
                    r["expected_answer"],
                    r["base_answer"],
                    r["base_prompt_tokens"],
                    r["base_completion_tokens"],
                    r["base_total_tokens"],
                    r["base_cost_usd"],
                    r["base_latency_ms"],
                    r["base_f1"],
                    r["fw_answer"],
                    r["fw_prompt_tokens"],
                    r["fw_completion_tokens"],
                    r["fw_total_tokens"],
                    r["fw_cost_usd"],
                    r["fw_latency_ms"],
                    r["fw_f1"],
                    r["fw_strategy"],
                    r["tokens_saved"],
                    r["cost_saved_usd"],
                ),
            )
            conn.execute(
                "UPDATE test_runs SET completed_cases = completed_cases + 1 WHERE id = ?",
                (run_id,),
            )

    def complete_test_run(self, run_id: int, status: str = "completed") -> None:
        with self.connect() as conn:
            conn.execute("UPDATE test_runs SET status = ? WHERE id = ?", (status, run_id))

    def list_test_runs(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            runs = conn.execute("SELECT * FROM test_runs ORDER BY id DESC").fetchall()
            out = []
            for run in runs:
                item = dict(run)
                agg = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(base_total_tokens), 0) AS base_total_tokens,
                        COALESCE(SUM(fw_total_tokens), 0) AS fw_total_tokens,
                        COALESCE(SUM(tokens_saved), 0) AS tokens_saved,
                        COALESCE(SUM(base_cost_usd), 0.0) AS base_cost_usd,
                        COALESCE(SUM(fw_cost_usd), 0.0) AS fw_cost_usd,
                        COALESCE(SUM(cost_saved_usd), 0.0) AS cost_saved_usd,
                        COALESCE(AVG(base_latency_ms), 0.0) AS base_avg_latency_ms,
                        COALESCE(AVG(fw_latency_ms), 0.0) AS fw_avg_latency_ms,
                        COALESCE(AVG(base_f1), 0.0) AS base_avg_f1,
                        COALESCE(AVG(fw_f1), 0.0) AS fw_avg_f1
                    FROM test_results WHERE run_id = ?
                    """,
                    (item["id"],),
                ).fetchone()
                item["summary"] = dict(agg) if agg else {}
                out.append(item)
            return out

    def get_test_run_detail(self, run_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            run = conn.execute("SELECT * FROM test_runs WHERE id = ?", (run_id,)).fetchone()
            if not run:
                return None
            results = conn.execute(
                "SELECT * FROM test_results WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        detail = dict(run)
        detail["results"] = [dict(r) for r in results]
        return detail

    def delete_test_run(self, run_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM test_runs WHERE id = ?", (run_id,))
        return cur.rowcount > 0
