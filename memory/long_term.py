"""
情景记忆（Long-term / Episodic Memory）
- 基于 SQLite，存储每一轮对话 + 工具调用记录
- 支持按会话查询、关键词搜索、时间范围过滤
- 自动建表，零配置即用
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Optional

from config.settings import SQLITE_DB_PATH


# ──────────────────────────────────────────────
# 数据库初始化
# ──────────────────────────────────────────────

_CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,          -- user / assistant / tool
    content     TEXT NOT NULL,
    tool_name   TEXT,                   -- 若 role=tool，记录工具名
    tool_args   TEXT,                   -- JSON 字符串，工具参数
    tool_result TEXT,                   -- JSON 字符串，工具返回
    timestamp   REAL NOT NULL,
    metadata    TEXT DEFAULT '{}'       -- 自由扩展 JSON
);

CREATE INDEX IF NOT EXISTS idx_episodes_session
    ON episodes(session_id);
CREATE INDEX IF NOT EXISTS idx_episodes_time
    ON episodes(timestamp);
"""


class LongTermMemory:
    """SQLite 情景记忆存储。"""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else SQLITE_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── 内部 ──────────────────────────────────

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")   # 并发友好
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript(_CREATE_TABLES_SQL)

    # ── 写入 ──────────────────────────────────

    def add(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        tool_name: str | None = None,
        tool_args: dict | None = None,
        tool_result: dict | None = None,
        metadata: dict | None = None,
    ) -> str:
        """
        写入一条记忆。返回 episode id。

        Examples
        --------
        >>> mem.add("s1", "user", "今天天气怎么样？")
        >>> mem.add("s1", "tool", "查询结果：晴", tool_name="weather", tool_args={"city": "北京"})
        """
        ep_id = uuid.uuid4().hex[:12]
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO episodes
                   (id, session_id, role, content, tool_name, tool_args, tool_result, timestamp, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ep_id,
                    session_id,
                    role,
                    content,
                    tool_name,
                    json.dumps(tool_args, ensure_ascii=False) if tool_args else None,
                    json.dumps(tool_result, ensure_ascii=False) if tool_result else None,
                    time.time(),
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
        return ep_id

    # ── 查询 ──────────────────────────────────

    def get_session(
        self,
        session_id: str,
        *,
        limit: int = 100,
    ) -> list[dict]:
        """获取某次会话的全部记忆（按时间正序）。"""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT * FROM episodes
                   WHERE session_id = ?
                   ORDER BY timestamp ASC
                   LIMIT ?""",
                (session_id, limit),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_recent(
        self,
        *,
        n: int = 20,
        role: str | None = None,
    ) -> list[dict]:
        """获取全局最近 n 条记忆（跨会话）。"""
        query = "SELECT * FROM episodes"
        params: list = []
        if role:
            query += " WHERE role = ?"
            params.append(role)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(n)

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def search(
        self,
        keyword: str,
        *,
        session_id: str | None = None,
        limit: int = 20,
    ) -> list[dict]:
        """按关键词模糊搜索 content。"""
        query = "SELECT * FROM episodes WHERE content LIKE ?"
        params: list = [f"%{keyword}%"]
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def search_by_time(
        self,
        start_ts: float,
        end_ts: float,
        *,
        limit: int = 100,
    ) -> list[dict]:
        """按时间范围查询。"""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT * FROM episodes
                   WHERE timestamp BETWEEN ? AND ?
                   ORDER BY timestamp ASC
                   LIMIT ?""",
                (start_ts, end_ts, limit),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    # ── 统计 & 管理 ────────────────────────────

    def count(self, session_id: str | None = None) -> int:
        """统计记忆条数。"""
        with self._conn() as conn:
            if session_id:
                row = conn.execute(
                    "SELECT COUNT(*) as c FROM episodes WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) as c FROM episodes").fetchone()
        return row["c"]

    def list_sessions(self) -> list[str]:
        """列出所有 session_id。"""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT session_id FROM episodes ORDER BY session_id"
            ).fetchall()
        return [r["session_id"] for r in rows]

    def delete_session(self, session_id: str) -> int:
        """删除整个会话，返回删除条数。"""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM episodes WHERE session_id = ?", (session_id,)
            )
            return cur.rowcount

    def clear_all(self) -> int:
        """清空全部记忆（慎用）。"""
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM episodes")
            return cur.rowcount

    # ── 工具 ──────────────────────────────────

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        # 反序列化 JSON 字段
        for key in ("tool_args", "tool_result", "metadata"):
            if d.get(key):
                try:
                    d[key] = json.loads(d[key])
                except (json.JSONDecodeError, TypeError):
                    pass
        return d


# ──────────────────────────────────────────────
# 自检
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import tempfile, os

    # 用临时文件测试，不污染真实数据
    tmp = Path(tempfile.mktemp(suffix=".db"))
    print(f"🧪 测试数据库: {tmp}\n")

    mem = LongTermMemory(db_path=tmp)

    # 写入
    sid = "test-session-001"
    id1 = mem.add(sid, "user", "帮我查一下北京天气")
    id2 = mem.add(sid, "assistant", "好的，我来查询。")
    id3 = mem.add(
        sid, "tool", "北京：晴，28°C",
        tool_name="weather",
        tool_args={"city": "北京"},
        tool_result={"temp": 28, "condition": "晴"},
    )
    id4 = mem.add(sid, "assistant", "北京今天晴，气温28°C，适合出门！")
    print(f"✅ 写入 4 条记忆: {id1}, {id2}, {id3}, {id4}")

    # 查询会话
    session = mem.get_session(sid)
    print(f"✅ 会话共 {len(session)} 条")
    for ep in session:
        print(f"   [{ep['role']:>9}] {ep['content'][:40]}")

    # 关键词搜索
    results = mem.search("天气")
    print(f"\n✅ 搜索'天气': 命中 {len(results)} 条")

    # 工具记录
    tool_eps = mem.get_recent(role="tool")
    print(f"✅ 工具记录: {len(tool_eps)} 条")
    if tool_eps:
        print(f"   tool_name={tool_eps[0]['tool_name']}, args={tool_eps[0]['tool_args']}")

    # 统计
    print(f"\n✅ 总记忆数: {mem.count()}")
    print(f"✅ 会话列表: {mem.list_sessions()}")

    # 删除
    deleted = mem.delete_session(sid)
    print(f"✅ 删除会话: {deleted} 条")
    print(f"✅ 剩余: {mem.count()} 条")

    # 清理临时文件
    os.unlink(tmp)
    print(f"\n🎉 long_term.py 自检通过！")