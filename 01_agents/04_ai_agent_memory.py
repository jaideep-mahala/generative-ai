"""04 | AI Agent Memory

Contrast a bounded conversation buffer with persistent facts.
SQLite survives closing and reopening a connection. A temporary folder
keeps runs independent and removes the sample database at exit.

Run from the repository root
    python 01_agents/04_ai_agent_memory.py

Try it yourself
    Change maxlen to 1. Does the saved preference change?

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/ai-agent-memory/
"""

import sqlite3
from collections import deque
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory


def demo(path):
    recent = deque(maxlen=2)
    recent.extend(["Prefer Python", "Explain RAG", "Give an example"])
    print("Recent turns", list(recent))
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS facts(user TEXT PRIMARY KEY, language TEXT)"
        )
        db.execute("INSERT OR REPLACE INTO facts VALUES (?,?)", ("student", "Python"))
        db.commit()
    recent.clear()
    with closing(sqlite3.connect(path)) as db:
        row = db.execute(
            "SELECT language FROM facts WHERE user=?", ("student",)
        ).fetchone()
        print("Next session", list(recent), row[0])
        assert row == ("Python",)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        demo(Path(folder) / "memory.db")
