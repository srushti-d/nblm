"""db.py - notebooks, sources and chat history (SQLite + folders).
Uses only the Python standard library, so it works fully offline.
"""
import shutil
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "app.db"
NOTEBOOKS_DIR = DATA_DIR / "notebooks"


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")  # needed for ON DELETE CASCADE
    return conn


def init_db():
    """Create folders and tables. Safe to call every time the app starts."""
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    with _conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS notebooks (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY,
                notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                file_type TEXT,
                chunk_count INTEGER DEFAULT 0,
                added_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


# ---------- folder helpers ----------
def notebook_dir(notebook_id):
    return NOTEBOOKS_DIR / notebook_id


def sources_dir(notebook_id):
    return notebook_dir(notebook_id) / "sources"


def chroma_dir(notebook_id):
    return notebook_dir(notebook_id) / "chroma"


def slides_dir(notebook_id):
    return notebook_dir(notebook_id) / "slides"


# ---------- notebooks ----------
def create_notebook(name):
    nb_id = uuid.uuid4().hex[:12]
    for d in (sources_dir(nb_id), chroma_dir(nb_id), slides_dir(nb_id)):
        d.mkdir(parents=True, exist_ok=True)
    with _conn() as c:
        c.execute(
            "INSERT INTO notebooks (id, name, created_at) VALUES (?, ?, ?)",
            (nb_id, name.strip() or "Untitled notebook", _now()),
        )
    return nb_id


def list_notebooks():
    with _conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM notebooks ORDER BY created_at DESC")]


def rename_notebook(notebook_id, new_name):
    with _conn() as c:
        c.execute("UPDATE notebooks SET name = ? WHERE id = ?",
                  (new_name.strip(), notebook_id))


def delete_notebook(notebook_id):
    """Removes DB rows (sources and messages cascade) and the whole folder.
    Remember to close any open Chroma client for this notebook first."""
    with _conn() as c:
        c.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))
    shutil.rmtree(notebook_dir(notebook_id), ignore_errors=True)


# ---------- sources ----------
def save_source_file(notebook_id, filename, data: bytes):
    """Save an uploaded file into the notebook's sources folder and
    register it. Returns (source_id, saved_path)."""
    src_id = uuid.uuid4().hex[:12]
    safe_name = Path(filename).name
    path = sources_dir(notebook_id) / f"{src_id}_{safe_name}"
    path.write_bytes(data)
    with _conn() as c:
        c.execute(
            "INSERT INTO sources (id, notebook_id, filename, file_type, added_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (src_id, notebook_id, safe_name,
             Path(safe_name).suffix.lower().lstrip("."), _now()),
        )
    return src_id, path


def set_chunk_count(source_id, count):
    with _conn() as c:
        c.execute("UPDATE sources SET chunk_count = ? WHERE id = ?",
                  (count, source_id))


def list_sources(notebook_id):
    with _conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM sources WHERE notebook_id = ? ORDER BY added_at",
            (notebook_id,))]


def delete_source(notebook_id, source_id):
    """Removes the file and the DB row. Delete this source's chunks from
    Chroma separately (where metadata source_id == source_id)."""
    for f in sources_dir(notebook_id).glob(f"{source_id}_*"):
        f.unlink(missing_ok=True)
    with _conn() as c:
        c.execute("DELETE FROM sources WHERE id = ? AND notebook_id = ?",
                  (source_id, notebook_id))


# ---------- chat history ----------
def add_message(notebook_id, role, text):
    with _conn() as c:
        c.execute(
            "INSERT INTO messages (notebook_id, role, text, created_at) "
            "VALUES (?, ?, ?, ?)",
            (notebook_id, role, text, _now()),
        )


def list_messages(notebook_id):
    with _conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT role, text, created_at FROM messages "
            "WHERE notebook_id = ? ORDER BY id", (notebook_id,))]


def clear_messages(notebook_id):
    with _conn() as c:
        c.execute("DELETE FROM messages WHERE notebook_id = ?", (notebook_id,))


if __name__ == "__main__":
    # quick self-test: python db.py
    init_db()
    nb = create_notebook("Test notebook")
    sid, p = save_source_file(nb, "hello.txt", b"hello world")
    add_message(nb, "user", "Hi")
    print("Notebooks:", list_notebooks())
    print("Sources:", list_sources(nb))
    print("Messages:", list_messages(nb))
    delete_source(nb, sid)
    print("After delete source:", list_sources(nb))
    delete_notebook(nb)
    print("After delete notebook:", list_notebooks())
