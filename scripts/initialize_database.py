"""Create the data directories and the SQLite schema (idempotent)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Paths  # noqa: E402
from database.sqlite_manager import Database  # noqa: E402

if __name__ == "__main__":
    p = Paths(sys.argv[1] if len(sys.argv) > 1 else None).ensure()
    Database(p.db)
    print(f"Initialised {p.db}")
