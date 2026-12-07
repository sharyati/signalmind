"""Re-export so the documented module path `intelligence.hypothesis_repository` works.
The implementation lives in `database/hypothesis_repository.py` next to the other SQLite repositories."""
from database.hypothesis_repository import VALID_STATUS, HypothesisRepository  # noqa: F401
