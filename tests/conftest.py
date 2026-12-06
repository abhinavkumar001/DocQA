import os
import tempfile

import pytest

# Must run before any `app` module is imported, so tests never touch real data.
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="docqa_test_")
os.environ.setdefault("GEMINI_API_KEY", "test-key")


@pytest.fixture(autouse=True)
def fresh_database():
    """Give every test an empty SQLite database."""
    from app import config
    from app import database as db

    config.ensure_dirs()
    if config.DB_PATH.exists():
        config.DB_PATH.unlink()
    db.init_db()
    yield
