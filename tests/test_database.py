from app import database as db


def test_document_lifecycle_cascades_chunks():
    db.init_db()
    db.add_document("d1", "a.txt", "/tmp/a.txt", 1, 1)
    db.add_chunks("d1", ["d1:0"], [{"page": 1, "chunk_index": 0, "text": "hello world"}])
    assert db.get_document("d1")["filename"] == "a.txt"
    assert "d1:0" in db.get_chunks_by_ids(["d1:0"])
    assert db.delete_document("d1") is True
    assert db.get_document("d1") is None
    assert db.get_chunks_by_ids(["d1:0"]) == {}  # chunks removed by cascade
    assert db.delete_document("d1") is False


def test_history_returns_last_messages_oldest_first():
    db.init_db()
    for i in range(5):
        db.add_message("s1", "user", f"q{i}")
    history = db.get_history("s1", limit=3)
    assert [m["content"] for m in history] == ["q2", "q3", "q4"]
    db.clear_history("s1")
    assert db.get_history("s1") == []
