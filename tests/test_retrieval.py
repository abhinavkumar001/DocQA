from app import database as db
from app.rag import NOT_FOUND_MESSAGE, build_prompt, format_history
from app.retrieval import BM25Index, RetrievedChunk, rrf_fuse, tokenize


def test_rrf_prefers_items_found_by_both_rankings():
    fused = rrf_fuse([["a", "b", "c"], ["c", "d", "a"]])
    order = [item for item, _ in fused]
    assert set(order[:2]) == {"a", "c"}  # appear in both lists
    assert order[-1] in {"b", "d"}


def test_rrf_handles_empty_inputs():
    assert rrf_fuse([[], []]) == []


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, World! 42") == ["hello", "world", "42"]


def test_bm25_finds_keyword_match_and_respects_doc_filter():
    db.init_db()
    for doc_id in ("doc_a", "doc_b"):
        db.add_document(doc_id, f"{doc_id}.txt", f"/tmp/{doc_id}.txt", 1, 3)
    texts_a = [
        "The VPN is mandatory for remote access.",
        "Lunch is served at noon in the cafeteria.",
        "Parking permits are issued by the facilities team.",
    ]
    texts_b = [
        "Quarterly revenue grew in the retail segment.",
        "Marketing budgets were approved for next year.",
        "VPN keys rotate every ninety days.",
    ]
    for doc_id, texts in (("doc_a", texts_a), ("doc_b", texts_b)):
        db.add_chunks(
            doc_id,
            [f"{doc_id}:{i}" for i in range(3)],
            [{"page": 1, "chunk_index": i, "text": t} for i, t in enumerate(texts)],
        )
    index = BM25Index()
    assert set(index.search("vpn", 5)) == {"doc_a:0", "doc_b:2"}
    assert index.search("vpn", 5, doc_ids=["doc_a"]) == ["doc_a:0"]
    assert index.search("zzzz-not-present", 5) == []


def test_build_prompt_numbers_chunks_and_includes_question():
    chunks = [
        RetrievedChunk("c1", "d1", "policy.pdf", 3, "Remote work needs approval.", 0.9),
        RetrievedChunk("c2", "d1", "policy.pdf", 4, "Core hours are 11 to 3.", 0.8),
    ]
    prompt = build_prompt("What are core hours?", chunks)
    assert "[1] (source: policy.pdf, page 3)" in prompt
    assert "[2] (source: policy.pdf, page 4)" in prompt
    assert "Question: What are core hours?" in prompt


def test_format_history_labels_speakers():
    text = format_history([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}])
    assert text == "User: Hi\nAssistant: Hello"


def test_not_found_message_is_stable():
    assert "couldn't find" in NOT_FOUND_MESSAGE
