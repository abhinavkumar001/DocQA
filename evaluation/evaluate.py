"""Evaluate the RAG pipeline on a small question set.

Retrieval metrics (offline, no API key needed):
  * Hit@k  - did one of the top-k chunks contain the expected evidence phrase?
  * MRR    - 1 / rank of the first chunk containing the evidence (0 if none).

Answer metrics (LLM-as-judge with Gemini, RAGAS-style):
  * Faithfulness      - is every claim in the answer supported by the retrieved context?
  * Answer relevancy  - does the answer actually address the question?
  * Correctness       - does the answer agree with the ground-truth answer?
  * Refusal accuracy  - for unanswerable questions, did the system say it couldn't find it?

Usage (from the project root):
    python -m evaluation.evaluate              # retrieval + answer metrics
    python -m evaluation.evaluate --no-judge   # retrieval metrics only (offline)
"""
import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Use a separate data folder so evaluation never touches your real documents.
os.environ.setdefault("DATA_DIR", str(ROOT / "data_eval"))

from app import database as db
from app.rag import RAGPipeline

DATASET = ROOT / "evaluation" / "eval_dataset.json"
SAMPLE_DOC = ROOT / "sample_docs" / "acme_remote_work_policy.txt"

JUDGE_PROMPT = """You are a strict evaluator of a question-answering system.
Question: {question}
Ground-truth answer: {ground_truth}
Retrieved context:
{context}
System answer: {answer}

Score each metric from 0.0 to 1.0:
- faithfulness: fraction of claims in the system answer that are supported by the context.
- answer_relevancy: how directly the system answer addresses the question.
- correctness: how well the system answer agrees with the ground-truth answer.

Return ONLY a JSON object like {{"faithfulness": 0.9, "answer_relevancy": 1.0, "correctness": 1.0}}"""


def ensure_ingested(pipeline: RAGPipeline) -> dict:
    db.init_db()
    for doc in db.list_documents():
        if doc["filename"] == SAMPLE_DOC.name:
            return doc
    return pipeline.ingest(SAMPLE_DOC, SAMPLE_DOC.name)


def judge(question: str, ground_truth: str, sources: list[dict], answer: str) -> dict | None:
    from app.llm import get_llm

    context = "\n\n".join(s["text"] for s in sources)
    prompt = JUDGE_PROMPT.format(
        question=question, ground_truth=ground_truth, context=context, answer=answer
    )
    try:
        raw = get_llm().generate(prompt)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        return json.loads(match.group(0)) if match else None
    except Exception as exc:  # noqa: BLE001
        print(f"   judge failed: {exc}")
        return None


def mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5, help="top-k chunks used for retrieval metrics")
    parser.add_argument("--no-judge", action="store_true", help="skip LLM answer generation/judging")
    parser.add_argument("--delay", type=float, default=6.0, help="seconds between questions (rate limits)")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    doc = ensure_ingested(pipeline)
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))

    hits, rrs = [], []
    faith, rel, corr, refusals = [], [], [], []
    rows = []

    for item in dataset:
        question = item["question"]
        print(f"\nQ: {question}")
        row = {"question": question}

        if item.get("unanswerable"):
            if not args.no_judge:
                result = pipeline.ask(question, doc_ids=[doc["id"]])
                refused = bool(
                    re.search(
                        r"(couldn.t|could not|cannot|can.t) find",
                        result["answer"],
                        re.IGNORECASE,
                    )
                )                
                refusals.append(1.0 if refused else 0.0)
                row.update(answer=result["answer"], refused_correctly=refused)
                print(f"   refused correctly: {refused}")
                time.sleep(args.delay)
            rows.append(row)
            continue

        retrieved = pipeline.retriever.retrieve(question, [doc["id"]], final_k=args.k)
        evidence = item["evidence"].lower()
        rank = next((i for i, c in enumerate(retrieved, 1) if evidence in c.text.lower()), None)
        hits.append(1.0 if rank else 0.0)
        rrs.append(1.0 / rank if rank else 0.0)
        row.update(hit=bool(rank), rank=rank)
        print(f"   retrieval: hit={bool(rank)} rank={rank}")

        if not args.no_judge:
            result = pipeline.ask(question, doc_ids=[doc["id"]])
            row["answer"] = result["answer"]
            scores = judge(question, item["ground_truth"], result["sources"], result["answer"])
            if scores:
                faith.append(float(scores["faithfulness"]))
                rel.append(float(scores["answer_relevancy"]))
                corr.append(float(scores["correctness"]))
                row["judge"] = scores
                print(f"   judge: {scores}")
            time.sleep(args.delay)
        rows.append(row)

    summary = {
        f"hit@{args.k}": mean(hits),
        "mrr": mean(rrs),
        "faithfulness": mean(faith),
        "answer_relevancy": mean(rel),
        "correctness": mean(corr),
        "refusal_accuracy": mean(refusals),
    }
    print("\n" + "=" * 50 + "\nSUMMARY\n" + "=" * 50)
    for name, value in summary.items():
        print(f"{name:<18} {value if value is not None else 'n/a'}")

    out = ROOT / "evaluation" / "results.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved details to {out}")


if __name__ == "__main__":
    main()
