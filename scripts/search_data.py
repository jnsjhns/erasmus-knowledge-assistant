import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INTERVIEWS_FILE = ROOT / "data" / "processed" / "interviews.json"
OFFICIAL_FILE = ROOT / "data" / "processed" / "official_info.json"
TEST_QUERIES_FILE = ROOT / "data" / "evaluation" / "test_queries.json"


def load_documents():
    if not INTERVIEWS_FILE.exists():
        raise FileNotFoundError(f"Interviews nicht gefunden: {INTERVIEWS_FILE}")

    if not OFFICIAL_FILE.exists():
        raise FileNotFoundError(
            f"Offizielle Informationen nicht gefunden: {OFFICIAL_FILE}"
        )

    interviews = json.loads(
        INTERVIEWS_FILE.read_text(encoding="utf-8")
    )["interviews"]
    documents = [
        {
            "source_type": "interview",
            "document_id": answer["answer_id"],
            "interview_id": interview["interview_id"],
            "persona_id": interview["persona_id"],
            "question_id": answer["question_id"],
            "answer_id": answer["answer_id"],
            "topic": "",
            "text": answer["text"],
        }
        for interview in interviews
        for answer in interview["answers"]
    ]

    official = json.loads(
        OFFICIAL_FILE.read_text(encoding="utf-8")
    )["official_information"]
    documents.extend(
        {
            "source_type": fact["source_type"],
            "document_id": fact["fact_id"],
            "fact_id": fact["fact_id"],
            "source": fact["source"],
            "topic": fact["topic"],
            "text": fact["text"],
        }
        for fact in official
    )

    return documents


def load_test_queries():
    if not TEST_QUERIES_FILE.exists():
        raise FileNotFoundError(
            f"Testfragen nicht gefunden: {TEST_QUERIES_FILE}"
        )

    evaluation_data = json.loads(
        TEST_QUERIES_FILE.read_text(encoding="utf-8")
    )
    test_queries = evaluation_data.get("test_queries", [])

    if not test_queries:
        raise ValueError(
            "In test_queries.json wurden keine Testfragen gefunden."
        )

    return test_queries
