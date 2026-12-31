from __future__ import annotations

from typing import Any

import chromadb
import pytest

import app.services.vector_db as vector_db_module
from tests.fakes import FakeEmbeddingModel


@pytest.fixture
def vector_db(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> vector_db_module.VectorDB:
    fake_client = chromadb.EphemeralClient()
    monkeypatch.setattr(
        vector_db_module.chromadb,
        "PersistentClient",
        lambda path: fake_client,
    )
    database = vector_db_module.VectorDB(
        path="unused",
        collection_name=f"rag_test_{request.node.name}",
        model_name="test_model",
    )
    database._model = FakeEmbeddingModel()
    return database


def _records_by_id(result: dict[str, list[Any]]) -> dict[str, dict[str, Any]]:
    return {
        record_id: {
            "document": document,
            "metadata": metadata,
        }
        for record_id, document, metadata in zip(
            result["ids"], result.get("documents", []), result.get("metadatas", [])
        )
    }


def test_add_document_stores_documents_ids_and_source_metadata(
    vector_db: vector_db_module.VectorDB,
) -> None:
    vector_db.add_document_to_db(["California", "Weather"], "report.pdf")

    result = vector_db.collection.get(include=["documents", "metadatas"])
    records = _records_by_id(result)

    assert records == {
        "report.pdf_chunk_0": {
            "document": "California",
            "metadata": {"source": "report.pdf"},
        },
        "report.pdf_chunk_1": {
            "document": "Weather",
            "metadata": {"source": "report.pdf"},
        },
    }


def test_reupload_replaces_all_existing_chunks(
    vector_db: vector_db_module.VectorDB,
) -> None:
    vector_db.add_document_to_db(
        chunks=["California", "Girls", "we're", "unforgettable"],
        filename="report.pdf",
    )
    vector_db.add_document_to_db(
        chunks=["California", "Gurls"],
        filename="report.pdf",
    )

    data = vector_db.collection.get(
        where={"source": "report.pdf"},
        include=["documents"],
    )
    assert set(data["documents"]) == {"California", "Gurls"}
    assert set(data["ids"]) == {"report.pdf_chunk_0", "report.pdf_chunk_1"}


def test_reupload_does_not_delete_another_filename(
    vector_db: vector_db_module.VectorDB,
) -> None:
    vector_db.add_document_to_db(["California", "Weather"], "first.pdf")
    vector_db.add_document_to_db(["Neural", "Apple"], "second.pdf")

    vector_db.add_document_to_db(["California"], "first.pdf")

    result = vector_db.collection.get(include=["documents", "metadatas"])
    records = _records_by_id(result)
    assert set(records) == {
        "first.pdf_chunk_0",
        "second.pdf_chunk_0",
        "second.pdf_chunk_1",
    }


def test_list_sources_is_unique_and_sorted(
    vector_db: vector_db_module.VectorDB,
) -> None:
    vector_db.add_document_to_db(["Neural"], "z.pdf")
    vector_db.add_document_to_db(["Apple", "Weather"], "a.pdf")
    vector_db.add_document_to_db(["California"], "z.pdf")

    assert vector_db.list_sources() == ["a.pdf", "z.pdf"]


def test_preview_chunks_filters_filename_and_applies_limit(
    vector_db: vector_db_module.VectorDB,
) -> None:
    vector_db.add_document_to_db(["California", "Weather", "Apple"], "report.pdf")
    vector_db.add_document_to_db(["Neural"], "other.pdf")

    preview = vector_db.preview_chunks("report.pdf", limit=2)

    assert len(preview) == 2
    assert set(preview).issubset({"California", "Weather", "Apple"})


def test_get_documents_supports_filter_and_limit(
    vector_db: vector_db_module.VectorDB,
) -> None:
    vector_db.add_document_to_db(["California", "Weather"], "report.pdf")
    vector_db.add_document_to_db(["Neural"], "other.pdf")

    all_documents = vector_db.get_documents()
    report_documents = vector_db.get_documents(filename="report.pdf")
    limited_documents = vector_db.get_documents(limit=2)

    assert len(all_documents["ids"]) == 3
    assert set(report_documents["ids"]) == {
        "report.pdf_chunk_0",
        "report.pdf_chunk_1",
    }
    assert {m["source"] for m in report_documents["metadatas"]} == {"report.pdf"}
    assert len(limited_documents["ids"]) == 2


def test_delete_document_only_deletes_source_and_returns_count(
    vector_db: vector_db_module.VectorDB,
) -> None:
    vector_db.add_document_to_db(["California", "Weather"], "report.pdf")
    vector_db.add_document_to_db(["Neural"], "other.pdf")

    assert vector_db.delete_document("report.pdf") == 2
    assert vector_db.list_sources() == ["other.pdf"]
    assert vector_db.delete_document("missing.pdf") == 0


def test_rag_search_ranks_matching_documents_and_filters_filename(
    vector_db: vector_db_module.VectorDB,
) -> None:
    vector_db.add_document_to_db(
        ["California facts", "Neural networks"], "science.pdf", pages=[[2], [2, 3]]
    )
    vector_db.add_document_to_db(["Apple nutrition"], "food.pdf")

    results = vector_db.rag_search("California")
    assert results[0] == {
        "text": "California facts", "source": "science.pdf", "chunk": 0, "pages": [2]
    }
    assert {(r["text"], r["chunk"]) for r in results} == {
        ("California facts", 0),
        ("Neural networks", 1),
        ("Apple nutrition", 0),
    }
    assert vector_db.rag_search("California", filename="food.pdf") == [
        {"text": "Apple nutrition", "source": "food.pdf", "chunk": 0, "pages": []}
    ]

def test_rag_search_passes_query_prompt_and_reranks_with_section_headers(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    fake_client = chromadb.EphemeralClient()
    monkeypatch.setattr(
        vector_db_module.chromadb,
        "PersistentClient",
        lambda path: fake_client,
    )

    recorded_encode_calls: list[tuple[list[str], dict[str, Any]]] = []

    class RecordingEmbedder(FakeEmbeddingModel):
        def encode(
            self, texts, normalize_embeddings: bool = True, **kwargs: Any
        ):
            text_list = list(texts)
            recorded_encode_calls.append((text_list, kwargs))
            return super().encode(text_list, normalize_embeddings=normalize_embeddings)

    recorded_pairs: list[tuple[str, str]] = []

    class FakeReranker:
        def predict(self, pairs, batch_size: int = 2):
            recorded_pairs.extend(pairs)
            # Prefer the chunk mentioning "target" regardless of Stage-1 dense order
            return [10.0 if "target" in doc else 1.0 for _, doc in pairs]

    database = vector_db_module.VectorDB(
        path="unused",
        collection_name=f"rag_test_{request.node.name}",
        model_name="test_model",
        query_prompt_name="web_search_query",
        reranker_name="fake-reranker",
        reranker_candidates=10,
        top_k=2,
    )
    database._model = RecordingEmbedder()
    database._reranker = FakeReranker()

    database.add_document_to_db(
        [
            "# Guide\n\nCalifornia intro",
            "## Details\n\nCalifornia details",
            "Neural target fact",
        ],
        "manual.pdf",
    )
    # Clean raw text stays in stored documents; headers only enrich embeddings & reranker input
    assert database.preview_chunks("manual.pdf", limit=1) == ["# Guide\n\nCalifornia intro"]
    assert recorded_encode_calls[0][0][0].startswith("[Document: manual | Section: Guide]\n")

    results = database.rag_search("California")
    assert recorded_encode_calls[-1][1] == {"prompt_name": "web_search_query"}
    assert len(results) == 2
    assert results[0]["text"] == "Neural target fact"
    assert results[0]["chunk"] == 2
    assert any("[Document: manual | Section: Guide > Details]" in doc for _, doc in recorded_pairs)
    assert all(set(r.keys()) == {"text", "source", "chunk", "pages"} for r in results)
