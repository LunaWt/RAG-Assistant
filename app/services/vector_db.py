import logging
import threading
from pathlib import Path
from typing import Callable

import chromadb
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import settings
from app.services.chunker import extract_chunk_sections, format_chunk_for_retrieval

logger = logging.getLogger(__name__)


class VectorDB:
    def __init__(
        self,
        path,
        collection_name,
        model_name,
        query_prompt_name: str | None = None,
        reranker_name: str | None = None,
        reranker_candidates: int = 10,
        top_k: int = 3,
    ):
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.model_name = model_name
        self.query_prompt_name = query_prompt_name
        self.reranker_name = reranker_name
        self.reranker_candidates = reranker_candidates
        self.top_k = top_k
        self._model = None
        self._model_lock = threading.Lock()
        self._reranker = None
        self._reranker_lock = threading.Lock()

    @property
    def model(self):
        """Lazy-load the embedder on first use — keeps import/startup fast."""
        if self._model is None:
            with self._model_lock:  # double-checked: only one thread loads
                if self._model is None:
                    self._model = SentenceTransformer(
                        self.model_name, device=settings.embedding_device
                    )
        return self._model

    @property
    def reranker(self):
        """Lazy-load the Stage-2 cross-encoder reranker on first search."""
        if self.reranker_name is None:
            return None
        if self._reranker is None:
            with self._reranker_lock:
                if self._reranker is None:
                    self._reranker = CrossEncoder(
                        self.reranker_name, device=settings.embedding_device
                    )
        return self._reranker

    def warm_up(self) -> None:
        """Force model load + one encode off the request path (run in background)."""
        try:
            self.model.encode(["warm up"], normalize_embeddings=True)
        except Exception:
            logger.warning("Embedder warm-up failed; it will lazy-load on first use", exc_info=True)
        if self.reranker_name:
            try:
                self.reranker.predict([("warm up", "warm up")], batch_size=1)
            except Exception:
                logger.warning("Reranker warm-up failed; it will lazy-load on first use", exc_info=True)

    def add_document_to_db(
        self,
        chunks: list[str],
        filename: str,
        on_progress: Callable[[int, int], None] | None = None,
        pages: list[list[int]] | None = None,
    ) -> None:
        ids = [f"{filename}_chunk_{i}" for i in range(len(chunks))]
        new_ids = set(ids)
        sections = extract_chunk_sections(chunks)
        enriched = [
            format_chunk_for_retrieval(chunk, filename, section)
            for chunk, section in zip(chunks, sections)
        ]

        batch = max(1, settings.embedding_batch_size)
        embeddings: list[list[float]] = []
        for start in range(0, len(enriched), batch):
            vectors = self.model.encode(
                enriched[start : start + batch], normalize_embeddings=True
            ).tolist()
            embeddings.extend(vectors)
            if on_progress:
                on_progress(len(embeddings), len(chunks))

        # Chroma refuses an empty list as a metadata value, so absent fields are omitted.
        metadatas = [
            {
                "source": filename,
                **({"pages": chunk_pages} if chunk_pages else {}),
                **({"section": section} if section else {}),
            }
            for chunk_pages, section in zip(pages or [[]] * len(chunks), sections)
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        current_ids = (
            self.collection.get(
                where={"source": filename},
                include=[],
            ).get("ids")
            or []
        )
        stale_ids = [chunk_id for chunk_id in current_ids if chunk_id not in new_ids]
        if stale_ids:
            self.collection.delete(ids=stale_ids)
            logger.info("Removed %d stale chunks of %s", len(stale_ids), filename)

        logger.info("Indexed %d chunks of %s", len(chunks), filename)

    def _encode_query(self, query: str) -> list[list[float]]:
        kwargs: dict = {"normalize_embeddings": True}
        if self.query_prompt_name:
            kwargs["prompt_name"] = self.query_prompt_name
        return self.model.encode([query], **kwargs).tolist()

    def rag_search(self, query: str, filename: str | None = None) -> list[dict]:
        query_vector = self._encode_query(query)
        stage1_k = max(self.top_k, self.reranker_candidates) if self.reranker_name else self.top_k
        search_params: dict = {"query_embeddings": query_vector, "n_results": stage1_k}
        if filename:
            search_params["where"] = {"source": filename}

        results = self.collection.query(**search_params)
        candidates = [
            {
                "text": text,
                "source": metadata["source"],
                "chunk": int(chunk_id.rsplit("_chunk_", 1)[1]),
                "pages": metadata.get("pages", []),
                "_section": metadata.get("section", ""),
            }
            for chunk_id, text, metadata in zip(
                results["ids"][0], results["documents"][0], results["metadatas"][0]
            )
        ]

        if self.reranker_name and len(candidates) > 1:
            pairs = [
                (query, format_chunk_for_retrieval(c["text"], c["source"], c["_section"]))
                for c in candidates
            ]
            scores = self.reranker.predict(pairs, batch_size=settings.reranker_batch_size)
            order = np.argsort(-np.asarray(scores), kind="stable")[: self.top_k]
            candidates = [candidates[int(i)] for i in order]
        else:
            candidates = candidates[: self.top_k]

        return [
            {
                "text": c["text"],
                "source": c["source"],
                "chunk": c["chunk"],
                "pages": c["pages"],
            }
            for c in candidates
        ]

    def list_sources(self) -> list[str]:
        data = self.collection.get(include=["metadatas"])
        metadatas = data.get("metadatas") or []
        return sorted({m["source"] for m in metadatas if m and m.get("source")})

    def delete_document(self, filename: str) -> int:
        existing = self.collection.get(
            where={"source": filename},
            include=["metadatas"],
        )
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self.collection.delete(ids=ids)
        return len(ids)

    def preview_chunks(self, filename: str, limit: int = 2) -> list[str]:
        data = self.collection.get(
            where={"source": filename},
            include=["documents"],
            limit=limit,
        )
        return data.get("documents") or []

    def document_chunks(
        self, filename: str, offset: int = 0, limit: int = 20
    ) -> tuple[int, list[dict]]:
        """One page of a document's chunks in document order, and the document's chunk total.

        Chroma's own offset follows its storage order, not the chunk number, so the ids are
        sorted here first and only the requested page is fetched with its text.
        """
        ids = self.collection.get(where={"source": filename}, include=[]).get("ids") or []
        ordered = sorted(ids, key=lambda chunk_id: int(chunk_id.rsplit("_chunk_", 1)[1]))
        page_ids = ordered[offset : offset + limit]
        if not page_ids:
            return len(ordered), []
        data = self.collection.get(ids=page_ids, include=["documents", "metadatas"])
        by_id = {
            chunk_id: (text, metadata or {})
            for chunk_id, text, metadata in zip(
                data["ids"], data["documents"], data["metadatas"]
            )
        }
        return len(ordered), [
            {
                "index": int(chunk_id.rsplit("_chunk_", 1)[1]),
                "text": by_id[chunk_id][0],
                "pages": by_id[chunk_id][1].get("pages", []),
            }
            for chunk_id in page_ids
            if chunk_id in by_id
        ]

    def get_documents(self, filename: str | None = None, limit: int | None = None):
        if filename:
            return self.collection.get(
                include=["metadatas"], where={"source": filename}
            )
        if limit:
            return self.collection.get(include=["metadatas"], limit=limit)
        return self.collection.get(include=["metadatas"])


vector_db = VectorDB(
    path=str(Path(settings.storage_dir) / "chroma"),
    collection_name="rag_documents",
    model_name=settings.embedding_model,
    query_prompt_name=settings.embedding_query_prompt_name,
    reranker_name=settings.reranker_model,
    reranker_candidates=settings.reranker_candidates,
    top_k=settings.rag_top_k,
)
