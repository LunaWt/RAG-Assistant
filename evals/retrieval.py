import argparse
import gc
import json
import math
import re
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sentence_transformers
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoProcessor, AutoTokenizer

from app.config import settings
from app.services.chunker import chunk_with_pages
from evals.check_labels import check, load_questions
from evals.corpus import ROOT, SNAPSHOT, load_chunks, load_verified_docs, normalize, sha256

KS = (1, 3, 5, 10)
REPORT = ROOT / "results" / "retrieval.json"

TOKEN_RE = re.compile(r"[0-9a-zA-Zа-яА-ЯёЁ]+(?:[-_.][0-9a-zA-Zа-яА-ЯёЁ]+)*")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
PAGE_MARKER_RE = re.compile(r"<page-\d+/>")


def _model_prompt_config(model_name: str) -> dict:
    low = model_name.lower()
    if "qwen3-embedding" in low:
        return {"query_prompt_name": "query", "doc_prefix": "", "query_prefix": "", "fp16_cuda": False}
    if "harrier-oss" in low:
        return {
            "query_prompt_name": "web_search_query",
            "doc_prefix": "",
            "query_prefix": "",
            "fp16_cuda": False,
        }
    if "e5-" in low:
        return {"query_prompt_name": None, "doc_prefix": "passage: ", "query_prefix": "query: ", "fp16_cuda": False}
    return {"query_prompt_name": None, "doc_prefix": "", "query_prefix": "", "fp16_cuda": False}


def _clean_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", PAGE_MARKER_RE.sub("", text)).strip()


def _heading_map(doc_text: str) -> list[tuple[int, str]]:
    """Map character offsets in cleaned doc text to the active Markdown heading breadcrumb."""
    headings: list[tuple[int, str]] = []
    stack: list[tuple[int, str]] = []
    pos = 0
    for line in doc_text.splitlines(keepends=True):
        m = HEADING_RE.match(line.strip())
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            headings.append((pos, " > ".join(t for _, t in stack)))
        pos += len(line)
    return headings


def _heading_at(headings: list[tuple[int, str]], offset: int) -> str:
    active = ""
    for pos, title in headings:
        if pos <= offset:
            active = title
        else:
            break
    return active


def build_experiment_chunks(
    docs: dict[str, str],
    chunk_size: int,
    overlap: int,
    with_headers: bool = False,
    parent_expand: int = 0,
) -> list[dict]:
    """Re-chunk verified docs in memory for retrieval experiments without touching snapshot.json."""
    out: list[dict] = []
    for doc_id, raw_text in docs.items():
        clean_doc = _clean_text(raw_text)
        headings = _heading_map(clean_doc) if with_headers else []
        pieces = chunk_with_pages(raw_text, chunk_size, overlap)
        cursor = 0
        for i, (text, pages) in enumerate(pieces):
            anchor = text[:120]
            found = clean_doc.find(anchor, max(0, cursor - overlap - 200))
            if found == -1:
                found = clean_doc.find(anchor)
            offset = found if found != -1 else cursor
            cursor = offset + max(1, len(text) - overlap)

            header = ""
            if with_headers:
                sec = _heading_at(headings, offset)
                header = f"[Document: {doc_id} | Section: {sec}]\n" if sec else f"[Document: {doc_id}]\n"

            index_text = header + text
            if parent_expand > 0 and found != -1:
                p_start = max(0, found - parent_expand)
                p_end = min(len(clean_doc), found + len(text) + parent_expand)
                return_text = header + clean_doc[p_start:p_end]
            else:
                return_text = index_text

            out.append({
                "doc": doc_id,
                "i": i,
                "pages": pages,
                "text": index_text,
                "return_text": return_text,
            })
    return out


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [Counter(_tokenize(t)) for t in texts]
        self.doc_lens = [sum(d.values()) for d in self.docs]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        df: Counter[str] = Counter()
        for d in self.docs:
            for term in d:
                df[term] += 1
        n = len(self.docs)
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

    def score_query(self, query: str) -> np.ndarray:
        q_terms = _tokenize(query)
        scores = np.zeros(len(self.docs), dtype=np.float64)
        for idx, d in enumerate(self.docs):
            dl = self.doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            s = 0.0
            for t in q_terms:
                tf = d.get(t, 0)
                if tf:
                    s += self.idf.get(t, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_norm)
            scores[idx] = s
        return scores


def rrf_fuse(rankings: list[list[int]], top_k: int, k: int = 60) -> list[int]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank_pos, idx in enumerate(ranking, 1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank_pos)
    return [idx for idx, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]


class Qwen3CausalReranker:
    """Official yes/no logit reranker for Qwen/Qwen3-Reranker-*."""

    TASK = "Given a web search query, retrieve relevant passages that answer the query"
    PREFIX = (
        "<|im_start|>system\n"
        'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
        'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    )
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, model_name: str, device: str | None = None, max_length: int = 1536) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device).eval()
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.prefix_tokens = self.tokenizer.encode(self.PREFIX, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.SUFFIX, add_special_tokens=False)

    def score_pairs(self, query: str, docs: list[str], batch_size: int = 4) -> list[float]:
        pairs = [f"<Instruct>: {self.TASK}\n<Query>: {query}\n<Document>: {d}" for d in docs]
        scores: list[float] = []
        body_budget = self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        with torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                batch_pairs = pairs[start : start + batch_size]
                enc = self.tokenizer(
                    batch_pairs,
                    padding=False,
                    truncation="longest_first",
                    return_attention_mask=False,
                    max_length=body_budget,
                )
                enc["input_ids"] = [self.prefix_tokens + ids + self.suffix_tokens for ids in enc["input_ids"]]
                padded = self.tokenizer.pad(enc, padding=True, return_tensors="pt")
                padded = {k: v.to(self.device) for k, v in padded.items()}
                logits = self.model(**padded).logits[:, -1, :]
                pair_logits = torch.stack(
                    [logits[:, self.token_false_id], logits[:, self.token_true_id]], dim=1
                )
                probs = torch.nn.functional.log_softmax(pair_logits.float(), dim=1)[:, 1].exp()
                scores.extend(probs.cpu().tolist())
        return scores


def rerank_candidates(
    reranker_name: str,
    questions: list[dict],
    candidate_lists: list[list[dict]],
    top_k: int,
    device: str | None = None,
    score_parent: bool = False,
    active_splits: tuple[str, ...] = ("dev", "test"),
) -> tuple[list[list[dict]], float]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    low = reranker_name.lower()
    t0 = time.perf_counter()
    reranked: list[list[dict]] = []

    def _should_score(q: dict) -> bool:
        return q["split"] in active_splits and bool(q.get("evidence"))

    def _texts(cands: list[dict]) -> list[str]:
        return [c["return_text"] if (score_parent and "return_text" in c) else c["text"] for c in cands]

    if "qwen3-reranker" in low:
        reranker = Qwen3CausalReranker(reranker_name, device=dev)
        for q, cands in zip(questions, candidate_lists):
            if not _should_score(q):
                reranked.append(cands[:top_k])
                continue
            scores = reranker.score_pairs(q["text"], _texts(cands), batch_size=1)
            order = np.argsort(-np.asarray(scores), kind="stable")[:top_k]
            reranked.append([cands[i] for i in order])
        del reranker
    elif "jina-reranker-v3" in low:
        model = AutoModel.from_pretrained(reranker_name, dtype=torch.float32, trust_remote_code=True).to(dev).eval()
        for q, cands in zip(questions, candidate_lists):
            if not _should_score(q):
                reranked.append(cands[:top_k])
                continue
            texts = _texts(cands)
            with torch.inference_mode():
                res = model.rerank(q["text"], texts, top_n=top_k)
            reranked.append([cands[r["index"]] for r in res[:top_k]])
        del model
    elif "nemotron-3.5-rerank" in low:
        processor = AutoProcessor.from_pretrained(reranker_name, trust_remote_code=True)
        # 1B multimodal reranker fits 6GB VRAM cleanly in fp16 (or fp32 if room); use sdpa on Turing
        model_dtype = torch.float16 if dev.startswith("cuda") else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            reranker_name,
            trust_remote_code=True,
            dtype=model_dtype,
            attn_implementation="sdpa",
        ).to(dev).eval()
        for q, cands in zip(questions, candidate_lists):
            if not _should_score(q):
                reranked.append(cands[:top_k])
                continue
            scores = []
            for text in _texts(cands):
                inputs = processor.apply_chat_template(
                    [
                        {"role": "query", "content": [{"type": "text", "text": q["text"]}]},
                        {"role": "document", "content": [{"type": "text", "text": text}]},
                    ],
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(dev) for k, v in inputs.items()}
                with torch.inference_mode():
                    s = float(model(**inputs).logits.squeeze().float().item())
                scores.append(s)
            order = np.argsort(-np.asarray(scores), kind="stable")[:top_k]
            reranked.append([cands[i] for i in order])
        del model, processor
    else:
        ce = CrossEncoder(reranker_name, device=dev)
        for q, cands in zip(questions, candidate_lists):
            if not _should_score(q):
                reranked.append(cands[:top_k])
                continue
            pairs = [(q["text"], t) for t in _texts(cands)]
            scores = ce.predict(pairs, batch_size=2)
            order = np.argsort(-np.asarray(scores), kind="stable")[:top_k]
            reranked.append([cands[i] for i in order])
        del ce

    elapsed = time.perf_counter() - t0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return reranked, elapsed


def fact_ranks(ranked: list[dict], evidence: list[dict]) -> list[int | None]:
    ranks = []
    for fact in evidence:
        quotes = [normalize(q) for q in fact["quotes"]]
        hits = (
            rank
            for rank, chunk in enumerate(ranked, 1)
            if chunk["doc"] == fact["doc"]
            and any(q in normalize(chunk.get("return_text", chunk["text"])) for q in quotes)
        )
        ranks.append(next(hits, None))
    return ranks


def score(ranks: list[int | None]) -> dict[str, float]:
    found = [r for r in ranks if r is not None]
    recall = {f"recall@{k}": sum(r <= k for r in found) / len(ranks) for k in KS}
    return recall | {"rr": 1 / min(found) if found else 0.0}


def summarize(rows: list[dict]) -> dict[str, dict]:
    summary = {}
    for split in ("dev", "test"):
        scored = [r["scores"] for r in rows if r["split"] == split and r["scores"]]
        if not scored:
            summary[split] = {"answerable": 0}
            continue
        means = {m: round(sum(s[m] for s in scored) / len(scored), 4) for m in scored[0]}
        means["mrr"] = means.pop("rr")
        summary[split] = {"answerable": len(scored)} | means
    return summary


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def load_embedder(model_name: str, device: str | None = None) -> SentenceTransformer:
    cfg = _model_prompt_config(model_name)
    kwargs = {}
    if cfg["fp16_cuda"] and (device != "cpu") and torch.cuda.is_available():
        kwargs["model_kwargs"] = {"dtype": torch.float16}
    return SentenceTransformer(model_name, device=device, **kwargs)


def _cache_key(model_name: str, tag: str, texts: list[str]) -> Path:
    h = sha256(json.dumps([model_name, tag, texts], ensure_ascii=False).encode("utf-8"))[:24]
    cache_dir = ROOT / "corpus" / ".vec_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{h}.npy"


def encode_dense(
    model: SentenceTransformer | None,
    model_name: str,
    questions: list[dict],
    chunks: list[dict],
    batch_size: int,
    device: str | None = None,
) -> tuple[np.ndarray, float, float, str | None, str]:
    cfg = _model_prompt_config(model_name)
    doc_texts = [cfg["doc_prefix"] + c["text"] for c in chunks]
    q_texts = [cfg["query_prefix"] + q["text"] for q in questions]

    doc_cache = _cache_key(model_name, "docs", doc_texts)
    q_cache = _cache_key(model_name, f"q:{cfg['query_prompt_name']}", q_texts)

    model_revision = None
    device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")

    need_model = not (doc_cache.exists() and q_cache.exists())
    if need_model and model is None:
        model = load_embedder(model_name, device=device)
    if model is not None:
        model_revision = model.model_card_data.base_model_revision
        device_str = str(model.device)

    if doc_cache.exists():
        t_chunks = 0.0
        chunk_vecs = np.load(doc_cache)
    else:
        t0 = time.perf_counter()
        chunk_vecs = np.asarray(
            model.encode(doc_texts, normalize_embeddings=True, batch_size=batch_size), dtype=np.float32
        )
        t_chunks = time.perf_counter() - t0
        np.save(doc_cache, chunk_vecs)

    if q_cache.exists():
        t_queries = 0.0
        query_vecs = np.load(q_cache)
    else:
        t1 = time.perf_counter()
        q_kwargs: dict = {"normalize_embeddings": True, "batch_size": batch_size}
        if cfg["query_prompt_name"]:
            q_kwargs["prompt_name"] = cfg["query_prompt_name"]
        query_vecs = np.asarray(model.encode(q_texts, **q_kwargs), dtype=np.float32)
        t_queries = time.perf_counter() - t1
        np.save(q_cache, query_vecs)

    if need_model and model is not None:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    similarity = query_vecs @ chunk_vecs.T
    return similarity, t_chunks, t_queries, model_revision, device_str


def provenance(
    model_name: str,
    model_revision: str | None,
    device_str: str,
    questions_bytes: bytes,
    extra: dict | None = None,
) -> dict:
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    base = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "../app", ".", ":!results")),
        # The bytes git stores: a Windows checkout adds CR, which would change the hash by platform.
        "questions_sha256": sha256(questions_bytes.replace(b"\r\n", b"\n")),
        "snapshot_sha256": sha256(SNAPSHOT.read_bytes()),
        "chunks_sha256": snapshot["chunks_sha256"],
        "chunk_size": snapshot["chunk_size"],
        "overlap": snapshot["overlap"],
        "embedding_model": model_name,
        "embedding_revision": model_revision,
        "device": device_str,
        "sentence_transformers": sentence_transformers.__version__,
        "torch": torch.__version__,
    }
    if extra:
        base.update(extra)
    return base


def rank(model: SentenceTransformer, questions: list[dict], chunks: list[dict]) -> list[list[dict]]:
    similarity, _, _, _, _ = encode_dense(
        model, settings.embedding_model, questions, chunks, settings.embedding_batch_size
    )
    top = np.argsort(-similarity, axis=1, kind="stable")[:, : max(KS)]
    return [[chunks[i] for i in row] for row in top]


def question_row(question: dict, ranked: list[dict]) -> dict:
    ranks = fact_ranks(ranked, question.get("evidence", []))
    return {
        "id": question["id"],
        "split": question["split"],
        "fact_ranks": ranks,
        "scores": score(ranks) if ranks else None,
        "top": [f"{c['doc']}:{c['i']}" for c in ranked],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Margin retrieval on pinned corpus snapshot.")
    p.add_argument("--model", default=settings.embedding_model, help="Dense embedding model id")
    p.add_argument("--device", default=settings.embedding_device, help="Device override (cuda/cpu)")
    p.add_argument("--batch-size", type=int, default=None, help="Embedding batch size")
    p.add_argument("--hybrid", action="store_true", help="Fuse dense + Okapi BM25 via RRF (k=60)")
    p.add_argument("--bm25-only", action="store_true", help="Evaluate lexical Okapi BM25 only")
    p.add_argument("--reranker", default=None, help="Optional Stage-2 reranker HF model id")
    p.add_argument("--candidates", type=int, default=20, help="Stage-1 candidates sent to reranker")
    p.add_argument("--chunk-size", type=int, default=None, help="Override chunk size (in-memory re-chunk)")
    p.add_argument("--overlap", type=int, default=None, help="Override chunk overlap (in-memory re-chunk)")
    p.add_argument("--with-headers", action="store_true", help="Prepend [Document | Section] to chunks")
    p.add_argument(
        "--parent-expand",
        type=int,
        default=0,
        help="Expand returned chunk window by +/- N chars (parent-child retrieval)",
    )
    p.add_argument("--score-parent", action="store_true", help="Feed expanded parent text to reranker")
    p.add_argument("--split", choices=("all", "dev", "test"), default="all", help="Splits to print")
    p.add_argument("--inspect-dev", action="store_true", help="Print detailed dev misses and top chunks")
    p.add_argument("--out", default=None, help="Output JSON report path (default: evals/results/retrieval.json)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    docs = load_verified_docs()
    base_chunks = load_chunks()
    questions = load_questions()
    if check(questions, {d: normalize(t) for d, t in docs.items()}, base_chunks):
        raise SystemExit("labels have errors: run py -3 -m evals.check_labels")

    rechunked = (
        args.chunk_size is not None
        or args.overlap is not None
        or args.with_headers
        or args.parent_expand > 0
    )
    if rechunked:
        c_size = args.chunk_size or settings.chunk_size
        c_overlap = args.overlap if args.overlap is not None else settings.overlap
        chunks = build_experiment_chunks(
            docs,
            chunk_size=c_size,
            overlap=c_overlap,
            with_headers=args.with_headers,
            parent_expand=args.parent_expand,
        )
    else:
        c_size = settings.chunk_size
        c_overlap = settings.overlap
        chunks = base_chunks

    stage1_k = max(max(KS), args.candidates) if args.reranker else max(KS)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_chunks = 0.0
    t_queries = 0.0
    model_revision = None
    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    dense_sim = None
    if not args.bm25_only:
        batch_size = args.batch_size or (2 if "0.6b" in args.model.lower() else settings.embedding_batch_size)
        dense_sim, t_chunks, t_queries, model_revision, device_str = encode_dense(
            None, args.model, questions, chunks, batch_size, device=args.device
        )

    bm25 = BM25Index([c["text"] for c in chunks]) if (args.hybrid or args.bm25_only) else None

    stage1_lists: list[list[dict]] = []
    for qi, q in enumerate(questions):
        if args.bm25_only:
            bm_scores = bm25.score_query(q["text"])
            top_idx = np.argsort(-bm_scores, kind="stable")[:stage1_k].tolist()
        elif args.hybrid:
            dense_rank = np.argsort(-dense_sim[qi], kind="stable")[: max(stage1_k * 2, 50)].tolist()
            bm_scores = bm25.score_query(q["text"])
            bm_rank = np.argsort(-bm_scores, kind="stable")[: max(stage1_k * 2, 50)].tolist()
            top_idx = rrf_fuse([dense_rank, bm_rank], top_k=stage1_k)
        else:
            top_idx = np.argsort(-dense_sim[qi], kind="stable")[:stage1_k].tolist()
        stage1_lists.append([chunks[i] for i in top_idx])

    t_rerank = 0.0
    splits_to_show = ("dev", "test") if args.split == "all" else (args.split,)
    if args.reranker:
        ranked_lists, t_rerank = rerank_candidates(
            args.reranker,
            questions,
            stage1_lists,
            top_k=max(KS),
            device=args.device,
            score_parent=args.score_parent,
            active_splits=splits_to_show,
        )
    else:
        ranked_lists = [lst[: max(KS)] for lst in stage1_lists]

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    )

    rows = [question_row(q, ranked) for q, ranked in zip(questions, ranked_lists)]
    extra_prov = {
        "chunk_size": c_size,
        "overlap": c_overlap,
        "num_chunks": len(chunks),
        "with_headers": args.with_headers,
        "parent_expand": args.parent_expand,
        "hybrid_bm25_rrf": args.hybrid,
        "bm25_only": args.bm25_only,
        "reranker": args.reranker,
        "candidates": args.candidates if args.reranker else None,
        "encode_chunks_s": round(t_chunks, 2),
        "encode_queries_s": round(t_queries, 2),
        "rerank_s": round(t_rerank, 2),
        "peak_vram_mb": peak_vram_mb,
    }
    report = {
        "provenance": provenance(
            args.model, model_revision, device_str, (ROOT / "questions.toml").read_bytes(), extra=extra_prov
        ),
        "summary": summarize(rows),
        "questions": rows,
    }

    out_path = Path(args.out) if args.out else REPORT
    if not out_path.is_absolute():
        out_path = ROOT.parent / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    splits_to_show = ("dev", "test") if args.split == "all" else (args.split,)
    for split in splits_to_show:
        s = report["summary"][split]
        print(split, "  ".join(f"{m} {v}" for m, v in s.items()))
    print(
        f"chunks={len(chunks)}  encode_chunks={t_chunks:.2f}s  encode_queries={t_queries:.2f}s  "
        f"rerank={t_rerank:.2f}s  peak_vram={peak_vram_mb}MB"
    )
    for r in rows:
        if r["split"] in splits_to_show:
            print(r["id"], r["split"], "unanswerable" if r["scores"] is None else f"fact ranks {r['fact_ranks']}")

    if args.inspect_dev:
        chunk_lookup = {(c["doc"], c["i"]): c for c in chunks}
        print("\n=== DEV INSPECTION ===")
        for q, r in zip(questions, rows):
            if r["split"] != "dev" or r["scores"] is None:
                continue
            if all(rk is not None and rk <= 3 for rk in r["fact_ranks"]):
                continue
            print(f"\n[{q['id']}] ranks={r['fact_ranks']}  Q: {q['text']}")
            for fi, (fact, rk) in enumerate(zip(q.get("evidence", []), r["fact_ranks"]), 1):
                if rk is None or rk > 3:
                    print(f"  missed fact {fi} (doc={fact['doc']}, rank={rk}): {fact['quotes'][0][:120]}")
            for pos, cid in enumerate(r["top"][:3], 1):
                doc_id, idx_s = cid.split(":")
                snippet = " ".join(chunk_lookup[(doc_id, int(idx_s))]["text"].split())[:160]
                print(f"  top#{pos} {cid}: {snippet}")

    print(f"wrote {out_path.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
