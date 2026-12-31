from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np
import open_clip
import torch

faiss.omp_set_num_threads(1)
torch.set_num_threads(1)

from .config import Settings
from .metadata import MetadataStore
from .query_pipeline import QueryPipeline

logger = logging.getLogger("retrieval.search")

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "of", "with", "and", "or", "is", "are",
    "to", "for", "by", "from", "as", "into", "near", "indoor", "scene", "containing",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class BM25Index:
    """Lightweight in-memory BM25 lexical index over image captions and object labels."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.n_docs = len(docs)
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = [Counter(d) for d in docs]
        self.doc_lens = np.array([len(d) for d in docs], dtype="float32")
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs > 0 else 1.0

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def score_all(self, query_text: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype="float32")
        q_terms = _tokenize(query_text)
        if not q_terms or self.n_docs == 0 or self.avgdl <= 0:
            return scores

        for term in set(q_terms):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, freq in enumerate(self.doc_freqs):
                tf = freq.get(term, 0)
                if tf > 0:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[i] / self.avgdl))
                    scores[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class IndexNotBuiltError(RuntimeError):
    pass


class VectorIndex:
    """Pure top-k search over a FAISS flat index + parallel id table."""

    def __init__(self, index: faiss.Index, ids: list[str]):
        if index.ntotal != len(ids):
            raise IndexNotBuiltError(
                f"Index has {index.ntotal} vectors but {len(ids)} ids were given"
            )
        self.index = index
        self.ids = ids
        self.id_set = set(ids)
        self.id_to_idx = {img_id: i for i, img_id in enumerate(ids)}

    @classmethod
    def load(cls, index_path: Path, ids_path: Path) -> "VectorIndex":
        if not index_path.exists() or not ids_path.exists():
            raise IndexNotBuiltError(
                f"Missing index at {index_path} or ids at {ids_path}. "
                "Run `python tools/build_index.py` first."
            )
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        index = faiss.read_index(str(index_path))
        return cls(index, ids)

    @property
    def num_images(self) -> int:
        return len(self.ids)

    def has_id(self, image_id: str) -> bool:
        return image_id in self.id_set

    def search_vector(self, vec: np.ndarray, k: int) -> list[dict]:
        k = min(k, self.num_images)
        if k <= 0:
            return []
        scores, idxs = self.index.search(vec, k)
        results: list[dict] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            results.append({"id": self.ids[idx], "score": float(score)})
        return results

    def search_batch(self, vecs: np.ndarray, k: int) -> list[list[tuple[int, float]]]:
        k = min(k, self.num_images)
        if k <= 0 or vecs.shape[0] == 0:
            return []
        scores, idxs = self.index.search(vecs, k)
        batch_hits: list[list[tuple[int, float]]] = []
        for row_scores, row_idxs in zip(scores, idxs):
            hits = [
                (int(idx), float(score))
                for score, idx in zip(row_scores, row_idxs)
                if idx >= 0
            ]
            batch_hits.append(hits)
        return batch_hits


def _minmax_norm(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    vmin = float(values.min())
    vmax = float(values.max())
    if vmax - vmin < 1e-9:
        return np.zeros_like(values, dtype="float32")
    return ((values - vmin) / (vmax - vmin)).astype("float32")


def _temporal_sort_key(img_id: str) -> tuple[int, int, str]:
    """Parse '08_1002.jpg' -> (8, 1002, '08_1002.jpg') for chronological sorting."""
    stem = Path(img_id).stem
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0].isdigit() and parts[-1].isdigit():
        return (int(parts[0]), int(parts[-1]), img_id)
    return (10**9, 10**9, img_id)


class SearchEngine:
    """Hybrid Dense (CLIP + 2nd-stage Rerank) + Sparse (BM25 Caption) SearchEngine."""

    def __init__(self, settings: Settings, metadata_store: MetadataStore | None = None):
        self.settings = settings
        self.metadata_store = metadata_store
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int], tuple[list[dict], str | None]] = OrderedDict()
        self._semaphore = asyncio.Semaphore(settings.encode_concurrency)
        self.vector_index = VectorIndex.load(settings.index_path, settings.ids_path)
        self.chronological_ids = sorted(self.vector_index.ids, key=_temporal_sort_key)
        self.chrono_pos = {img_id: i for i, img_id in enumerate(self.chronological_ids)}
        self.query_pipeline = QueryPipeline(settings)
        self._load_model()
        self._load_optional_reranker()
        self._build_bm25_index()

    def _load_model(self) -> None:
        s = self.settings
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model, _, _ = open_clip.create_model_and_transforms(
            s.embed_model_name, pretrained=s.embed_pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(s.embed_model_name)

    def _load_optional_reranker(self) -> None:
        self.rerank_embeddings: np.ndarray | None = None
        self.rerank_model = None
        self.rerank_tokenizer = None

        rerank_path = self.settings.rerank_embeddings_path
        if not rerank_path.exists():
            logger.info("No rerank embeddings at %s; running primary encoder only.", rerank_path)
            return

        try:
            emb = np.load(rerank_path).astype("float32")
            if emb.shape[0] != self.vector_index.num_images:
                logger.warning(
                    "Rerank rows (%d) != index size (%d); skipping.",
                    emb.shape[0],
                    self.vector_index.num_images,
                )
                return
            norms = np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)
            self.rerank_embeddings = np.ascontiguousarray(emb / norms)

            self.rerank_model, _, _ = open_clip.create_model_and_transforms(
                self.settings.rerank_model_name,
                pretrained=self.settings.rerank_pretrained,
                device=self.device,
            )
            self.rerank_model.eval()
            self.rerank_tokenizer = open_clip.get_tokenizer(self.settings.rerank_model_name)
            logger.info(
                "Loaded 2nd-stage reranker (%s / %s) shape=%s",
                self.settings.rerank_model_name,
                self.settings.rerank_pretrained,
                self.rerank_embeddings.shape,
            )
        except Exception as exc:  # noqa: BLE001
            self.rerank_embeddings = None
            self.rerank_model = None
            logger.warning("Failed to load optional reranker: %s", exc)

    def _build_bm25_index(self) -> None:
        self.bm25: BM25Index | None = None
        if self.metadata_store is None:
            return
        docs: list[list[str]] = []
        non_empty = 0
        for img_id in self.vector_index.ids:
            meta = self.metadata_store.get(img_id)
            if meta is None:
                docs.append([])
                continue
            raw_text = f"{meta.description} {' '.join(meta.classes)}"
            raw_text = raw_text.replace("couch", "couch sofa").replace(
                "cell phone", "cell phone smartphone"
            )
            toks = _tokenize(raw_text)
            if toks:
                non_empty += 1
            docs.append(toks)
        if non_empty > 0:
            self.bm25 = BM25Index(docs)
            logger.info("Built BM25 lexical index over %d captioned images.", non_empty)

    @property
    def num_images(self) -> int:
        return self.vector_index.num_images

    def has_id(self, image_id: str) -> bool:
        return self.vector_index.has_id(image_id)

    def _encode_texts_sync(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return np.ascontiguousarray(feats.cpu().numpy().astype("float32"))

    def _encode_rerank_text_sync(self, text: str) -> np.ndarray:
        assert self.rerank_model is not None and self.rerank_tokenizer is not None
        tokens = self.rerank_tokenizer([text]).to(self.device)
        with torch.no_grad():
            feats = self.rerank_model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return np.ascontiguousarray(feats.cpu().numpy().astype("float32"))

    async def encode_text(self, query: str) -> np.ndarray:
        async with self._semaphore:
            return await asyncio.to_thread(self._encode_texts_sync, [query])

    def _cache_get(self, key: tuple[str, int]) -> tuple[list[dict], str | None] | None:
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def _cache_put(self, key: tuple[str, int], value: tuple[list[dict], str | None]) -> None:
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.settings.search_cache_size:
                self._cache.popitem(last=False)

    def _search_pipeline_sync(
        self, raw_query: str, k: int
    ) -> tuple[list[dict], str | None]:
        weighted_queries, translated_en = self.query_pipeline.prepare_queries(raw_query)
        if not weighted_queries:
            return [], None

        primary_en = translated_en or weighted_queries[0].text
        texts = [wq.text for wq in weighted_queries]
        vecs = self._encode_texts_sync(texts)

        candidate_k = max(k, 200)
        batch_hits = self.vector_index.search_batch(vecs, candidate_k)

        rrf_k = self.settings.rrf_k
        rrf_scores: dict[int, float] = {}
        for wq, hits in zip(weighted_queries, batch_hits):
            for rank, (img_idx, _) in enumerate(hits, start=1):
                rrf_scores[img_idx] = rrf_scores.get(img_idx, 0.0) + (wq.weight / (rrf_k + rank))

        bm25_all: np.ndarray | None = None
        if self.bm25 is not None:
            bm25_all = self.bm25.score_all(primary_en)
            top_lex = np.argsort(-bm25_all)[:100]
            for rank, idx_np in enumerate(top_lex, start=1):
                idx = int(idx_np)
                if bm25_all[idx] <= 0:
                    break
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (0.55 / (rrf_k + rank))

        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:candidate_k]
        if not ranked_indices:
            return [], translated_en

        rrf_arr = np.array([rrf_scores[i] for i in ranked_indices], dtype="float32")
        score = _minmax_norm(rrf_arr)

        if self.rerank_embeddings is not None and self.rerank_model is not None:
            q_rerank = self._encode_rerank_text_sync(primary_en)[0]
            rerank_raw = self.rerank_embeddings[ranked_indices] @ q_rerank
            alpha = self.settings.rerank_alpha
            score = (1.0 - alpha) * score + alpha * _minmax_norm(rerank_raw)

        if bm25_all is not None:
            lex_sub = bm25_all[ranked_indices]
            if float(lex_sub.max()) > 0:
                score = 0.80 * score + 0.20 * _minmax_norm(lex_sub)

        order = np.argsort(-score)[:k]
        results = [
            {
                "id": self.vector_index.ids[ranked_indices[int(pos)]],
                "score": float(score[int(pos)]),
            }
            for pos in order
        ]
        return results, translated_en

    def similar_by_id(self, image_id: str, k: int = 60) -> list[dict]:
        idx = self.vector_index.id_to_idx.get(image_id)
        if idx is None:
            return []
        vec = self.vector_index.index.reconstruct(idx).reshape(1, -1)
        return self.vector_index.search_vector(vec, k)

    def temporal_neighbors(self, image_id: str, radius: int = 18) -> list[dict]:
        pos = self.chrono_pos.get(image_id)
        if pos is None:
            return []
        start = max(0, pos - radius)
        end = min(len(self.chronological_ids), pos + radius + 1)
        return [
            {
                "id": self.chronological_ids[i],
                "score": 1.0 if i == pos else max(0.1, 1.0 - abs(i - pos) * 0.02),
            }
            for i in range(start, end)
        ]

    async def search_with_meta(
        self, query: str, k: int
    ) -> tuple[list[dict], int, str | None]:
        key = (query.strip(), k)
        cached = self._cache_get(key)
        if cached is not None:
            results, translated_en = cached
            return results, 0, translated_en

        t0 = time.perf_counter()
        async with self._semaphore:
            results, translated_en = await asyncio.to_thread(
                self._search_pipeline_sync, query, k
            )
        took_ms = int((time.perf_counter() - t0) * 1000)

        self._cache_put(key, (results, translated_en))
        return results, took_ms, translated_en

    async def search(self, query: str, k: int) -> tuple[list[dict], int]:
        results, took_ms, _ = await self.search_with_meta(query, k)
        return results, took_ms