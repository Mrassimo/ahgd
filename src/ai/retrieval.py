"""Hybrid Lexical Retrieval (BM25 + TF-IDF Cosine fused via RRF) with optional
dense embedding fusion.

In offline mode (default), ``HybridRetriever`` performs Hybrid Lexical Retrieval
combining BM25 and TF-IDF cosine similarity via Reciprocal Rank Fusion (RRF)
using pure Python and NumPy with zero external dependencies. When an optional
``embed_fn`` callable is supplied, it upgrades to true dense + sparse hybrid
retrieval by fusing dense embedding cosine rankings into the RRF score.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.ai.guardrails import REDACTED_MARKER, SMALL_CELL_THRESHOLD
from src.ai.sample_data import get_indicator_metadata, get_public_records

_TOKEN_REGEX = re.compile(r"[a-z0-9]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
        "what",
        "which",
        "who",
        "how",
        "show",
        "me",
        "find",
    }
)


def _tokenise(text: str) -> list[str]:
    tokens = _TOKEN_REGEX.findall(text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


@dataclass
class RetrievalHit:
    """Ranked search hit returned by ``HybridRetriever``."""

    doc_id: str
    title: str
    snippet: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _IndexedDoc:
    doc_id: str
    title: str
    text: str
    snippet: str
    tokens: list[str]
    term_freqs: Counter[str]
    metadata: dict[str, Any]


class HybridRetriever:
    """Hybrid Lexical Retrieval (BM25 + TF-IDF Cosine fused via RRF) with optional
    dense embedding fusion.

    Offline default: fuses BM25 lexical ranking and TF-IDF cosine similarity
    via Reciprocal Rank Fusion (RRF, ``rrf_k=60``) over SA2 health profiles and
    indicator metadata definitions.

    Optional dense mode: pass ``embed_fn: Callable[[list[str]], np.ndarray]``
    to enable true dense + sparse hybrid retrieval, fusing L2-normalised dense
    embedding cosine rankings alongside BM25 and TF-IDF in RRF.
    """

    def __init__(
        self,
        records: list[dict[str, Any]] | None = None,
        indicators: list[dict[str, Any]] | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rrf_k: int = 60,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.rrf_k = rrf_k
        self._embed_fn = embed_fn

        sa2_records = records if records is not None else get_public_records()
        ind_records = (
            indicators if indicators is not None else get_indicator_metadata()
        )

        self._docs: list[_IndexedDoc] = []
        self._vocab: dict[str, int] = {}
        self._idf_bm25: dict[str, float] = {}
        self._idf_tfidf: np.ndarray = np.zeros(0, dtype=np.float64)
        self._doc_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._dense_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._avg_doc_len: float = 1.0

        self._build_index(sa2_records, ind_records)

    @property
    def document_count(self) -> int:
        return len(self._docs)

    @property
    def retrieval_mode(self) -> str:
        """Return 'dense_sparse_hybrid' if embed_fn is configured, else 'hybrid_lexical_rrf'."""
        return "dense_sparse_hybrid" if self._embed_fn is not None else "hybrid_lexical_rrf"

    def _build_index(
        self,
        records: list[dict[str, Any]],
        indicators: list[dict[str, Any]],
    ) -> None:
        docs: list[_IndexedDoc] = []

        for rec in records:
            sa2_code = str(rec["sa2_code"])
            sa2_name = str(rec["sa2_name"])
            state_code = str(rec["state_code"])
            state_name = str(rec["state_name"])
            remoteness = str(rec["remoteness_category"])
            notes = str(rec.get("summary_notes", ""))

            pop = int(rec["population_total"])
            is_small_cell = (
                pop < SMALL_CELL_THRESHOLD
                or bool(rec.get("small_cell_suppressed"))
            )
            diab_val = rec.get("diabetes_prevalence")
            mh_val = rec.get("mental_health_rate")
            cvd_val = rec.get("cardiovascular_rate")
            gp_val = rec.get("gp_visits_per_capita")
            bb_val = rec.get("bulk_billing_rate")
            hosp_val = rec.get("avoidable_hospitalisations_per_100k")
            le_val = rec.get("life_expectancy")

            diab_str = (
                REDACTED_MARKER
                if (is_small_cell or diab_val is None)
                else f"{diab_val}%"
            )
            mh_str = (
                REDACTED_MARKER
                if (is_small_cell or mh_val is None)
                else f"{mh_val}%"
            )
            cvd_str = (
                REDACTED_MARKER
                if (is_small_cell or cvd_val is None)
                else f"{cvd_val}%"
            )
            gp_str = (
                REDACTED_MARKER
                if (is_small_cell or gp_val is None)
                else f"{gp_val} per capita"
            )
            bb_str = (
                REDACTED_MARKER
                if (is_small_cell or bb_val is None)
                else f"{bb_val}%"
            )
            hosp_str = (
                REDACTED_MARKER
                if (is_small_cell or hosp_val is None)
                else f"{float(hosp_val):.0f}/100k"
            )
            le_str = (
                REDACTED_MARKER
                if (is_small_cell or le_val is None)
                else f"{le_val} yrs"
            )

            text = (
                f"{sa2_name} ({sa2_code}) in {state_name} {state_code}, "
                f"{remoteness}. Population {pop}, "
                f"median age {rec['median_age']}, SEIFA IRSD {rec['seifa_irsd_score']} "
                f"(decile {rec['seifa_irsd_decile']}), diabetes prevalence "
                f"{diab_str}, mental health {mh_str}, "
                f"cardiovascular {cvd_str}, GP visits "
                f"{gp_str}, bulk-billing "
                f"{bb_str}, avoidable hospitalisations "
                f"{hosp_str}, "
                f"heat stress {rec['heat_stress_days']} days, life expectancy "
                f"{le_str}. {notes}"
            )
            snippet = (
                f"{sa2_name} ({state_code}, {remoteness}) — SEIFA {rec['seifa_irsd_score']}, "
                f"Diabetes {diab_str}, Avoidable hospitalisations "
                f"{hosp_str}, "
                f"Life expectancy {le_str}. {notes}"
            )
            tokens = _tokenise(text)
            docs.append(
                _IndexedDoc(
                    doc_id=f"sa2:{sa2_code}",
                    title=f"{sa2_name} ({state_code})",
                    text=text,
                    snippet=snippet,
                    tokens=tokens,
                    term_freqs=Counter(tokens),
                    metadata={
                        "doc_type": "sa2_profile",
                        "sa2_code": sa2_code,
                        "sa2_name": sa2_name,
                        "state_code": state_code,
                        "state_name": state_name,
                        "remoteness_category": remoteness,
                        "seifa_irsd_score": rec["seifa_irsd_score"],
                        "diabetes_prevalence": REDACTED_MARKER if (is_small_cell or diab_val is None) else diab_val,
                        "avoidable_hospitalisations_per_100k": (
                            REDACTED_MARKER
                            if (is_small_cell or hosp_val is None)
                            else hosp_val
                        ),
                        "life_expectancy": REDACTED_MARKER if (is_small_cell or le_val is None) else le_val,
                        "population_total": pop,
                        "_privacy_suppressed": is_small_cell,
                    },
                )
            )

        for ind in indicators:
            name = str(ind["indicator_name"])
            display = str(ind["display_name"])
            source = str(ind["source_agency"])
            desc = str(ind["description"])
            unit = str(ind["unit"])
            text = (
                f"Indicator {display} ({name}). Source: {source}. "
                f"Unit: {unit}. Reference range: {ind['reference_range']}. {desc}"
            )
            snippet = f"{display} [{unit}] ({source}): {desc}"
            tokens = _tokenise(text)
            docs.append(
                _IndexedDoc(
                    doc_id=f"indicator:{name}",
                    title=display,
                    text=text,
                    snippet=snippet,
                    tokens=tokens,
                    term_freqs=Counter(tokens),
                    metadata={
                        "doc_type": "indicator_metadata",
                        "indicator_name": name,
                        "source_agency": source,
                        "unit": unit,
                    },
                )
            )

        self._docs = docs
        n_docs = len(docs)
        if n_docs == 0:
            return

        self._avg_doc_len = (
            sum(len(d.tokens) for d in docs) / float(n_docs) or 1.0
        )

        # Build vocabulary and document frequencies.
        df: Counter[str] = Counter()
        for doc in docs:
            for term in doc.term_freqs:
                df[term] += 1

        vocab_terms = sorted(df.keys())
        self._vocab = {term: idx for idx, term in enumerate(vocab_terms)}
        n_vocab = len(vocab_terms)

        # BM25 IDF (Robertson-Sparck Jones smoothed).
        self._idf_bm25 = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        # TF-IDF smooth IDF vector and L2-normalised document matrix (NumPy).
        idf_arr = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in vocab_terms],
            dtype=np.float64,
        )
        self._idf_tfidf = idf_arr

        matrix = np.zeros((n_docs, n_vocab), dtype=np.float64)
        for row_idx, doc in enumerate(docs):
            if not doc.tokens:
                continue
            for term, count in doc.term_freqs.items():
                col_idx = self._vocab[term]
                # Sublinear TF scaling: 1 + log(tf)
                matrix[row_idx, col_idx] = (1.0 + math.log(count)) * idf_arr[col_idx]

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self._doc_matrix = matrix / norms

        if self._embed_fn is not None:
            raw_emb = np.asarray(
                self._embed_fn([d.text for d in docs]), dtype=np.float64
            )
            if raw_emb.ndim == 2 and raw_emb.shape[0] == n_docs:
                emb_norms = np.linalg.norm(raw_emb, axis=1, keepdims=True)
                emb_norms[emb_norms == 0.0] = 1.0
                self._dense_matrix = raw_emb / emb_norms

    def _bm25_scores(self, query_tokens: list[str]) -> np.ndarray:
        n_docs = len(self._docs)
        scores = np.zeros(n_docs, dtype=np.float64)
        if not query_tokens or n_docs == 0:
            return scores

        for idx, doc in enumerate(self._docs):
            doc_len = len(doc.tokens)
            denom_norm = self.bm25_k1 * (
                1.0 - self.bm25_b + self.bm25_b * (doc_len / self._avg_doc_len)
            )
            score = 0.0
            for term in query_tokens:
                tf = doc.term_freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf_bm25.get(term, 0.0)
                score += idf * (tf * (self.bm25_k1 + 1.0)) / (tf + denom_norm)
            scores[idx] = score
        return scores

    def _tfidf_cosine_scores(self, query_tokens: list[str]) -> np.ndarray:
        n_docs = len(self._docs)
        if not query_tokens or n_docs == 0 or len(self._vocab) == 0:
            return np.zeros(n_docs, dtype=np.float64)

        q_counts = Counter(query_tokens)
        q_vec = np.zeros(len(self._vocab), dtype=np.float64)
        for term, count in q_counts.items():
            col_idx = self._vocab.get(term)
            if col_idx is not None:
                q_vec[col_idx] = (1.0 + math.log(count)) * self._idf_tfidf[col_idx]

        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return np.zeros(n_docs, dtype=np.float64)
        q_vec /= q_norm
        return self._doc_matrix @ q_vec

    def _dense_cosine_scores(self, query: str) -> np.ndarray | None:
        if self._embed_fn is None or self._dense_matrix.size == 0:
            return None
        q_emb = np.asarray(self._embed_fn([query]), dtype=np.float64)
        if q_emb.ndim == 2:
            q_emb = q_emb[0]
        q_norm = float(np.linalg.norm(q_emb))
        if q_norm == 0.0:
            return np.zeros(len(self._docs), dtype=np.float64)
        return self._dense_matrix @ (q_emb / q_norm)

    def _search_internal(
        self,
        query: str,
        top_k: int = 5,
        doc_type: str | None = None,
        state_code: str | None = None,
        remoteness_category: str | None = None,
        mode: str = "rrf",
    ) -> list[RetrievalHit]:
        """Internal search supporting 'rrf', 'bm25', 'tfidf', and 'dense' modes."""
        if not query or not query.strip() or not self._docs:
            return []

        query_tokens = _tokenise(query)
        dense = self._dense_cosine_scores(query)
        if not query_tokens and dense is None:
            return []

        bm25 = self._bm25_scores(query_tokens)
        cosine = self._tfidf_cosine_scores(query_tokens)

        # Determine eligible indices after optional metadata filtering.
        eligible: list[int] = []
        state_upper = state_code.upper() if state_code else None
        for idx, doc in enumerate(self._docs):
            if doc_type and doc.metadata.get("doc_type") != doc_type:
                continue
            if state_upper and doc.metadata.get("state_code") != state_upper:
                continue
            if (
                remoteness_category
                and doc.metadata.get("remoteness_category") != remoteness_category
            ):
                continue
            has_signal = bm25[idx] > 0.0 or cosine[idx] > 0.0
            if dense is not None and dense[idx] > 0.0:
                has_signal = True
            if has_signal:
                eligible.append(idx)

        if not eligible:
            return []

        if mode == "bm25":
            ordered = sorted(eligible, key=lambda i: (-bm25[i], self._docs[i].doc_id))
            scored = [(float(bm25[i]), i) for i in ordered if bm25[i] > 0.0]
        elif mode == "tfidf":
            ordered = sorted(eligible, key=lambda i: (-cosine[i], self._docs[i].doc_id))
            scored = [(float(cosine[i]), i) for i in ordered if cosine[i] > 0.0]
        elif mode == "dense" and dense is not None:
            ordered = sorted(eligible, key=lambda i: (-dense[i], self._docs[i].doc_id))
            scored = [(float(dense[i]), i) for i in ordered if dense[i] > 0.0]
        else:
            bm25_order = sorted(eligible, key=lambda i: (-bm25[i], self._docs[i].doc_id))
            cos_order = sorted(eligible, key=lambda i: (-cosine[i], self._docs[i].doc_id))
            bm25_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(bm25_order)}
            cos_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(cos_order)}
            dense_rank: dict[int, int] | None = None
            if dense is not None:
                dense_order = sorted(
                    eligible, key=lambda i: (-dense[i], self._docs[i].doc_id)
                )
                dense_rank = {doc_idx: rank + 1 for rank, doc_idx in enumerate(dense_order)}

            scored = []
            for idx in eligible:
                rrf_score = (1.0 / (self.rrf_k + bm25_rank[idx])) + (
                    1.0 / (self.rrf_k + cos_rank[idx])
                )
                if dense_rank is not None:
                    rrf_score += 1.0 / (self.rrf_k + dense_rank[idx])
                scored.append((rrf_score, idx))
            scored.sort(key=lambda pair: (-pair[0], self._docs[pair[1]].doc_id))

        hits: list[RetrievalHit] = []
        for score_val, idx in scored[: max(1, top_k)]:
            doc = self._docs[idx]
            meta = dict(doc.metadata)
            meta["bm25_score"] = round(float(bm25[idx]), 4)
            meta["tfidf_cosine"] = round(float(cosine[idx]), 4)
            meta["retrieval_mode"] = self.retrieval_mode
            if dense is not None:
                meta["dense_cosine"] = round(float(dense[idx]), 4)
            hits.append(
                RetrievalHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    snippet=doc.snippet,
                    score=round(float(score_val), 6),
                    metadata=meta,
                )
            )
        return hits

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type: str | None = None,
        state_code: str | None = None,
        remoteness_category: str | None = None,
    ) -> list[RetrievalHit]:
        """Search SA2 profiles and indicator metadata using RRF fusion."""
        return self._search_internal(
            query=query,
            top_k=top_k,
            doc_type=doc_type,
            state_code=state_code,
            remoteness_category=remoteness_category,
            mode="rrf",
        )

    def evaluate_retrieval(
        self,
        queries_with_relevant_ids: list[tuple[str, Iterable[str]]],
    ) -> dict[str, dict[str, float]]:
        """Evaluate Recall@3, Recall@5, and MRR for BM25-only, TF-IDF-only, and RRF fusion.

        Args:
            queries_with_relevant_ids: Sequence of ``(query, relevant_doc_ids)`` pairs,
                where ``relevant_doc_ids`` contains canonical doc IDs such as
                ``"sa2:701021014"`` or ``"indicator:seifa_irsd_score"``.

        Returns:
            Dict keyed by ``"bm25_only"``, ``"tfidf_only"``, ``"rrf_fusion"``
            (and ``"dense_only"`` if ``embed_fn`` is configured), each containing
            ``recall_at_3``, ``recall_at_5``, and ``mrr``.
        """
        modes: list[tuple[str, str]] = [
            ("bm25_only", "bm25"),
            ("tfidf_only", "tfidf"),
            ("rrf_fusion", "rrf"),
        ]
        if self._embed_fn is not None and self._dense_matrix.size > 0:
            modes.append(("dense_only", "dense"))

        results: dict[str, dict[str, float]] = {}
        total_queries = len(queries_with_relevant_ids)
        if total_queries == 0:
            for label, _ in modes:
                results[label] = {"recall_at_3": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
            return results

        for label, mode in modes:
            r3_sum = 0.0
            r5_sum = 0.0
            mrr_sum = 0.0
            for query, rel_ids in queries_with_relevant_ids:
                rel_set = set(rel_ids)
                if not rel_set:
                    continue
                hits = self._search_internal(query, top_k=10, mode=mode)
                hit_ids = [h.doc_id for h in hits]
                r3_sum += len(rel_set.intersection(hit_ids[:3])) / len(rel_set)
                r5_sum += len(rel_set.intersection(hit_ids[:5])) / len(rel_set)
                rr = 0.0
                for rank, doc_id in enumerate(hit_ids, start=1):
                    if doc_id in rel_set:
                        rr = 1.0 / rank
                        break
                mrr_sum += rr
            results[label] = {
                "recall_at_3": round(r3_sum / total_queries, 4),
                "recall_at_5": round(r5_sum / total_queries, 4),
                "mrr": round(mrr_sum / total_queries, 4),
            }
        return results
