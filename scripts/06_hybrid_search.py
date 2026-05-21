# scripts/06_hybrid_search.py
import os
import math
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


# ──────────────────────────────────────────────
# 1. Будуємо BM25-індекс
# ──────────────────────────────────────────────
print("Будуємо BM25 індекс...")
corpus_texts = (df["title"] + " " + df["abstract"]).tolist()
tokenized_corpus = [text.lower().split() for text in corpus_texts]
bm25 = BM25Okapi(tokenized_corpus)
print(f"BM25 готовий. Документів: {len(tokenized_corpus)}")


# ──────────────────────────────────────────────
# 2. Функції пошуку
# ──────────────────────────────────────────────
def bm25_search(query: str, top_k: int = TOP_K) -> list[dict]:
    """Повертає список {idx, title, score}"""
    tokens = query.lower().split()
    scores = bm25.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "idx": int(i),
            "id": f"paper_{i}",
            "title": df.iloc[i]["title"],
            "category": df.iloc[i]["category"],
            "year": int(df.iloc[i]["year"]),
            "score": float(scores[i]),
        }
        for i in top_indices
    ]


def vector_search(query: str, top_k: int = TOP_K) -> list[dict]:
    """Повертає список результатів з Pinecone."""
    vec = model.encode(query, normalize_embeddings=True).tolist()
    results = index.query(vector=vec, top_k=top_k, include_metadata=True)
    out = []
    for m in results["matches"]:
        meta = m["metadata"]
        out.append({
            "idx": None,            # не маємо локального індексу
            "id": m["id"],
            "title": meta["title"],
            "category": meta["category"],
            "year": meta["year"],
            "score": m["score"],
        })
    return out


def reciprocal_rank_fusion(
    list1: list[dict],
    list2: list[dict],
    k: int = 60,
    top_k: int = 5
) -> list[dict]:
    """
    RRF: score(d) = Σ 1/(k + rank(d))
    k=60 — стандартне значення з оригінальної статті Cormack et al. 2009.
    Маленьке k підсилює вплив топ-1, велике — вирівнює ранги.
    """
    rrf_scores: dict[str, float] = {}
    rrf_meta: dict[str, dict] = {}

    for rank, doc in enumerate(list1, start=1):
        doc_id = doc["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        rrf_meta[doc_id] = doc

    for rank, doc in enumerate(list2, start=1):
        doc_id = doc["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        rrf_meta[doc_id] = doc

    sorted_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:top_k]
    return [
        {**rrf_meta[doc_id], "rrf_score": rrf_scores[doc_id]}
        for doc_id in sorted_ids
    ]


def hybrid_search(query: str, top_k: int = 5, rrf_k: int = 60) -> tuple:
    bm25_res  = bm25_search(query, top_k=TOP_K)
    vec_res   = vector_search(query, top_k=TOP_K)
    hybrid    = reciprocal_rank_fusion(bm25_res, vec_res, k=rrf_k, top_k=top_k)
    return bm25_res[:top_k], vec_res[:top_k], hybrid


# ──────────────────────────────────────────────
# 3. Три демо-запити
# ──────────────────────────────────────────────
queries = [
    ("Точний термін",         "BERT fine-tuning"),
    ("Ім'я автора",           "Yann LeCun convolutional networks"),
    ("Перефразування",        "making computers understand human emotions from text"),
]

def print_list(items: list[dict], label: str):
    print(f"\n  ── {label} ──")
    for i, doc in enumerate(items, 1):
        score_key = "rrf_score" if "rrf_score" in doc else "score"
        print(f"  #{i} [{doc[score_key]:.5f}] {doc['title'][:70]}")
        print(f"       {doc['category']} | {doc['year']}")

print(f"\n{'='*65}")
print("  ПОРІВНЯННЯ МЕТОДІВ ПОШУКУ")
print(f"{'='*65}")

for query_label, query_text in queries:
    print(f"\n{'─'*65}")
    print(f"  Запит ({query_label}): \"{query_text}\"")
    bm25_r, vec_r, hybrid_r = hybrid_search(query_text)
    print_list(bm25_r,   "BM25 (топ-5)")
    print_list(vec_r,    "Векторний пошук (топ-5)")
    print_list(hybrid_r, "Гібридний RRF (топ-5, k=60)")

# ──────────────────────────────────────────────
# 4. Вплив параметра k у RRF
# ──────────────────────────────────────────────
print(f"\n{'='*65}")
print("  Вплив параметра k в RRF (запит: 'BERT fine-tuning')")
print(f"{'='*65}")
q_bm25, q_vec, _ = hybrid_search("BERT fine-tuning")

for k_val in [1, 10, 60]:
    fused = reciprocal_rank_fusion(q_bm25, q_vec, k=k_val, top_k=5)
    print(f"\n  k={k_val}:")
    for i, doc in enumerate(fused, 1):
        print(f"  #{i} [{doc['rrf_score']:.5f}] {doc['title'][:65]}")

print("\n--- Пояснення ---")
print("k=1:  топ-1 кожного списку отримує величезну перевагу → агресивне ранжування.")
print("k=60: вирівнює вклад позицій → стабільніший, менш чутливий до одного методу.")
