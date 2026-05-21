# scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


# ──────────────────────────────────────────────
# Допоміжна функція: кодуємо запит
# ──────────────────────────────────────────────
def encode_query(text: str) -> list[float]:
    """Перетворюємо рядок запиту на нормалізований вектор."""
    vec = model.encode(text, normalize_embeddings=True)
    return vec.tolist()


def print_results(results, label: str):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    matches = results.get("matches", [])
    if not matches:
        print("  Нічого не знайдено.")
        return
    for i, m in enumerate(matches, 1):
        meta = m["metadata"]
        score = m["score"]
        print(f"\n  #{i}  score={score:.4f}")
        print(f"  Назва:    {meta['title'][:80]}")
        print(f"  Категорія: {meta['category']}  |  Рік: {meta['year']}")
        print(f"  Абстракт: {meta['abstract'][:120]}...")


# ──────────────────────────────────────────────
# 1. Чистий семантичний пошук
# ──────────────────────────────────────────────
QUERY = "teaching machines to recognize objects in pictures"
query_vec = encode_query(QUERY)

results = index.query(vector=query_vec, top_k=TOP_K, include_metadata=True)
print_results(results, f'Семантичний пошук: "{QUERY}"')


# ──────────────────────────────────────────────
# 2. Пошук з фільтрацією
# ──────────────────────────────────────────────

# Приклад A: reinforcement learning, останні 5 років, категорія cs.LG
query_a = "reinforcement learning agent reward policy"
vec_a = encode_query(query_a)

results_a = index.query(
    vector=vec_a,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "category": {"$eq": "cs.LG"},
        "year": {"$gte": 2019}
    }
)
print_results(results_a, 'Фільтр A: reinforcement learning | cs.LG | рік >= 2019')

# Приклад B: старіші статті до 2015
results_b = index.query(
    vector=vec_a,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "year": {"$lt": 2015}
    }
)
print_results(results_b, 'Фільтр B: ті ж самі вектори | рік < 2015')

print("\n--- Коментар ---")
print("Фільтр A повертає нові роботи з cs.LG — очікуємо глибоке навчання, DQN, PPO тощо.")
print("Фільтр B повертає старіші статті — методи можуть бути класичними (Q-learning, табличні методи).")


# ──────────────────────────────────────────────
# 3. Порівняння метрик на локальних ембеддингах
# ──────────────────────────────────────────────
print(f"\n{'='*60}")
print("  Порівняння метрик схожості (локально)")
print(f"{'='*60}")

all_embeddings = np.load("embeddings/embeddings.npy")   # shape (N, 768)
query_np = np.array(query_vec)                           # shape (768,)

# Cosine similarity (для нормалізованих векторів = dot product)
cosine_scores = all_embeddings @ query_np
cosine_top5 = np.argsort(cosine_scores)[::-1][:TOP_K]

# Dot product (той самий результат, якщо обидва нормалізовані)
dot_scores = all_embeddings @ query_np
dot_top5 = np.argsort(dot_scores)[::-1][:TOP_K]

# L2 distance (менше = краще)
l2_scores = np.linalg.norm(all_embeddings - query_np, axis=1)
l2_top5 = np.argsort(l2_scores)[:TOP_K]


def print_local(indices, scores, label, reverse=False):
    print(f"\n  [{label}]")
    for rank, idx in enumerate(indices, 1):
        row = df.iloc[idx]
        score_val = scores[idx]
        print(f"  #{rank} score={score_val:.4f}  |  {row['title'][:70]}")


print_local(cosine_top5, cosine_scores, "Cosine similarity")
print_local(dot_top5, dot_scores, "Dot product")
print_local(l2_top5, l2_scores, "L2 distance (менше = ближче)")

print("\n--- Висновки ---")
print("Cosine і Dot product: результати ОДНАКОВІ, бо вектори нормалізовані (||v||=1).")
print("L2 distance: результати ДУЖЕ СХОЖІ, але порядок може трохи відрізнятися.")
print("Математично: L2²(a,b) = 2 - 2·cosine(a,b) для одиничних векторів.")
print("Без нормалізації Dot і Cosine розійшлися б: довші вектори мали б вищий dot product.")
