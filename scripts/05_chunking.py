# scripts/05_chunking.py
import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
INDEX_FIXED    = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"
BATCH_SIZE = 100

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


# ──────────────────────────────────────────────
# 1. Обираємо 30 статей з найдовшими анотаціями
# ──────────────────────────────────────────────
df["abstract_len"] = df["abstract"].apply(lambda x: len(x.split()))
top30 = df.nlargest(30, "abstract_len").reset_index(drop=True)
print(f"Обрано {len(top30)} статей. Середня довжина: {top30['abstract_len'].mean():.0f} слів")


# ──────────────────────────────────────────────
# 2. Стратегія A: Fixed-size chunking
# ──────────────────────────────────────────────
CHUNK_SIZE = 80    # слів у чанку
OVERLAP = 15       # слів перекриття між сусідніми чанками

def fixed_size_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Розбиває текст на чанки фіксованого розміру зі зсувом."""
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = words[start: start + chunk_size]
        if len(chunk) < 10:          # ігноруємо крихітні залишки
            break
        chunks.append(" ".join(chunk))
    return chunks


# ──────────────────────────────────────────────
# 3. Стратегія B: Semantic chunking
# ──────────────────────────────────────────────
MAX_WORDS = 100    # максимум слів в одному семантичному чанку

def semantic_chunks(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """
    Об'єднує речення до досягнення ліміту слів.
    На відміну від fixed-size, межі чанків збігаються з кінцем речень.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_words: list[str] = []

    for sent in sentences:
        sent_words = sent.split()
        if len(current_words) + len(sent_words) > max_words and current_words:
            chunks.append(" ".join(current_words))
            current_words = sent_words
        else:
            current_words.extend(sent_words)

    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


# ──────────────────────────────────────────────
# 4. Створюємо індекси в Pinecone
# ──────────────────────────────────────────────
def ensure_index(name: str):
    existing = [idx.name for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Створюємо індекс '{name}'...")
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    else:
        print(f"Індекс '{name}' вже існує.")
    return pc.Index(name)

index_fixed    = ensure_index(INDEX_FIXED)
index_semantic = ensure_index(INDEX_SEMANTIC)


# ──────────────────────────────────────────────
# 5. Генеруємо чанки, ембеддинги і завантажуємо
# ──────────────────────────────────────────────
def upload_chunks(index, rows: pd.DataFrame, strategy_fn, strategy_name: str):
    vectors = []
    chunk_count = 0

    for _, row in tqdm(rows.iterrows(), total=len(rows), desc=f"{strategy_name} chunks"):
        text = row["title"] + " [SEP] " + row["abstract"]
        chunks = strategy_fn(text)

        for chunk_idx, chunk_text in enumerate(chunks):
            embedding = model.encode(chunk_text, normalize_embeddings=True).tolist()
            vectors.append({
                "id": f"{strategy_name}_{row['id']}_{chunk_idx}",
                "values": embedding,
                "metadata": {
                    "arxiv_id": str(row["id"]),
                    "title": str(row["title"]),
                    "chunk_text": chunk_text[:500],
                    "chunk_index": chunk_idx,
                    "year": int(row["year"]),
                    "category": str(row["category"]),
                }
            })
            chunk_count += 1

            # Завантажуємо батчами
            if len(vectors) >= BATCH_SIZE:
                index.upsert(vectors=vectors)
                vectors = []

    if vectors:
        index.upsert(vectors=vectors)

    print(f"  Завантажено {chunk_count} чанків для стратегії '{strategy_name}'")
    return chunk_count

n_fixed    = upload_chunks(index_fixed,    top30, fixed_size_chunks, "fixed")
n_semantic = upload_chunks(index_semantic, top30, semantic_chunks,   "semantic")

print(f"\nFixed-size: {n_fixed} чанків")
print(f"Semantic:   {n_semantic} чанків")


# ──────────────────────────────────────────────
# 6. Пошук по чанках
# ──────────────────────────────────────────────
TEST_QUERIES = [
    "neural network image classification",
    "probabilistic model uncertainty estimation",
    "language model text generation",
]

def search_chunks(index, query: str, top_k: int = 5, label: str = ""):
    vec = model.encode(query, normalize_embeddings=True).tolist()
    results = index.query(vector=vec, top_k=top_k, include_metadata=True)
    print(f"\n  [{label}] Запит: '{query}'")
    for i, m in enumerate(results["matches"], 1):
        meta = m["metadata"]
        print(f"  #{i} score={m['score']:.4f} | chunk #{meta['chunk_index']} | {meta['title'][:60]}")
        print(f"       {meta['chunk_text'][:100]}...")

print(f"\n{'='*60}")
print("  Результати пошуку по чанках")
print(f"{'='*60}")

for query in TEST_QUERIES:
    search_chunks(index_fixed,    query, label="Fixed-size")
    search_chunks(index_semantic, query, label="Semantic")

print("\n--- Аналіз ---")
print(f"Fixed-size overlap={OVERLAP} слів: може розрізати речення, але покриває весь текст рівномірно.")
print(f"Semantic: чанки завжди закінчуються на межі речення → більш осмислені ембеддинги.")
print(f"Більший overlap збільшує кількість чанків, але зменшує ризик втрати контексту на межах.")
