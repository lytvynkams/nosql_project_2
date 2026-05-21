# scripts/03_load_to_pinecone.py
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200  # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
existing_indexes = [idx.name for idx in pc.list_indexes()]
if INDEX_NAME not in existing_indexes:
    print(f"Створюємо індекс '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",  # specter2 рекомендує cosine similarity
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
    print("Індекс створено.")
else:
    print(f"Індекс '{INDEX_NAME}' вже існує.")

index = pc.Index(INDEX_NAME)

# 2. Завантажуємо дані
print("\nЗавантажуємо датасет і ембеддинги...")
df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
embeddings = np.load(INPUT_EMBEDDINGS)

print(f"Статей: {len(df)}, ембеддингів: {len(embeddings)}")
assert len(df) == len(embeddings), "Кількість записів і ембеддингів не збігається!"

# 3-4. Підготовка і завантаження батчами
print(f"\nЗавантажуємо в Pinecone батчами по {BATCH_SIZE}...")

total = len(df)
for start in tqdm(range(0, total, BATCH_SIZE), desc="Завантаження"):
    end = min(start + BATCH_SIZE, total)
    batch_df = df.iloc[start:end]
    batch_emb = embeddings[start:end]

    vectors = []
    for i, (_, row) in enumerate(batch_df.iterrows()):
        vectors.append({
            "id": f"paper_{start + i}",
            "values": batch_emb[i].tolist(),
            "metadata": {
                "arxiv_id": str(row["id"]),
                "title": str(row["title"]),
                "abstract": str(row["abstract"])[:500],   # обмеження 40KB на вектор
                "authors": str(row["authors"])[:200],
                "year": int(row["year"]),
                "category": str(row["category"]),
            }
        })

    index.upsert(vectors=vectors)

# 5. Підрахунок результату
stats = index.describe_index_stats()
print(f"\n✅ Завантаження завершено!")
print(f"Всього векторів в індексі: {stats['total_vector_count']}")
