# scripts/02_embed.py
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = f"{OUTPUT_DIR}/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

# 1. Завантажуємо датасет
print("Завантажуємо датасет...")
df = pd.read_parquet(INPUT_FILE)
print(f"Завантажено статей: {len(df)}")

# 2. Готуємо тексти: title + [SEP] + abstract
# Токен [SEP] обов'язковий — модель specter2 навчена саме на такому форматі
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

# 3. Завантажуємо модель
print(f"\nЗавантажуємо модель {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)

# 4. Генеруємо ембеддинги
# normalize_embeddings=True → вектори одиничної довжини (норма = 1.0)
# Це потрібно для коректної роботи cosine similarity і dot product
print("\nГенеруємо ембеддинги...")
embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
)

# 5. Виводимо інформацію
print(f"\nКількість оброблених текстів: {len(embeddings)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")  # очікується 768
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")  # ~1.0

# 6-7. Зберігаємо
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"\nЗбережено в {OUTPUT_FILE}")
print(f"Форма масиву: {embeddings.shape}")
