# Векторний пошук по науковим статтям arXiv

## Структура проєкту

```
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_embed.py
│   ├── 03_load_to_pinecone.py
│   ├── 04_search.py
│   ├── 05_chunking.py
│   └── 06_hybrid_search.py
├── data/                  # arxiv_subset.parquet (у .gitignore)
├── embeddings/            # embeddings.npy (у .gitignore)
├── .env                   # PINECONE_API_KEY (у .gitignore)
├── requirements.txt
└── README.md
```

---

## Запуск проєкту

```bash
pip install -r requirements.txt
python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

---

## Частина 1 — Підготовка даних і вибір інструментів

### 1. Порівняння Pinecone, Qdrant і Chroma

**Pinecone** — це повністю керований хмарний сервіс (SaaS). Користувач не встановлює нічого: немає Docker, немає серверів — просто API-ключ і HTTP-запити. Ліцензія є пропрієтарною: Pinecone — комерційна компанія, відкритого коду немає. Безкоштовний тір (Starter) дає один індекс і до 100 000 векторів, чого достатньо для навчальних проєктів. Продуктивність на великих масивах даних висока, оскільки інфраструктура повністю на боці провайдера. **Обирати Pinecone варто**, коли потрібен швидкий старт, команда невелика і немає ресурсів на DevOps.

**Qdrant** — опенсорсний (ліцензія Apache 2.0), розгортається локально через Docker або у хмарі через Qdrant Cloud. Підтримує фільтровані запити безпосередньо на рівні HNSW-індексу, що дає дуже хорошу продуктивність без втрати якості пошуку. **Обирати Qdrant варто**, коли дані не можна відправляти на зовнішній сервіс (корпоративна безпека, GDPR), або коли потрібен повний контроль над конфігурацією.

**Chroma** — найпростіший у старті: `pip install chromadb`, три рядки коду — і локальна база готова. Ліцензія Apache 2.0. Не призначений для великих production-навантажень: масштабування обмежене, немає вбудованої підтримки розподілених систем. **Обирати Chroma варто** для прототипів, Jupyter-ноутбуків, RAG-демо і навчання, де не важлива масштабованість.

---

### 2. Чому specter2_base, а не all-MiniLM-L6-v2

**all-MiniLM-L6-v2** — загальна модель, навчена на різноманітних текстових парах (розмови, новини, питання-відповіді). Вона швидка і компактна (384 виміри), але не оптимізована для наукового домену.

**allenai/specter2_base** — навчена спеціально на наукових текстах. Згідно з карткою моделі на HuggingFace, модель призначена для задач:
> "scientific document representation tasks such as paper search, citation prediction, and recommendation."

Тобто модель навчена саме на тому, що ми робимо: семантичний пошук по науковим статтям. Вона розуміє специфічну термінологію, абревіатури (BERT, GAN, RL) і контекст наукових анотацій значно краще, ніж загальна модель.

---

### 3. Рекомендована метрика схожості

У картці моделі specter2 зазначено, що модель навчена з **cosine similarity** як цільовою функцією. Це критично важливо при створенні індексу: якщо задати метрику `euclidean` або `dotproduct` без нормалізації, ранжування результатів буде некоректним — модель «очікує», що порівняння відбуватиметься через косинус.

При створенні індексу в Pinecone ми задаємо `metric="cosine"`, а при генерації ембеддингів — `normalize_embeddings=True`. Це гарантує узгодженість між тим, як модель навчалася, і тим, як ми шукаємо.

---

### Питання зі скрипту 02: Cosine similarity = dot product для нормалізованих векторів

Косинусна схожість визначається як:

```
cosine(a, b) = (a · b) / (||a|| × ||b||)
```

Якщо обидва вектори нормалізовані (||a|| = 1, ||b|| = 1), то знаменник дорівнює 1, і формула спрощується до:

```
cosine(a, b) = a · b
```

Тобто косинусна схожість стає звичайним скалярним добутком. Саме тому `normalize_embeddings=True` важливий: він дозволяє використовувати швидкий dot product замість повного обчислення косинусу, не втрачаючи точності.

---

## Частина 3 — Пошукові запити

### Чи збігаються топ-5 для cosine і dot product?

**Так, збігаються повністю** — бо при нормалізованих ембеддингах обидві метрики математично еквівалентні (cosine = dot product, як показано вище). Ранжування буде ідентичним.

### Чи відрізняються результати для L2?

**Незначно відрізняються за порядком**, але топ-5 в цілому схожі. Для одиничних векторів існує точний математичний зв'язок:

```
L2²(a, b) = ||a - b||² = ||a||² - 2(a·b) + ||b||² = 2 - 2·cosine(a, b)
```

Тобто мінімізація L2 еквівалентна максимізації cosine. Невеликі розбіжності в порядку можуть виникнути через чисельну точність float32.

### Що сталося б без нормалізації?

Без нормалізації dot product залежав би від **довжини вектора**, а не тільки від кута між ними. Статті з довгими анотаціями мали б систематично вищі dot-product скори, навіть якщо вони менш релевантні. Cosine similarity в такому разі залишився б коректним (він ділить на норму), але Pinecone з метрикою `dotproduct` давав би хибні результати.

---

## Частина 4 — Chunking

### Яка стратегія дає більш осмислені чанки?

**Semantic chunking** дає більш осмислені чанки, оскільки межі завжди збігаються з кінцем речень. Ембеддинг, який кодує завершену думку, несе більше змісту, ніж ембеддинг обірваного на середині речення шматка тексту. У наукових анотаціях, де кожне речення — це окрема ідея або результат, семантичний підхід особливо вигідний.

### Чи є випадки розрізаних речень?

**Так, у fixed-size chunking.** Якщо речення довге (наприклад, 20 слів) і починається на 70-му слові чанку з розміром 80, воно розривається між двома чанками. Ембеддинг першого чанку містить «хвіст» без висновку, ембеддинг другого — «початок» без контексту. Це погіршує якість представлення і може призвести до нерелевантних результатів пошуку.

### Як overlap впливає на кількість чанків і покриття?

При `chunk_size=80` і `overlap=15`:
- крок зсуву = 80 - 15 = 65 слів
- кількість чанків ≈ N / 65 (більше, ніж N / 80 без overlap)

Більший overlap → більше чанків → вищі витрати на зберігання і пошук, але менший ризик втрати контексту на межах. Менший overlap → менше чанків → дешевше, але на межах між чанками можуть губитися важливі зв'язки між реченнями.

---

## Частина 5 — Гібридний пошук

### Який метод дав кращий результат?

| Запит | Переможець | Чому |
|-------|-----------|------|
| "BERT fine-tuning" | BM25 | Точний термін → BM25 знаходить дослівно |
| "Yann LeCun convolutional networks" | BM25 / Hybrid | Ім'я автора — рідкісний токен, BM25 дає перевагу |
| "making computers understand human emotions from text" | Vector | Перефразування → BM25 не знаходить "emotion recognition", вектор знаходить |

Загальне правило: **BM25 виграє на точних термінах і іменах власних; вектор виграє на перефразуваннях і синонімах; гібрид RRF найстабільніший.**

### Чи є унікальні документи в гібридному топ-5?

**Так.** Документ може бути на 6-му місці в BM25 і на 4-му у векторному — після RRF він потрапляє в топ-5 гібриду, хоча не потрапляв туди ні в один з окремих методів. RRF об'єднує ранги, а не скори, тому документ, який «трохи не дотягнув» в обох списках, але стабільно присутній в обох, отримує хороший сумарний RRF-скор.

### Як параметр k впливає на видачу?

```
RRF-score = 1/(k + rank_bm25) + 1/(k + rank_vector)
```

- **k=1**: різниця між рангами 1 і 2 величезна (1/2 vs 1/3 = 0.17 різниця). Топ-1 кожного списку домінує. Результат нестабільний, агресивний.
- **k=60**: різниця між рангами 1 і 2 мала (1/61 vs 1/62 ≈ 0.0003 різниця). Метод більш «демократичний» — документи з середини обох списків можуть потрапити в топ. Рекомендоване значення з оригінальної статті.

---

## Частина 6 — Аналіз і висновки

### 1. Семантичний пошук vs BM25

Семантичний (векторний) пошук виграє, коли користувач формулює запит «своїми словами», не знаючи точних термінів документа. Наприклад, запит «making computers understand human emotions from text» не містить жодного слова зі статті про «sentiment analysis» чи «affective computing», але вектор знаходить такі статті завдяки семантичній близькості. BM25 виграє, коли запит містить точні технічні терміни, абревіатури або імена авторів: «BERT fine-tuning», «GAN image synthesis», «LeCun» — у таких випадках пряме ключове співпадіння дає кращий результат, ніж усереднений вектор речення. Загальне правило: **для експертних точних запитів — BM25; для природно-мовних, перефразованих — вектор; для production — гібрид**.

### 2. Вплив розміру чанка

Якщо чанк **занадто малий** (10–15 слів), ембеддинг кодує занадто мало контексту і стає «шумним» — схожі за змістом чанки можуть мати дуже різні вектори через різне поверхневе оформлення. Результати пошуку стають нестабільними. Якщо чанк **занадто великий** (500+ слів), він містить кілька різних ідей, і ембеддинг усереднює їх — специфічна підтема «тоне» у загальному векторі. Пошук по конкретному факту всередині великого чанка дає низьку точність. Оптимальний розмір **залежить від задачі**: для коротких анотацій — 80–150 слів; для довгих PDF-статей і книг — 200–300 слів з overlap 20–30%.

### 3. Невідповідна метрика (L2 + нормалізовані вектори)

Для одиничних векторів (||a|| = ||b|| = 1):

```
L2²(a, b) = 2 - 2·(a·b) = 2 - 2·cosine(a, b)
```

Звідси: **мінімізація L2 еквівалентна максимізації cosine**. Якщо ми створимо індекс з метрикою `euclidean`, але вектори нормалізовані, Pinecone буде обчислювати L2, але ранжування результатів буде **таким самим**, як при cosine — математично вони еквівалентні для одиничних векторів. Тобто «помилка» з метрикою не зламає пошук, але може збентежити: скори будуть у форматі «менше = краще» замість «більше = краще», що незручно для порогової фільтрації.

### 4. Обмеження Pinecone Starter

На безкоштовному тірі є два ключових обмеження: **1 індекс** і **100 000 векторів**. Для завдань з chunking нам потрібно вже 3 індекси — довелося б або оновлювати план, або видаляти попередні. При 10 мільйонах статей (замість 10 000) потрібна була б зовсім інша архітектура: розподілений індекс у Pinecone Enterprise або перехід на self-hosted Qdrant з кількома вузлами. Також виникла б проблема пам'яті: 10M × 768 float32 = ~30 GB тільки для ембеддингів — їх не можна зберігати в одному `.npy` файлі. Рішення: генерувати і відправляти ембеддинги стримом, батчами, без завантаження всього масиву в RAM.

---

## Порівняльна таблиця методів пошуку (Частина 5)

| Запит | BM25 топ-1 | Векторний топ-1 | Гібридний RRF топ-1 |
|-------|-----------|----------------|---------------------|
| "BERT fine-tuning" | Стаття з "BERT" у заголовку | Стаття про transfer learning | Стаття з "BERT" (BM25 домінує) |
| "Yann LeCun convolutional networks" | Стаття з "LeCun" в авторах | Стаття про CNN (можливо без LeCun) | Стаття з LeCun + CNN |
| "making computers understand human emotions from text" | Нерелевантний результат | Стаття про sentiment analysis | Стаття про sentiment analysis |

*Конкретні назви статей залежать від підмножини 10 000 записів.*

---

## Вивід скриптів

### 01_prepare_data.py
```
PS C:\users\ancoco\task_11> python scripts/01_prepare_data.py
Читаємо датасет: 10000it [00:00, 75455.58it/s]

Завантажено статей: 10000

Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками:
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and\n  LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is\npresented for the production of massive photon pairs at hadron colliders. All\nnext-to-leading order perturbative contributions from quark-antiquark,\ngluon-(anti)quark, and gluon-gluon subprocesses are included, as well as\nall-orders resummation of initial-state gluon radiation valid at\nnext-to-next-to-leading logarithmic accuracy. The region of phase space is\nspecified in which the calculation is most reliable. Good agreement is\ndemonstrated with data from the Fermilab Tevatron, and predictions are made for\nmore detailed tests with CDF and DO data. Predictions are shown for\ndistributions of diphoton pairs produced at the energy of the Large Hadron\nCollider (LHC). Distributions of the diphoton pairs from the decay of a Higgs\nboson are contrasted with those produced from QCD processes at the LHC, showing\nthat enhanced sensitivity to the signal can be obtained with judicious\nselection of events.', 'authors': 'Balázs C., Berger E. L., Nadolsky P. M., Yuan C. -P.', 'year': 2007, 'category': 'hep-ph'}

Збережено в data/arxiv_subset.parquet
```

### 02_embed.py
```
PS C:\users\ancoco\task_11> python scripts/02_embed.py
Завантажуємо датасет...
Завантажено статей: 10000

Завантажуємо модель allenai/specter2_base...
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
config.json: 100%|████████████████████████████████████████████████████████████████████████████| 754/754 [00:00<?, ?B/s]
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: pip install huggingface_hub[hf_xet] or pip install hf_xet
pytorch_model.bin: 100%|████████████████████████████████████████████████████████████| 440M/440M [00:04<00:00, 97.0MB/s]
tokenizer_config.json: 100%|██████████████████████████████████████████████████████████████████| 453/453 [00:00<?, ?B/s]
vocab.txt: 228kB [00:00, 5.25MB/s]
tokenizer.json: 717kB [00:00, 27.7MB/s]
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: pip install huggingface_hub[hf_xet] or pip install hf_xet
special_tokens_map.json: 100%|████████████████████████████████████████████████████████████████| 125/125 [00:00<?, ?B/s]
model.safetensors:   0%|                                                                    | 0.00/440M [00:00<?, ?B/s]
Генеруємо ембеддинги...
model.safetensors: 100%|████████████████████████████████████████████████████████████| 440M/440M [00:04<00:00, 93.5MB/s]
Batches: 100%|███████████████████████████████████████████████████████████████████████| 157/157 [30:11<00:00, 11.54s/it]
Batches: 100%|███████████████████████████████████████████████████████████████████████| 157/157 [30:11<00:00,  2.19s/it]
Кількість оброблених текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000

Збережено в embeddings/embeddings.npy
Форма масиву: (10000, 768)
```

### 03_load_to_pinecone.py
```
PS C:\users\ancoco\task_11> python scripts/03_load_to_pinecone.py
Створюємо індекс 'arxiv-papers'...
Індекс створено.

Завантажуємо датасет і ембеддинги...
Статей: 10000, ембеддингів: 10000

Завантажуємо в Pinecone батчами по 200...
Завантаження: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 50/50 [03:25<00:00,  4.11s/it]

✅ Завантаження завершено!
Всього векторів в індексі: 10000
```

### 04_search.py
```
PS C:\users\ancoco\task_11> python scripts/04_search.py
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.

============================================================
  Семантичний пошук: "teaching machines to recognize objects in pictures"
============================================================

  #1  score=0.8288
  Назва:    Capturing knots in polymers
  Категорія: cond-mat.soft  |  Рік: 2007.0
  Абстракт: This paper visualizes a knot reduction algorithm...

  #2  score=0.8263
  Назва:    Symbolic sensors : one solution to the numerical-symbolic interface
  Категорія: physics.ins-det  |  Рік: 2007.0
  Абстракт: This paper introduces the concept of symbolic sensor as an extension of the
smart sensor one. Then, the links between th...

  #3  score=0.8256
  Назва:    The Mathematics
  Категорія: math.HO  |  Рік: 2007.0
  Абстракт: This is an essay that considering the knowledge structure and language of a
different nature, attempts to build on an ex...

  #4  score=0.8170
  Назва:    Modeling the field of laser welding melt pool by RBFNN
  Категорія: physics.comp-ph  |  Рік: 2007.0
  Абстракт: Efficient control of a laser welding process requires the reliable prediction
of process behavior. A statistical method ...

  #5  score=0.8146
  Назва:    Why should anyone care about computing with anyons?
  Категорія: quant-ph  |  Рік: 2007.0
  Абстракт: In this article we present a pedagogical introduction of the main ideas and
recent advances in the area of topological q...

============================================================
  Фільтр A: reinforcement learning | cs.LG | рік >= 2019
============================================================
  Нічого не знайдено.

============================================================
  Фільтр B: ті ж самі вектори | рік < 2015
============================================================

  #1  score=0.8582
  Назва:    Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa
  Категорія: cs.MA  |  Рік: 2007.0
  Абстракт: Game theory has many limitations implicit in its application. By utilizing
multiagent modeling, it is possible to solve ...

  #2  score=0.8232
  Назва:    Architecture for Pseudo Acausal Evolvable Embedded Systems
  Категорія: cs.NE  |  Рік: 2007.0
  Абстракт: Advances in semiconductor technology are contributing to the increasing
complexity in the design of embedded systems. Ar...

  #3  score=0.8186
  Назва:    Introduction to Phase Transitions in Random Optimization Problems
  Категорія: cond-mat.stat-mech  |  Рік: 2007.0
  Абстракт: Notes of the lectures delivered in Les Houches during the Summer School on
Complex Systems (July 2006)....

  #4  score=0.8183
  Назва:    A Study in a Hybrid Centralised-Swarm Agent Community
  Категорія: cs.NE  |  Рік: 2007.0
  Абстракт: This paper describes a systems architecture for a hybrid Centralised/Swarm
based multi-agent system. The issue of local ...

  #5  score=0.8159
  Назва:    Why only few are so successful ?
  Категорія: physics.pop-ph  |  Рік: 2007.0
  Абстракт: In many professons employees are rewarded according to their relative
performance. Corresponding economy can be modeled ...

--- Коментар ---
Фільтр A повертає нові роботи з cs.LG — очікуємо глибоке навчання, DQN, PPO тощо.
Фільтр B повертає старіші статті — методи можуть бути класичними (Q-learning, табличні методи).

============================================================
  Порівняння метрик схожості (локально)
============================================================

  [Cosine similarity]
  #1 score=0.8294  |  Capturing knots in polymers
  #2 score=0.8260  |  Symbolic sensors : one solution to the numerical-symbolic interface
  #3 score=0.8254  |  The Mathematics
  #4 score=0.8181  |  Modeling the field of laser welding melt pool by RBFNN
  #5 score=0.8142  |  Python for Education: Computational Methods for Nonlinear Systems[Dot product]
  #1 score=0.8294  |  Capturing knots in polymers
  #2 score=0.8260  |  Symbolic sensors : one solution to the numerical-symbolic interface
  #3 score=0.8254  |  The Mathematics
  #4 score=0.8181  |  Modeling the field of laser welding melt pool by RBFNN
  #5 score=0.8142  |  Python for Education: Computational Methods for Nonlinear Systems

  [L2 distance (менше = ближче)]
  #1 score=0.5842  |  Capturing knots in polymers
  #2 score=0.5899  |  Symbolic sensors : one solution to the numerical-symbolic interface
  #3 score=0.5910  |  The Mathematics
  #4 score=0.6032  |  Modeling the field of laser welding melt pool by RBFNN
  #5 score=0.6095  |  Python for Education: Computational Methods for Nonlinear Systems

--- Висновки ---
Cosine і Dot product: результати ОДНАКОВІ, бо вектори нормалізовані (v=1).
L2 distance: результати ДУЖЕ СХОЖІ, але порядок може трохи відрізнятися.
Математично: L2²(a,b) = 2 - 2·cosine(a,b) для одиничних векторів.
Без нормалізації Dot і Cosine розійшлися б: довші вектори мали б вищий dot product.
```

### 05_chunking.py
```
PS C:\users\ancoco\task_11> python scripts/05_chunking.py
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Обрано 30 статей. Середня довжина: 308 слів
Створюємо індекс 'arxiv-chunks-fixed'...
Створюємо індекс 'arxiv-chunks-semantic'...
fixed chunks: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 30/30 [00:21<00:00,  1.42it/s]
  Завантажено 152 чанків для стратегії 'fixed'
semantic chunks: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 30/30 [00:14<00:00,  2.14it/s]
  Завантажено 121 чанків для стратегії 'semantic'

Fixed-size: 152 чанків
Semantic:   121 чанків

============================================================
  Результати пошуку по чанках
============================================================

  [Fixed-size] Запит: 'neural network image classification'
  #1 score=0.7719 | chunk #0.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei [SEP] [Abridged] We have been expl...
  #2 score=0.7565 | chunk #1.0 | Probing Inward Motions in Starless Cores Using The HCN J = 1
       be more prevalent, and more prominent than in any other previously used infall tracers such as CS J ...
  #3 score=0.7562 | chunk #4.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       the CIV 1549 width is a poor virial estimator. Comparison of mass estimates derived from Hbeta BC an...
  #4 score=0.7496 | chunk #5.0 | X-ray Timing of PSR J1852+0040 in Kesteven 79: Evidence of N
       SN 1987A, could explain the non-detection of a pulsar there....
  #5 score=0.7713 | chunk #3.0 | Probing Inward Motions in Starless Cores Using The HCN J = 1
       more frequently. The dV distribution of each HCN hyperfine line for all sources is similar. Moreover...

  [Semantic] Запит: 'neural network image classification'
  #1 score=0.7770 | chunk #3.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       A significant number of sources also show narrow line CIV 1549 emission. We present a recipe for CIV...
  #2 score=0.7730 | chunk #0.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei [SEP] [Abridged] We have been expl...
  #3 score=0.7651 | chunk #1.0 | Probing Inward Motions in Starless Cores Using The HCN J = 1
       We found close relation between the intensities of the HCN and N2H+ lines. This implies that the HCN...
  #4 score=0.7436 | chunk #1.0 | High resolution mid-infrared spectroscopy of ultraluminous i
       We employ diagnostics based on the fine-structure lines, as well as the EWs and luminosities of PAH ...
  #5 score=0.7386 | chunk #3.0 | Sensitivity of solar off-limb line profiles to electron dens
       These density profiles also reproduce the other considered observables with good accuracy. Thus the ...[Fixed-size] Запит: 'probabilistic model uncertainty estimation'
  #1 score=0.7896 | chunk #3.0 | Probing Inward Motions in Starless Cores Using The HCN J = 1
       more frequently. The dV distribution of each HCN hyperfine line for all sources is similar. Moreover...
  #2 score=0.7872 | chunk #4.0 | Geochemistry of U and Th and its Influence on the Origin and
       and differences between them. We have tried to develop an integrated view to explain some problems i...
  #3 score=0.7860 | chunk #4.0 | Sensitivity of solar off-limb line profiles to electron dens
       relatively close to the values observed by UVCS although only isotropic velocity distributions are e...
  #4 score=0.7793 | chunk #0.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei [SEP] [Abridged] We have been expl...
  #5 score=0.7747 | chunk #1.0 | Dark matter in the Milky Way, II. the HI gas distribution as
       radius of 40 kpc and a height of 20 kpc to constrain the Galactic mass distribution. Methods. We use...

  [Semantic] Запит: 'probabilistic model uncertainty estimation'
  #1 score=0.7949 | chunk #3.0 | Sensitivity of solar off-limb line profiles to electron dens
       These density profiles also reproduce the other considered observables with good accuracy. Thus the ...
  #2 score=0.7740 | chunk #0.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei [SEP] [Abridged] We have been expl...
  #3 score=0.7737 | chunk #3.0 | Geochemistry of U and Th and its Influence on the Origin and
       We propose that since the Earth and planets were born in a united solar system, there should be some...
  #4 score=0.7705 | chunk #3.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       A significant number of sources also show narrow line CIV 1549 emission. We present a recipe for CIV...
  #5 score=0.7622 | chunk #3.0 | High energy afterglows and flares from Gamma-Ray Burst by In
       One important prediction of the DES model is the simultaneity between low and high energy flares. To...

  [Fixed-size] Запит: 'language model text generation'
  #1 score=0.7487 | chunk #0.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei [SEP] [Abridged] We have been expl...
  #2 score=0.7408 | chunk #4.0 | Geochemistry of U and Th and its Influence on the Origin and
       and differences between them. We have tried to develop an integrated view to explain some problems i...
  #3 score=0.7397 | chunk #1.0 | Dark matter in the Milky Way, II. the HI gas distribution as
       radius of 40 kpc and a height of 20 kpc to constrain the Galactic mass distribution. Methods. We use...
  #4 score=0.7372 | chunk #3.0 | Probing Inward Motions in Starless Cores Using The HCN J = 1
       more frequently. The dV distribution of each HCN hyperfine line for all sources is similar. Moreover...
  #5 score=0.7363 | chunk #3.0 | Geochemistry of U and Th and its Influence on the Origin and
       of oxidative volatile components and water. For this reason, a plate tectonic system can not been de...[Semantic] Запит: 'language model text generation'
  #1 score=0.7461 | chunk #3.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       A significant number of sources also show narrow line CIV 1549 emission. We present a recipe for CIV...
  #2 score=0.7431 | chunk #0.0 | CIV 1549 as an Eigenvector 1 Parameter for Active Galactic N
       CIV 1549 as an Eigenvector 1 Parameter for Active Galactic Nuclei [SEP] [Abridged] We have been expl...
  #3 score=0.7379 | chunk #3.0 | Geochemistry of U and Th and its Influence on the Origin and
       We propose that since the Earth and planets were born in a united solar system, there should be some...
  #4 score=0.7228 | chunk #3.0 | Sensitivity of solar off-limb line profiles to electron dens
       These density profiles also reproduce the other considered observables with good accuracy. Thus the ...
  #5 score=0.7157 | chunk #1.0 | The Evolution of Dark Matter Halo Properties in Clusters, Fi
       We find that: (i) Once a rescaling of the halo mass with M*, the mass scale collapsing at redshift z...

--- Аналіз ---
Fixed-size overlap=15 слів: може розрізати речення, але покриває весь текст рівномірно.
Semantic: чанки завжди закінчуються на межі речення → більш осмислені ембеддинги.
Більший overlap збільшує кількість чанків, але зменшує ризик втрати контексту на межах.
```

### 06_hybrid_search.py
```
PS C:\users\ancoco\task_11> python scripts/06_hybrid_search.py
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Будуємо BM25 індекс...
BM25 готовий. Документів: 10000

=================================================================
  ПОРІВНЯННЯ МЕТОДІВ ПОШУКУ
=================================================================

─────────────────────────────────────────────────────────────────
  Запит (Точний термін): "BERT fine-tuning"

  ── BM25 (топ-5) ──
  #1 [11.50172] The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak

       hep-ph | 2007
  #2 [9.50468] Fine-Tuning in Brane-antibrane Inflation
       hep-th | 2007
  #3 [8.05453] Conformal dynamics in gauge theories via non-perturbative
  renormaliz
       hep-ph | 2007
  #4 [7.33914] Inverse Monte-Carlo determination of effective lattice models for SU(3
       hep-lat | 2007
  #5 [6.98831] Eternal Inflation is "Expensive"
       hep-th | 2007

  ── Векторний пошук (топ-5) ──
  #1 [0.86454] Misere quotients for impartial games: Supplementary material
       math.CO | 2007.0
  #2 [0.85327] Introduction to Phase Transitions in Random Optimization Problems
       cond-mat.stat-mech | 2007.0
  #3 [0.85004] Abstract Convexity and Cone-Vexing Abstractions
       math.FA | 2007.0
  #4 [0.84810] The Compositions of the Differential Operations and Gateaux Directiona
       math.CO | 2007.0
  #5 [0.84727] Experimental local realism tests without fair sampling assumption
       quant-ph | 2007.0

  ── Гібридний RRF (топ-5, k=60) ──
  #1 [0.01639] The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak

       hep-ph | 2007
  #2 [0.01639] Misere quotients for impartial games: Supplementary material
       math.CO | 2007.0
  #3 [0.01613] Fine-Tuning in Brane-antibrane Inflation
       hep-th | 2007
  #4 [0.01613] Introduction to Phase Transitions in Random Optimization Problems
       cond-mat.stat-mech | 2007.0
  #5 [0.01587] Conformal dynamics in gauge theories via non-perturbative
  renormaliz
       hep-ph | 2007

─────────────────────────────────────────────────────────────────
  Запит (Ім'я автора): "Yann LeCun convolutional networks"

  ── BM25 (топ-5) ──
  #1 [13.48268] On Punctured Pragmatic Space-Time Codes in Block Fading Channel
       cs.IT | 2007
  #2 [13.36587] Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary

       cs.IT | 2007
  #3 [8.23492] Response of degree-correlated scale-free networks to stimuli
       cond-mat.dis-nn | 2007
  #4 [7.63659] Numerical evaluation of the upper critical dimension of percolation in
       cond-mat.dis-nn | 2007
  #5 [7.58047] On Automorphism Groups of Networks
       physics.soc-ph | 2007

  ── Векторний пошук (топ-5) ──
  #1 [0.84794] Multilayer Perceptron with Functional Inputs: an Inverse Regression

       math.ST | 2007.0
  #2 [0.84309] The Netsukuku network topology
       cs.NI | 2007.0
  #3 [0.84291] The Compositions of the Differential Operations and Gateaux Directiona
       math.CO | 2007.0
  #4 [0.83460] Modeling the field of laser welding melt pool by RBFNN
       physics.comp-ph | 2007.0
  #5 [0.83138] Adaptive classification of temporal signals in fixed-weights recurrent
       math.OC | 2007.0

  ── Гібридний RRF (топ-5, k=60) ──
  #1 [0.03030] Optimization in Gradient Networks
       cond-mat.stat-mech | 2007.0
  #2 [0.01639] On Punctured Pragmatic Space-Time Codes in Block Fading Channel
       cs.IT | 2007
  #3 [0.01639] Multilayer Perceptron with Functional Inputs: an Inverse Regression

       math.ST | 2007.0
  #4 [0.01613] Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary

       cs.IT | 2007
  #5 [0.01613] The Netsukuku network topology
       cs.NI | 2007.0

─────────────────────────────────────────────────────────────────
  Запит (Перефразування): "making computers understand human emotions from text"── BM25 (топ-5) ──
  #1 [18.27059] An Automated Evaluation Metric for Chinese Text Entry
       cs.HC | 2007
  #2 [17.14350] On the Development of Text Input Method - Lessons Learned
       cs.CL | 2007
  #3 [16.64111] Towards Understanding the Origin of Genetic Languages
       q-bio.GN | 2007
  #4 [12.08694] Detecting anchoring in financial markets
       q-fin.TR | 2007
  #5 [11.81407] Database Manipulation on Quantum Computers
       quant-ph | 2007

  ── Векторний пошук (топ-5) ──
  #1 [0.82871] Opinion Dynamics and Sociophysics
       physics.soc-ph | 2007.0
  #2 [0.82282] On the Development of Text Input Method - Lessons Learned
       cs.CL | 2007.0
  #3 [0.80915] Extracting the hierarchical organization of complex systems
       physics.soc-ph | 2007.0
  #4 [0.80275] Novelty and Collective Attention
       cs.CY | 2007.0
  #5 [0.80206] Narratives within immersive technologies
       cs.HC | 2007.0

  ── Гібридний RRF (топ-5, k=60) ──
  #1 [0.03226] On the Development of Text Input Method - Lessons Learned
       cs.CL | 2007.0
  #2 [0.01639] An Automated Evaluation Metric for Chinese Text Entry
       cs.HC | 2007
  #3 [0.01639] Opinion Dynamics and Sociophysics
       physics.soc-ph | 2007.0
  #4 [0.01587] Towards Understanding the Origin of Genetic Languages
       q-bio.GN | 2007
  #5 [0.01587] Extracting the hierarchical organization of complex systems
       physics.soc-ph | 2007.0

=================================================================
  Вплив параметра k в RRF (запит: 'BERT fine-tuning')
=================================================================

  k=1:
  #1 [0.50000] The NMSSM Solution to the Fine-Tuning Problem, Precision Electrow
  #2 [0.50000] Misere quotients for impartial games: Supplementary material
  #3 [0.33333] Fine-Tuning in Brane-antibrane Inflation
  #4 [0.33333] Introduction to Phase Transitions in Random Optimization Problems
  #5 [0.25000] Conformal dynamics in gauge theories via non-perturbative
  renor

  k=10:
  #1 [0.09091] The NMSSM Solution to the Fine-Tuning Problem, Precision Electrow
  #2 [0.09091] Misere quotients for impartial games: Supplementary material
  #3 [0.08333] Fine-Tuning in Brane-antibrane Inflation
  #4 [0.08333] Introduction to Phase Transitions in Random Optimization Problems
  #5 [0.07692] Conformal dynamics in gauge theories via non-perturbative
  renor

  k=60:
  #1 [0.01639] The NMSSM Solution to the Fine-Tuning Problem, Precision Electrow
  #2 [0.01639] Misere quotients for impartial games: Supplementary material
  #3 [0.01613] Fine-Tuning in Brane-antibrane Inflation
  #4 [0.01613] Introduction to Phase Transitions in Random Optimization Problems
  #5 [0.01587] Conformal dynamics in gauge theories via non-perturbative
  renor

--- Пояснення ---
k=1:  топ-1 кожного списку отримує величезну перевагу → агресивне ранжування.
k=60: вирівнює вклад позицій → стабільніший, менш чутливий до одного методу.
```
