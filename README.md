# 🤖 GPT Text Generator

Символьная языковая модель на **Transformer (GPT)** с валидацией, early stopping, веб-интерфейсом и Rich UI.

---

## ⚡ Ключевые возможности

-  **GPT Architecture** - Causal Self-Attention + MLP блоки (NO LSTM)
-  **Train/Val split 90/10** - честная оценка качества
-  **Early stopping** - автоматическое предотвращение переобучения (patience=2–5)
-  **Vocabulary в чекпоинте** - генерация без исходных данных
-  **CSV логирование** - полная история метрик для анализа
-  **Управляемое сэмплирование** - temperature, top-k, top-p
-  **Rich UI** - прогресс-бары, таблицы, typewriter эффект
-  **Flask Web Interface** - ChatGPT-style UI с потоковой генерацией
-  **Авторизация** - JWT-based сессии, сохранение чатов

---

## Установка

```powershell
# 1. Создать виртуальное окружение
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Установить зависимости
pip install -r requirements.txt

# 3. Подготовить данные
# Положите .txt файлы в data/raw/
```

---

## Использование

### Обучение

```powershell
# Быстрый старт с GPT-4 параметрами
python -m src.train \
  --data_dir data/raw \
  --seq_len 128 \
  --batch_size 128 \
  --n_layer 4 \
  --n_head 4 \
  --n_embd 256 \
  --dropout 0.1 \
  --learning_rate 3e-4 \
  --weight_decay 0.01 \
  --min_epochs 3 \
  --max_epochs 10 \
  --train_ratio 0.90 \
  --device cuda:0 \
  --patience 2

# Продолжить обучение с чекпоинта
python -m src.train \
  --resume_from outputs/checkpoints/last.pt \
  --max_epochs 15 \
  --device cuda:0
```

**Основные параметры (GPT):**

- `--seq_len` / `--block_size` — длина контекста (128–512)
- `--n_layer` / `--num_layers` — число Transformer блоков (4–12)
- `--n_head` — число attention heads (4–8, должен делить n_embd)
- `--n_embd` / `--embed_dim` — размер эмбеддингов (256–512)
- `--dropout` — вероятность dropout (0.1–0.3)
- `--batch_size` — размер батча (64–256)
- `--learning_rate` — начальный LR (1e-4 до 5e-4)
- `--weight_decay` — L2 регуляризация (0.01)
- `--train_ratio` — доля данных в train (0.8–0.95)
- `--patience` — early stopping терпение (2–5 эпох)
- `--device` — устройство (cuda:0, cuda:1, cpu)

**CLI Алиасы:** Поддерживаются оба стиля флагов — `--n_embd` и `--embed_dim`, `--n_layer` и `--num_layers`, etc.

**Что происходит:**

- Автоматический split по `train_ratio` (90/10 по умолчанию)
- Валидация и логирование после каждой эпохи
- Early stopping после `patience` эпох без улучшения val_loss (минимум `min_epochs`)
- Сохранение `best.pt` (лучший по валидации) и `last.pt` (последний)
- Промежуточные чекпоинты каждые 500 шагов: `step_0000500.pt`, `step_0001000.pt`, ...
- CSV логирование всех метрик в `outputs/logs/metrics.csv`
- Checkpoint содержит: model_state, optimizer_state, epoch, step, vocab_size, **vocab_itos**, arch='gpt'

---

### Генерация

```powershell
# Консольная генерация с GPT
python -m src.generate \
  --checkpoint outputs\checkpoints\best.pt \
  --seq_len 128 \
  --embed_dim 256 \
  --num_layers 4 \
  --dropout 0.1 \
  --prompt "Напиши короткий абзац про преимущества GPT над LSTM" \
  --max_new_tokens 300 \
  --temperature 0.7 \
  --top_k 40 \
  --top_p 0.9
```

**Важно:** Параметры архитектуры (seq_len, embed_dim, num_layers, dropout) должны совпадать с теми, что использовались при обучении, иначе загрузка state_dict провалится. Проверяйте их в логах обучения или в `outputs/logs/metrics.csv`.

**Параметры:**

- `--checkpoint` - путь к модели (обязательно)
- `--seq_len` / `--block_size` — длина контекста (128–512)
- `--embed_dim` / `--n_embd` — размер эмбеддингов (256–512)
- `--num_layers` / `--n_layer` — число слоев (4–12)
- `--dropout` — dropout вероятность (0.1–0.3)
- `--prompt` - начальный текст (по умолчанию: "")
- `--max_new_tokens` - сколько символов генерировать (по умолчанию: 100)
- `--temperature` - случайность 0.1–2.0 (по умолчанию: 1.0)
  - < 0.7: консервативно, повторяющиеся шаблоны
  - 0.7–1.0: баланс
  - > 1.0: креативно, может "уйти в космос"
- `--top_k` - top-k sampling, 0=выкл (по умолчанию: 40)
- `--top_p` - nucleus sampling, 0=выкл (по умолчанию: 0.9)

**Особенность:** Не требует `--data_dir` (vocabulary загружается из чекпоинта через ключ `vocab_itos`)!

---

### Оценка

```powershell
python -m src.evaluate --checkpoint outputs\checkpoints\best.pt
```

**Важно:** Оценка использует **только валидационную выборку** (10% данных по умолчанию). Модель автоматически отклонит чекпоинт с arch != 'gpt'.

**Метрики:**

- **Perplexity** - exp(cross_entropy_loss), ниже = лучше
  - Отлично: < 5
  - Хорошо: 5–10
  - Требует улучшения: > 10
- **BLEU score** - мера совпадения n-грамм с референсом (0-100 scale)
  - Выше = лучше
  - Для символьного уровня обычно ниже, чем для слов

---

### Веб-интерфейс

```powershell
# Запуск Flask-сервера с Socket.IO для потоковой генерации
$env:SEQ_LEN=128
$env:EMBED_DIM=256
$env:NUM_LAYERS=4
$env:DROPOUT=0.1
$env:N_HEAD=4

python -m src.web_interface --checkpoint outputs/checkpoints/best.pt
```

Откройте в браузере: **http://localhost:5000**

**Возможности UI:**

-  Современный тёмный дизайн в стиле ChatGPT
-  Создание и управление чатами/папками
-  Авторизация (регистрация/вход/гость)
-  Локальное хранение истории диалогов (localStorage)
-  Настройки генерации (temperature, top-k, top-p, max_length)
-  Потоковая генерация через Socket.IO (символ за символом)
-  Статус модели в реальном времени ("Онлайн" / "Генерация" / "Оффлайн")
-  Health endpoint: `/health` и `/api/health` (показывает model_loaded, arch, params)

**Переменные окружения для веб-сервера:**

- `SEQ_LEN` — block_size модели
- `EMBED_DIM` — n_embd
- `NUM_LAYERS` — n_layer
- `DROPOUT` — dropout вероятность
- `N_HEAD` — число attention heads

Эти параметры **должны совпадать** с теми, что использовались при обучении чекпоинта. Иначе загрузка state_dict провалится. Сервер автоматически логирует ошибку в консоль и в `/health` → `last_error`.

**Архитектура:**

- Backend: Flask + Flask-SocketIO (eventlet/threading)
- Frontend: Vanilla JS + Socket.IO client
- Авторизация: JWT-style токены, PBKDF2 для паролей
- Хранение: JSON-файл `outputs/users.json` для пользователей/сессий
- Чаты: localStorage (ключи `ltg_*`)

**Troubleshooting:**

- Если видите "demo mode" в ответах — модель не загружена. Проверьте `/health`:
  - `model_loaded: false` → параметры окружения не совпадают с чекпоинтом или чекпоинт отсутствует.
  - `last_error` покажет причину (например, "Error: size mismatch for ...").
- Если UI показывает "Оффлайн" — Socket.IO не подключился. Убедитесь, что открываете именно http://localhost:5000, а не file:// или другой хост.
- Если ответы "каша/мусор" — слишком высокая temperature/top-k. Попробуйте консервативные настройки:
  - Temperature: 0.5–0.7
  - Top-K: 20–40
  - Top-P: 0.8–0.9
  - Или дообучите модель ещё несколько эпох для стабилизации.

---

## Структура

```text
src/
  ├── train.py            # Обучение GPT с валидацией и early stopping
  ├── generate.py         # Консольная генерация с temperature/top-k/top-p
  ├── evaluate.py         # Оценка perplexity и BLEU на validation set
  ├── web_interface.py    # Flask + Socket.IO веб-сервер
  ├── model_gpt.py        # GPT архитектура (CausalSelfAttention + MLP)
  ├── model_lstm.py       # Stub для обратной совместимости (raises error)
  ├── data.py             # DataLoader с автоматическим train/val split
  ├── vocab.py            # Символьный словарь (CharVocab)
  ├── config.py           # Конфигурация и CLI парсер
  ├── logger.py           # CSV логирование метрик
  ├── visual.py           # Rich UI (прогресс-бары, таблицы, typewriter)
  ├── templates/
  │   └── index.html      # HTML UI веб-интерфейса
  └── static/
      ├── css/
      │   └── style.css   # Стили (тёмная тема ChatGPT-style)
      └── js/
          ├── main.js     # Frontend логика + Socket.IO
          └── socket.io.min.js
data/
  ├── raw/                # Текстовые файлы для обучения (.txt)
  └── processed/          # Готовые корпусы (5gb_corpus.txt, grandmaster_sample.txt, etc.)
outputs/
  ├── checkpoints/        # best.pt, last.pt, step_*.pt
  ├── logs/               # metrics.csv
  └── users.json          # Пользователи и сессии (для веб-интерфейса)
scripts/
  ├── prepare_corpus.py       # Создание корпусов из HF datasets
  ├── dataset_presets.json    # Готовые конфигурации (5gb_mix, grandmaster_pro_max)
  └── check_cuda.py           # Утилита проверки GPU
.github/
  └── copilot-instructions.md # Инструкции для AI-агентов
MIGRATION_GPT.md              # Гайд по миграции с LSTM на GPT
```

---

## 🎯 Архитектура модели

### GPT (Generative Pre-trained Transformer)

Проект использует **decoder-only Transformer** архитектуру с causal masking:

```python
class GPTModel(nn.Module):
    def __init__(self, config: GPTConfig):
        # Token + Position embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        
        # N Transformer blocks
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        
        # Final layer norm + output projection
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
```

**Ключевые компоненты:**

1. **CausalSelfAttention** - multi-head attention с triangular mask (не видит будущее)
2. **MLP** - 2-layer feedforward с GELU активацией
3. **Residual connections** - skip connections вокруг каждого блока
4. **Layer Normalization** - нормализация перед каждым sub-layer (pre-norm)
5. **Dropout** - регуляризация на attention weights и MLP

**Преимущества над LSTM:**

-  Параллелизм обучения (self-attention vs. sequential RNN)
-  Длинные зависимости через прямое внимание, а не gradients через время
-  Лучше масштабируется (больше слоёв/голов → больше capacity)
-  Современная экосистема (Flash Attention, KV-cache, etc.)

---

## 🔧 Конфигурация и гиперпараметры

### Рекомендуемые настройки

**Маленькая модель (быстрое тестирование):**

```powershell
--seq_len 128
--n_layer 2
--n_head 4
--n_embd 128
--dropout 0.1
--batch_size 64
```

**Средняя модель (баланс скорости/качества):**

```powershell
--seq_len 128
--n_layer 4
--n_head 4
--n_embd 256
--dropout 0.1
--batch_size 128
```

**Большая модель (максимальное качество, требует GPU):**

```powershell
--seq_len 256
--n_layer 8
--n_head 8
--n_embd 512
--dropout 0.2
--batch_size 64
```

### Правила подбора

- **n_embd** должен делиться на **n_head** без остатка (каждая голова получает embed_dim/n_head)
- **seq_len** (block_size) — чем больше, тем длиннее контекст, но квадратичная сложность attention
- **dropout** — увеличивайте при переобучении (val_loss растёт, train_loss падает)
- **batch_size** — максимальный, который влезает в память; градиенты стабильнее

---

## Подготовка больших корпусов

Для обучения модели на уровне GPT используйте скрипт сборки из Hugging Face datasets:

```powershell
# Пресет 5GB (Wikitext + OpenWebText + BookCorpus + CodeParrot + Alpaca)
python scripts/prepare_corpus.py --preset 5gb_mix --output data/processed/5gb_corpus.txt

# GrandMaster-PRO-MAX датасет (Vikhrmodels)
python scripts/prepare_corpus.py --preset grandmaster_pro_max --output data/processed/grandmaster.txt --target-size-mb 1024
```

**Ручная конфигурация:**

```powershell
python scripts/prepare_corpus.py \
  --local-dir data/raw \
  --output data/processed/corpus.txt \
  --hf-datasets Vikhrmodels/GrandMaster-PRO-MAX \
  --hf-split train \
  --oversample 2.0 \
  --target-size-mb 2048
```

**Параметры:**

- `--preset` - готовая конфигурация из `dataset_presets.json`
- `--local-dir` - папка с .txt файлами (по умолчанию: `data/raw`)
- `--hf-datasets` - Hugging Face датасеты (можно несколько)
- `--hf-split` - split для HF (train/validation/test)
- `--oversample` - повторять локальные файлы N раз
- `--target-size-mb` - целевой размер корпуса в МБ (0 = все)

### Рекомендации по качеству данных

1. **Разнообразие** - смешивайте русский/английский текст, код, документацию
2. **Объём** - минимум 5–10 MB для приемлемого качества, 50+ MB для production
3. **Очистка** - удаляйте спам, повторы, артефакты разметки
4. **Баланс доменов** - если хотите code generation, увеличьте долю кода (CodeParrot, GitHub)
5. **Длина документов** - для seq_len=128 достаточно абзацев; для seq_len=512 нужны длинные тексты

---

## Советы по обучению

### Как добиться хорошего качества

1. **Стартуйте с малой модели** (n_layer=2–4) для быстрой проверки данных
2. **Следите за val_loss** в `outputs/logs/metrics.csv`:
   - Если val_loss < train_loss → можно увеличить capacity (больше слоёв/эмбеддингов)
   - Если val_loss > train_loss и разрыв растёт → переобучение, увеличьте dropout или уменьшите модель
3. **Используйте --resume_from** для продолжения обучения вместо перезапуска с нуля
4. **Gradient clipping** зафиксирован на 1.0 — это предотвращает взрывы градиентов
5. **Early stopping** с patience=2–3 обычно достаточно для символьных моделей
6. **Learning rate** 3e-4 хорошо работает для GPT малого/среднего размера; для больших (n_layer > 8) попробуйте 1e-4

### Типичные проблемы

| Проблема | Симптом | Решение |
|----------|---------|---------|
| Модель не обучается | train_loss не падает | Увеличьте LR (5e-4), уменьшите dropout, проверьте данные |
| Переобучение | val_loss растёт, train_loss падает | Увеличьте dropout (0.2–0.3), добавьте данных, уменьшите capacity |
| "Мусор" в генерации | Несвязный текст | Дообучите ещё эпох, понизьте temperature (0.5–0.7), увеличьте train_ratio |
| Out of memory | CUDA OOM | Уменьшите batch_size / seq_len / n_embd / n_layer |
| Медленная генерация | > 1s на токен | Используйте GPU (--device cuda:0), уменьшите max_new_tokens |

---

## Тестирование и валидация

### Быстрая проверка после обучения

```powershell
# 1. Оценка perplexity на validation
python -m src.evaluate --checkpoint outputs/checkpoints/best.pt

# 2. Консольная генерация с разными temperature
python -m src.generate --checkpoint outputs/checkpoints/best.pt --seq_len 128 --embed_dim 256 --num_layers 4 --dropout 0.1 --prompt "Сравни GPT и LSTM" --temperature 0.5 --max_new_tokens 200
python -m src.generate --checkpoint outputs/checkpoints/best.pt --seq_len 128 --embed_dim 256 --num_layers 4 --dropout 0.1 --prompt "Сравни GPT и LSTM" --temperature 1.0 --max_new_tokens 200

# 3. Запуск веб-интерфейса для интерактивной проверки
$env:SEQ_LEN=128; $env:EMBED_DIM=256; $env:NUM_LAYERS=4; $env:DROPOUT=0.1; $env:N_HEAD=4
python -m src.web_interface --checkpoint outputs/checkpoints/best.pt
```

### Интерпретация метрик

- **Perplexity < 3** — отлично, модель уверенно предсказывает следующие символы
- **Perplexity 3–5** — хорошо, можно использовать в production с консервативным sampling
- **Perplexity 5–10** — приемлемо, требует дообучения или увеличения модели
- **Perplexity > 10** — плохо, модель не выучила паттерны; проверьте данные/гиперпараметры

**BLEU score** для символьного уровня обычно 10–40 (ниже, чем для слов). Не является основной метрикой; важнее perplexity и qualitative оценка (читаемость текста).

---

---

## Визуальный интерфейс

Использует библиотеку [Rich](https://github.com/Textualize/rich) для консольного UI и Flask + Socket.IO для веба:

**Консольный UI (Rich):**

-  Цветные сообщения (success/warning/error/info) с эмодзи
-  Таблицы с train/val метриками после каждой эпохи
-  Живые прогресс-бары с реалтайм loss/perplexity
-  Typewriter эффект для генерации (для текстов <500 символов)
-  Панели с рамками и градиентами

**Веб UI (Flask + Socket.IO):**

-  Тёмная тема в стиле ChatGPT
-  Потоковая генерация (символ за символом через WebSocket)
-  Управление чатами и папками
-  JWT-based авторизация (регистрация/вход/гость)
-  Настройки генерации (слайдеры для temperature/top-k/top-p)
-  Статус в реальном времени ("Онлайн" / "Генерация" / "Оффлайн")

---

## Ключевые особенности

### Vocabulary в чекпоинте

Формат файла checkpoint:

```python
{
    'model_state': OrderedDict(...),
    'optimizer_state': dict,
    'epoch': int,
    'step': int,
    'vocab_size': int,
    'vocab_itos': list,  # Позволяет генерировать без data_dir
    'arch': 'gpt'        # Флаг архитектуры для валидации
}
```

**Преимущества:**

- Генерация без доступа к исходным данным
- Портативность чекпоинтов
- Гарантия совместимости vocabulary между обучением и инференсом

### Early Stopping

- Отслеживает `val_loss` после каждой эпохи
- Patience = 2–5 (остановка при отсутствии улучшения N эпох)
- Минимум `min_epochs` перед активацией
- Автоматическое сохранение лучшей модели в `best.pt`

### CSV логирование

Файл `outputs/logs/metrics.csv`:

```csv
epoch,train_loss,train_ppl,val_loss,val_ppl,lr
1,2.1234,8.37,2.3456,10.44,0.0003
2,1.8765,6.53,2.1234,8.37,0.0003
```

**Поля:**

- `train_loss` / `val_loss` — cross-entropy loss
- `train_ppl` / `val_ppl` — perplexity (exp(loss)), клампнут до 20.0
- `lr` — текущий learning rate

### Checkpoint Strategy

- `best.pt` — лучшая по val_loss (используйте для production)
- `last.pt` — последняя эпоха (для --resume_from)
- `step_XXXXX.pt` — каждые 500 шагов (для анализа сходимости)

---

## Зависимости

```txt
torch>=2.2.0              # PyTorch для GPT
numpy>=1.24.0             # Численные операции
tqdm>=4.66.0              # Прогресс-бары (fallback)
sacrebleu>=2.4.0          # BLEU метрика
regex>=2023.12.25         # Unicode-aware text processing
rich>=13.7.0              # Консольный UI (таблицы, прогресс, панели)
Flask>=2.3.0              # Веб-сервер
Flask-SocketIO>=5.3.0     # WebSocket для потоковой генерации
eventlet>=0.33.0          # Async backend для Socket.IO
datasets>=2.19.0          # Hugging Face datasets

# Optional: для будущего BPE tokenizer
tiktoken>=0.5.0
sentencepiece>=0.1.99
```

---

## Системные требования

**Минимальные:**

- Python 3.8+
- 4 GB RAM
- CPU (для малых моделей: n_layer ≤ 4, n_embd ≤ 256)

**Рекомендуемые:**

- Python 3.10+
- 16 GB RAM
- NVIDIA GPU с 6+ GB VRAM (для средних/больших моделей)
- CUDA 11.8+ / cuDNN 8.6+

**Оптимальные:**

- Python 3.11+
- 32 GB RAM
- NVIDIA RTX 3090 / 4090 или A100
- NVMe SSD для быстрой загрузки корпусов

---

## Известные ограничения

1. **Символьный уровень** — требует больше эпох для качества, чем BPE/WordPiece
2. **Короткие промпты** — могут давать "шумный" текст; задавайте 1–2 предложения минимум
3. **Checkpoint compatibility** — параметры (seq_len, n_embd, n_layer, n_head, dropout) должны совпадать при загрузке
4. **Windows PowerShell** — требует `Set-ExecutionPolicy RemoteSigned` для активации venv
5. **Обратная несовместимость** — старые LSTM чекпоинты не работают с GPT (см. `MIGRATION_GPT.md`)

---

## Дополнительные ресурсы

- [MIGRATION_GPT.md](MIGRATION_GPT.md) — гайд по миграции с LSTM на GPT
- [.github/copilot-instructions.md](.github/copilot-instructions.md) — инструкции для AI-агентов
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — оригинальная статья Transformer
- [GPT-2 Paper](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — архитектура decoder-only
- [Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT) — минималистичная GPT имплементация

---