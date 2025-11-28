# Скрипт создания большого корпуса для развёрнутых ответов

Write-Host "🚀 Создание расширенного корпуса..." -ForegroundColor Cyan

# Читаем все современные файлы
$modernFiles = @(
    'gpt4mini_code_examples.txt',
    'gpt4mini_writing_manual.txt', 
    'gpt4mini_code_style_compendium.txt',
    'gpt4mini_debugging_cases.txt',
    'gpt4mini_prompt_patterns.txt',
    'gpt4mini_reasoning_playbook.txt',
    'gpt4mini_russian_rules.txt'
)

$corpus = ""

# Многократное повторение для увеличения объёма
Write-Host "📚 Собираю базовые файлы..." -ForegroundColor Yellow
foreach ($file in $modernFiles) {
    $content = Get-Content "data\raw\$file" -Raw -Encoding UTF8
    $corpus += "`n`n=== $file ===`n`n$content"
}

Write-Host "🔄 Размножаю контент для увеличения контекста..." -ForegroundColor Yellow

# Дублируем корпус 15 раз для большего объёма
$largeCorpus = ""
for ($i = 1; $i -le 15; $i++) {
    $section = "### SECTION $i ###"
    $largeCorpus += "`n`n$section`n`n$corpus"
    Write-Progress -Activity "Creating corpus" -Status "Section $i/15" -PercentComplete ($i * 100 / 15)
}

# Добавляем расширенные примеры
$largeCorpus += @"


### РАСШИРЕННЫЕ ПРИМЕРЫ КОДА ###

## Python - Полный класс с документацией

```python
from typing import List, Optional, Dict
import logging
from dataclasses import dataclass

@dataclass
class UserProfile:
    """
    Профиль пользователя с валидацией данных.
    
    Attributes:
        user_id: Уникальный идентификатор пользователя
        username: Имя пользователя (3-20 символов)
        email: Email адрес
        roles: Список ролей пользователя
    """
    user_id: int
    username: str
    email: str
    roles: List[str]
    
    def __post_init__(self):
        """Валидация после инициализации."""
        if len(self.username) < 3 or len(self.username) > 20:
            raise ValueError("Username должен быть от 3 до 20 символов")
        if '@' not in self.email:
            raise ValueError("Некорректный email")
    
    def has_role(self, role: str) -> bool:
        """
        Проверяет наличие роли у пользователя.
        
        Args:
            role: Название роли для проверки
            
        Returns:
            True если роль есть, иначе False
        """
        return role in self.roles
    
    def to_dict(self) -> Dict:
        """Конвертирует профиль в словарь."""
        return {
            'user_id': self.user_id,
            'username': self.username,
            'email': self.email,
            'roles': self.roles
        }

# Пример использования
if __name__ == "__main__":
    user = UserProfile(
        user_id=123,
        username="developer",
        email="dev@example.com",
        roles=["admin", "developer"]
    )
    
    if user.has_role("admin"):
        logging.info(f"User {user.username} is admin")
    
    print(user.to_dict())
```

**Объяснение**: Этот класс демонстрирует:
- Использование dataclass для уменьшения boilerplate кода
- Type hints для статической проверки типов
- Документацию в формате Google docstring
- Валидацию данных через __post_init__
- Методы для работы с ролями и сериализации

**Тестирование**:
```python
import pytest

def test_user_profile_creation():
    user = UserProfile(1, "test", "test@mail.com", ["user"])
    assert user.user_id == 1
    assert user.has_role("user")
    
def test_invalid_username():
    with pytest.raises(ValueError):
        UserProfile(1, "ab", "test@mail.com", [])
```

## JavaScript - REST API клиент

```javascript
class APIClient {
  /**
   * Клиент для работы с REST API
   * @param {string} baseURL - Базовый URL API
   * @param {Object} options - Дополнительные настройки
   */
  constructor(baseURL, options = {}) {
    this.baseURL = baseURL;
    this.timeout = options.timeout || 5000;
    this.headers = {
      'Content-Type': 'application/json',
      ...options.headers
    };
  }
  
  /**
   * Выполняет GET запрос
   * @param {string} endpoint - Путь к ресурсу
   * @param {Object} params - Query параметры
   * @returns {Promise<Object>} Ответ от API
   */
  async get(endpoint, params = {}) {
    const url = new URL(`${this.baseURL}${endpoint}`);
    Object.keys(params).forEach(key => 
      url.searchParams.append(key, params[key])
    );
    
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), this.timeout);
      
      const response = await fetch(url, {
        method: 'GET',
        headers: this.headers,
        signal: controller.signal
      });
      
      clearTimeout(timeoutId);
      
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }
      
      return await response.json();
    } catch (error) {
      if (error.name === 'AbortError') {
        throw new Error(`Request timeout after ${this.timeout}ms`);
      }
      throw error;
    }
  }
  
  /**
   * Выполняет POST запрос
   * @param {string} endpoint - Путь к ресурсу
   * @param {Object} data - Данные для отправки
   * @returns {Promise<Object>} Ответ от API
   */
  async post(endpoint, data) {
    const response = await fetch(`${this.baseURL}${endpoint}`, {
      method: 'POST',
      headers: this.headers,
      body: JSON.stringify(data)
    });
    
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.message || 'Request failed');
    }
    
    return await response.json();
  }
}

// Пример использования
const api = new APIClient('https://api.example.com', {
  timeout: 10000,
  headers: { 'Authorization': 'Bearer token123' }
});

// Получение списка пользователей
api.get('/users', { page: 1, limit: 10 })
  .then(users => console.log('Users:', users))
  .catch(error => console.error('Error:', error));

// Создание нового пользователя
api.post('/users', { 
  username: 'newuser', 
  email: 'new@example.com' 
})
  .then(user => console.log('Created:', user))
  .catch(error => console.error('Error:', error));
```

**Ключевые моменты**:
- Использование async/await для асинхронных операций
- Обработка таймаутов через AbortController
- Централизованная обработка ошибок
- JSDoc комментарии для автодополнения в IDE
- Гибкая настройка через options

## SQL - Сложные запросы с оптимизацией

```sql
-- Аналитический отчёт по продажам с накопительным итогом
WITH monthly_sales AS (
    SELECT 
        DATE_TRUNC('month', sale_date) AS month,
        product_id,
        SUM(amount) AS total_amount,
        COUNT(*) AS sales_count,
        AVG(amount) AS avg_amount
    FROM sales
    WHERE sale_date >= CURRENT_DATE - INTERVAL '1 year'
    GROUP BY 1, 2
),
product_ranks AS (
    SELECT 
        month,
        product_id,
        total_amount,
        RANK() OVER (PARTITION BY month ORDER BY total_amount DESC) AS rank,
        SUM(total_amount) OVER (
            PARTITION BY product_id 
            ORDER BY month 
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS cumulative_total
    FROM monthly_sales
)
SELECT 
    pr.month,
    p.product_name,
    pr.total_amount,
    pr.rank,
    pr.cumulative_total,
    ROUND(
        100.0 * pr.total_amount / SUM(pr.total_amount) OVER (PARTITION BY pr.month),
        2
    ) AS percent_of_month
FROM product_ranks pr
JOIN products p ON pr.product_id = p.id
WHERE pr.rank <= 10
ORDER BY pr.month DESC, pr.rank;

-- Создание индексов для оптимизации
CREATE INDEX idx_sales_date_product ON sales(sale_date, product_id) 
INCLUDE (amount);

CREATE INDEX idx_sales_date_range ON sales(sale_date) 
WHERE sale_date >= CURRENT_DATE - INTERVAL '1 year';
```

**Объяснение запроса**:
1. CTE `monthly_sales` - агрегация продаж по месяцам и продуктам
2. CTE `product_ranks` - ранжирование продуктов и расчёт накопительного итога
3. Главный запрос - вывод топ-10 продуктов с процентом от месячных продаж
4. Оконные функции RANK() и SUM() OVER для аналитики
5. Индексы оптимизируют запросы по дате и включают нужные колонки

**Применение**: Такой запрос подходит для dashboard с аналитикой продаж, 
показывая тренды и лидеров по месяцам.


### DEBUGGING И TROUBLESHOOTING ###

## Кейс: Memory Leak в Python приложении

**Симптомы**: 
- Рост потребления памяти на 200 МБ/час
- После 8 часов работы сервис падает с OOM
- CPU остаётся нормальным (~15%)

**Диагностика**:

```python
import tracemalloc
import time

# Шаг 1: Включаем отслеживание памяти
tracemalloc.start()

# Записываем snapshot каждые 5 минут
def take_snapshot():
    snapshot = tracemalloc.take_snapshot()
    top_stats = snapshot.statistics('lineno')
    
    print("[ Top 10 memory consumers ]")
    for stat in top_stats[:10]:
        print(f"{stat.filename}:{stat.lineno}: {stat.size / 1024:.1f} KB")
    
    return snapshot

# Шаг 2: Сравниваем snapshots
snapshot1 = take_snapshot()
time.sleep(300)  # 5 минут работы
snapshot2 = take_snapshot()

# Находим разницу
top_stats = snapshot2.compare_to(snapshot1, 'lineno')
print("\n[ Memory growth ]")
for stat in top_stats[:10]:
    print(f"{stat.filename}:{stat.lineno}: +{stat.size_diff / 1024:.1f} KB")
```

**Найденная проблема**:
```python
# ПЛОХО: Бесконечный рост кеша
cache = {}

def get_user_data(user_id):
    if user_id not in cache:
        cache[user_id] = fetch_from_db(user_id)
    return cache[user_id]

# ХОРОШО: LRU cache с ограничением
from functools import lru_cache

@lru_cache(maxsize=1024)
def get_user_data(user_id):
    return fetch_from_db(user_id)
```

**Решение**:
1. Заменили dict на lru_cache с ограничением
2. Добавили мониторинг через `cache_info()`
3. Настроили алерты на рост памяти >500 МБ
4. Добавили периодическую очистку: `get_user_data.cache_clear()`

**Проверка**:
```bash
# Нагрузочное тестирование
pytest tests/test_memory.py --count=10000

# Мониторинг памяти
python -m memory_profiler app.py
```

**Результат**: Память стабилизировалась на уровне 150 МБ, утечка устранена.


"@

# Сохраняем
$largeCorpus | Out-File "data\raw\sample.txt" -Encoding UTF8 -NoNewline

$sizeKB = [math]::Round((Get-Item "data\raw\sample.txt").Length/1KB, 2)
$sizeMB = [math]::Round((Get-Item "data\raw\sample.txt").Length/1MB, 2)

Write-Host "`n✅ Большой корпус создан!" -ForegroundColor Green
Write-Host "   Размер: $sizeKB KB ($sizeMB MB)" -ForegroundColor Cyan
Write-Host "   Содержит: код, документацию, debugging кейсы" -ForegroundColor Gray
Write-Host "`n💡 Запустите переобучение: python -m src.train --data_dir data\raw --epochs 20 --batch_size 32" -ForegroundColor Yellow
