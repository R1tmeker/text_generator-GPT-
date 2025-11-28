# Скрипт для переобучения модели на современном корпусе
# Запускать: .\retrain_modern.ps1

Write-Host "🚀 Начинаю переобучение модели на современном корпусе..." -ForegroundColor Cyan

# Проверка датасета
if (-not (Test-Path "data\raw\sample.txt")) {
    Write-Host "❌ Файл data\raw\sample.txt не найден!" -ForegroundColor Red
    exit 1
}

$size = [math]::Round((Get-Item "data\raw\sample.txt").Length/1KB, 2)
Write-Host "✓ Корпус найден: $size KB" -ForegroundColor Green

# Архивация старой модели
if (Test-Path "outputs\checkpoints\best.pt") {
    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $archiveDir = "outputs\checkpoints\archive_$timestamp"
    New-Item -ItemType Directory -Path $archiveDir -Force | Out-Null
    Copy-Item "outputs\checkpoints\best.pt" "$archiveDir\best_old.pt"
    Copy-Item "outputs\checkpoints\last.pt" "$archiveDir\last_old.pt" -ErrorAction SilentlyContinue
    Write-Host "✓ Старая модель сохранена в $archiveDir" -ForegroundColor Yellow
}

# Очистка старых метрик
if (Test-Path "outputs\logs\metrics.csv") {
    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    Copy-Item "outputs\logs\metrics.csv" "outputs\logs\metrics_old_$timestamp.csv"
    Remove-Item "outputs\logs\metrics.csv"
    Write-Host "✓ Старые метрики сохранены" -ForegroundColor Yellow
}

# Запуск обучения
Write-Host "`n🎓 Запускаю обучение..." -ForegroundColor Cyan
Write-Host "   Параметры: 10 эпох, batch=64, seq_len=64, lr=0.002`n" -ForegroundColor Gray

python -m src.train `
    --data_dir data\raw `
    --epochs 10 `
    --batch_size 64 `
    --seq_len 64 `
    --lr 0.002 `
    --patience 8 `
    --min_epochs 10

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n✅ Обучение завершено успешно!" -ForegroundColor Green
    
    # Проверка новой модели
    Write-Host "`n🧪 Тестирую новую модель..." -ForegroundColor Cyan
    
    python -m src.generate `
        --checkpoint outputs\checkpoints\best.pt `
        --prompt "def calculate_sum(numbers):" `
        --temperature 0.8 `
        --top_k 50 `
        --max_new_tokens 150
        
    Write-Host "`n📊 Проверяю метрики..." -ForegroundColor Cyan
    Get-Content outputs\logs\metrics.csv | Select-Object -Last 5
    
} else {
    Write-Host "`n❌ Обучение прервано с ошибкой!" -ForegroundColor Red
    exit 1
}

Write-Host "`n🎉 Готово! Модель переобучена на современном корпусе." -ForegroundColor Green
Write-Host "Для тестирования используйте: python -m src.generate --checkpoint outputs\checkpoints\best.pt" -ForegroundColor Gray
