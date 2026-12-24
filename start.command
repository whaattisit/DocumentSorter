#!/bin/bash
# Запуск приложения двойным кликом (Mac)
cd "$(dirname "$0")" || exit 1

# 1. Docker должен быть запущен
if ! command -v docker >/dev/null; then
    echo "Docker не установлен. Скачайте Docker Desktop: https://www.docker.com/products/docker-desktop/"
    read -r -p "Нажмите Enter, чтобы закрыть"
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "Запускаю Docker Desktop..."
    open -a Docker
    until docker info >/dev/null 2>&1; do sleep 3; done
fi

# 2. Выбор папки
SORT_DIR=$(osascript -e 'POSIX path of (choose folder with prompt "Какую папку разобрать? Внутри должны быть подпапки, по которым раскладывать")' 2>/dev/null)
if [ -z "$SORT_DIR" ]; then
    echo "Папка не выбрана"
    exit 0
fi
export SORT_DIR
echo "Папка: $SORT_DIR"

# 3. Сборка (первый раз 10-20 минут) и запуск
docker compose build || { read -r -p "Ошибка сборки. Нажмите Enter, чтобы закрыть"; exit 1; }
docker compose up -d

echo "Жду, пока приложение запустится..."
until curl -s http://localhost:8000 >/dev/null; do sleep 2; done
open http://localhost:8000

echo
echo "Приложение открыто: http://localhost:8000"
read -r -p "Чтобы остановить приложение, нажмите Enter"
docker compose down
