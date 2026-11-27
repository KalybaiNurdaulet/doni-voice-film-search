#!/bin/sh
# Модель поиска v3: подготовка данных (Tilmash) → обучение → индекс приложения. Ход работы: data/cache/v3.log
# Запуск: nohup caffeinate -is sh v3.sh &
cd "$(dirname "$0")" || exit 1
PY=${PY:-python}
{
  echo "$(date '+%H:%M') 1/3 подготовка данных: пересказы, полный казахский текст, перефразированные запросы (~1–1,5 ч)"
  $PY -u src/prepare_v3.py || { echo "ОШИБКА на подготовке"; exit 1; }
  echo "$(date '+%H:%M') 2/3 обучение модели поиска v3 (до ~2,5 ч)"
  $PY -u src/train_search.py --data-v3 --max-minutes 150 --out models/search_v3 || { echo "ОШИБКА на обучении"; exit 1; }
  echo "$(date '+%H:%M') 3/3 индекс приложения"
  $PY -u src/search.py --build --model models/search_v3
  echo "$(date '+%H:%M') ГОТОВО"
} 2>&1 | grep --line-buffered -v -E "Warning|warn|max_new_tokens|clean_up_tokenization" >> data/cache/v3.log
