#!/bin/sh
# Запуск голосового помощника «Дони» в окружении с NeMo (распознавание речи).
# Использование: ./run.sh            (DONI_SAVE_AUDIO=1 ./run.sh — сохранять записи в recordings/)
cd "$(dirname "$0")" && exec ${STREAMLIT:-streamlit} run app.py "$@"
