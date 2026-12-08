# Документация

[English](en/README.md) · **Русский**

Главные страницы: [README.ru.md](../README.ru.md), [README.md](../README.md). Изменения по версиям: [CHANGELOG.md](../CHANGELOG.md).

С чего начать: `git clone https://github.com/Zrn59/ComfyUI-GGUF-Next` в `ComfyUI/custom_nodes`, затем `pip install -r ComfyUI-GGUF-Next/requirements.txt`. Оригинальный ComfyUI-GGUF перед этим отключить.

| Вопрос | Файл |
| --- | --- |
| Какие диффузионные модели и текстовые энкодеры загружаются; настройки каждой модели, GGUF Legacy Processing, GGUF Backend Options, GGUF Inspect, dynamic VRAM | [models.md](models.md) |
| Какие типы квантов поддерживаются, сколько это стоит по времени, что делает `compile_dequant` | [quants.md](quants.md) |
| Как устроена 0.2, с чем она остаётся совместимой (узлы, другие паки, версии ComfyUI), где её результаты отличаются от 0.1.3 | [architecture.md](architecture.md) |
| Как запустить тесты и что они проверяют | [testing.md](testing.md) |
| Как сделать свой GGUF (`convert.py`, `llama-quantize` из llama.cpp v1.1.0 с `lcpp.patch`, свой тип для отдельных тензоров через `--tensor-type`) | [../tools/README.md](../tools/README.md) (на английском) |
| Лицензии и чужой код | [../NOTICE](../NOTICE), [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) |
