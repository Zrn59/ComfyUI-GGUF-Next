# ComfyUI-GGUF-Next

<div align="center">

[English](README.md) · **Русский** · [Docs](docs/en/README.md) · [Документация](docs/README.md)

<br>

[![zrn59.me](https://img.shields.io/badge/⚡_Powered_by-zrn59.me-f59e0b?style=for-the-badge&labelColor=18181b)](https://zrn59.me)
[![Donate](https://img.shields.io/badge/☕_Support_/_Donate-ff5f57?style=for-the-badge&labelColor=18181b)](https://www.donationalerts.com/r/zrn59)

*Custom Bot & Web Development • Data Parsing • Isolated Docker Hosting — **[zrn59.me](https://zrn59.me)***

</div>

---

<p align="center">
  <img src="docs/screenshot-identical.png" alt="Anima, сгенерированная через city96/ComfyUI-GGUF и через GGUF-Next" width="720"><br>
  Anima Q4_K_M, один воркфлоу и один сид. Слева city96/ComfyUI-GGUF, посередине GGUF-Next, справа разница: 0 отличающихся значений.
</p>

Узлы загрузки GGUF для ComfyUI. Это форк [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), который понимает больше типов квантов, диффузионных моделей и текстовых энкодеров. ID узлов, входы и категория те же, поэтому старые воркфлоу открываются без изменений. Все 35 типов хранения ggml, из них 26 квантованных, обрабатываются в torch, на GPU.

| | city96/ComfyUI-GGUF | ComfyUI-GGUF-Next |
| --- | --- | --- |
| Типы хранения, обрабатываемые в torch | 15, из них 12 квантованных | 35 (все типы хранения ggml), из них 26 квантованных |
| IQ1/IQ2/IQ3, TQ (файлы Unsloth «UD») | numpy на CPU, каждый слой, каждый шаг | torch, бит-в-бит с gguf-py |
| Диффузионные архитектуры | белый список из 12 | всё, что распознаёт твоя ComfyUI |
| Текстовые энкодеры | T5, Llama, Qwen2.5-VL, Qwen3, Gemma 3 | + Gemma 2, Qwen2, Mistral 3, Qwen3-VL включая 32B, GGUF с раскладкой ComfyUI |
| Квантованные `scale_shift_table`, `modulation` | в вес копируются сырые блоки | деквантуются при загрузке |
| Conv1d, Conv3d, ConvTranspose, RMSNorm | не квантуются | квантуются |
| Поиск по эмбеддингу | вся таблица деквантуется на каждый вызов | только нужные строки |
| Модель больше свободной RAM | при первой загрузке копируется в RAM и уходит в своп | остаётся в mmap, читается из файла; копируется, если ComfyUI определил медленный диск |
| Архитектуры `convert.py` / `lcpp.patch` | 11 | около 30 |

На обычных квантах выход совпадает с оригиналом бит-в-бит. В [бенчмарке](#бенчмарк) ниже так вышло в 268 парах из 269 (оставшаяся пара при повторе не воспроизвелась) и в 91 из 91 во втором раунде: 5 архитектур, по 2 версии torch и ComfyUI, 6 наборов флагов запуска, с LoRA и на CPU. Исключение — файлы IQ1/IQ2/IQ3: они отличаются от оригинала в последнем бите, PSNR 20–40 дБ, и ни один из путей не ближе к исходной модели. CLIPLoader (GGUF) даёт ту же картинку, что и штатный CLIPLoader.

## Бенчмарк

Независимый бенчмарк: все паки запускались в равных условиях (чистая ComfyUI на каждый пак, одни и те же воркфлоу, модели, сиды и флаги запуска), и любую задачу можно воспроизвести по опубликованным данным. Его главная цель была не выяснить, какой пак круче, а найти слабые места GGUF-Next и понять, куда развивать его дальше.

41 набор, 2481 задача, 119 файлов моделей (22 диффузионные модели, 10 семейств текстовых энкодеров), GGUF-Next против city96 и ещё девяти паков. RTX 3050 Laptop **4 ГБ**, **15 ГБ RAM**, NVMe и HDD на 5400 об/мин, Linux, ComfyUI 0.42.1 и 0.46.0, 25–28 ноября 2026. GGUF-Next v0.1.0 (проверялся на `29360ec`, где добавлены только тесты и документация), city96 `6ea2651`.

- Отчёт, код стенда, воркфлоу каждой задачи, логи и замеры: [Zrn59/ComfyUI-GGUF-Next-benchmark](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark).
- Полный пакет со всеми картинками, латентами и видео (6.7 ГБ): [Hugging Face](https://huggingface.co/datasets/Zrn59/ComfyUI-GGUF-Next-benchmark).
- `bash verify/run_all.sh` пересчитывает все таблицы из сырых выходов, без GPU и без моделей, примерно за 1.5 минуты.

### Скорость

| Сценарий | city96 | GGUF-Next | |
| --- | --- | --- | --- |
| Anima Q4_K_M 512², с/шаг | 0.683 | **0.617** | на 11% быстрее |
| Anima Q4_K_M 1024², с/шаг | 1.750 | **1.691** | на 3.5% быстрее |
| Z-Image, Flux Q4, Wan 2.2 5B, модель помещается в RAM | | | наравне (±1%) |
| Anima IQ3_XXS (синтетический), с/шаг | 49.7 | **2.03** | 24× |
| Anima TQ1_0 / TQ2_0 (синтетические), с/шаг | 13.8 / 10.4–11.1 | **1.88 / 1.59** | 6.5–7.3× |
| Текстовый энкодер Qwen3-4B UD-IQ1_S, с | 43.8 | **10.8** | 4× |
| LTX-2.5 22B Q4_K_M (файл 15.7 ГБ, 15 ГБ RAM), весь сэмплинг из 8 шагов | 435–482 с | **129–229 с** | 2–3.7× |
| LTX-2.5, полный двухстадийный шаблон, 1280×704×97 | 960 с | **339 с** | 2.8× |
| Wan 2.2 14B, две модели по 7.2 ГБ | 299 с | **257 с** | на 14% меньше времени |
| Шесть смен модели в одном сервере | 707 с | **495 с** | на 30% меньше времени |
| Flux schnell Q8_0, 8 ГБ RAM без свопа | ❌ убит OOM killer | **65 с** | |
| Flux schnell Q8_0, 8 ГБ RAM со свопом | 609 с | **303 с** | 2× |
| Qwen-Image 20B Q3_K_M, 1328², 8 шагов | **193 с** | 225 с | на 16% медленнее |
| HunyuanVideo 1.5 480p, 4 шага | **310 с** | 380 с | на 23% медленнее |
| Flux schnell Q8_0 с HDD на 5400 об/мин, холодный старт | **294 с** | 598 с | в 2 раза медленнее |

Последние три строки проигрывают из-за весов в mmap: при малом числе шагов перечитывание не окупается, а с HDD каждый шаг заново читает ту часть, что не поместилась в страничный кеш. Случай с HDD исправлен в 0.1.1, см. [известные проблемы](#известные-проблемы).

Деквантование одного тензора на 25–38 млн элементов в fp16 на RTX 3050, медиана 30 запусков (3 для numpy):

| Тип | city96 | GGUF-Next | GGUF-Next + `compile_dequant` |
| --- | --- | --- | --- |
| Q4_K | 4.37 мс | 3.90 мс | 1.10 мс |
| Q6_K | 5.91 мс | 5.21 мс | 2.08 мс |
| IQ4_XS | 6.29 мс | 5.78 мс | 0.60 мс |
| IQ3_XXS | 888 мс (numpy) | 10.5 мс | 3.09 мс |
| IQ2_XXS | 505 мс (numpy) | 14.1 мс | 1.72 мс |
| IQ1_S | 426 мс (numpy) | 11.4 мс | 0.39 мс |

Все ядра всех паков, включая скомпилированные, совпадают с gguf-py бит-в-бит в fp32. `compile_dequant` ускоряет ядра, но не целый шаг Anima (1.679–1.691 с против 1.690 с): шаг упирается в матричные умножения. Пиковая VRAM та же, что у city96 (не больше 2970 МиБ на Anima).

### Новые модели из официальных шаблонов

Каждая модель запускалась из своего официального шаблона ComfyUI, отдельный сервер на модель, холодный страничный кеш.

| Модель (текстовый энкодер) | city96 | leejet | molbal | Nif00 | GGUF-Next |
| --- | --- | --- | --- | --- | --- |
| ERNIE-Image Turbo (Ministral-3 3B) | ❌ | ❌ | ❌ | ❌ | ❌ в 0.1.0, [исправлено в 0.1.1](#известные-проблемы) |
| NetaYume Lumina (Gemma 2 2B) | ❌ | ❌ | ❌ | ❌ | ✅ |
| NewBie Exp0.1 (Gemma 3 4B) | ✅ | ✅ | ✅ | ✅ | ✅ |
| HiDream-I1 Fast (Quadruple loader, Llama 3.1 8B) | ✅ | ✅ | ✅ | ✅ | ✅ |
| SD3.5 Medium, SD3.5 Large Turbo (Triple loader) | ✅ | ✅ | ✅ | ✅ | ✅ |
| Chroma1-HD, FLUX.1 dev | ✅ | ✅ | ✅ | ✅ | ✅ |
| FLUX.2 klein 4B (sd.cpp, Qwen3-4B) | ✅ | ✅ | ✅ | ✅ | ✅ |
| FLUX.3 klein (Qwen3-VL-4B) | ❌ | ❌ | ✅ | ❌ | ✅ |
| Krea 2 Turbo (Qwen3-VL) | ❌ | ❌ | ✅ | ✅ | ✅ |
| Ideogram 4 (sd.cpp, Qwen3-VL-8B) | ❌ | ❌ | ✅ | ✅ | ⚠️ нужен `--reserve-vram 1` |
| Qwen-Image 2.1 Turbo | ❌ | ❌ | ⚠️ | ✅ | ⚠️ нужен `--reserve-vram 1` |
| Qwen-Image 2.1 (sd.cpp) | ❌ | ❌ | ❌ | ❌ | ⚠️ нужен `--reserve-vram 1` |
| Qwen-Image Q3_K_M + Lightning | ✅ | ✅ | ✅ | ✅ | ✅ |
| HunyuanVideo 1.5 480p | ✅ | ✅ | ✅ | ✅ | ✅ |

Везде, где отработали оба, GGUF-Next и city96 дали одну и ту же картинку бит-в-бит. Исключение — NewBie: его штатный путь даёт разный результат от запуска к запуску в каждом паке.

### Реальные файлы из релиза

Шесть файлов из описания релиза в шести паках. leejet — это [leejet/ComfyUI-GGUF](https://github.com/leejet/ComfyUI-GGUF), Nif00 — [Nif00/ComfyUI-GGUF](https://github.com/Nif00/ComfyUI-GGUF), molbal — [molbal/ComfyUI-GGUF](https://github.com/molbal/ComfyUI-GGUF) на `3ae2b68`, ChrisColeTech — [ChrisColeTech/ComfyUI-GGUF-Loader](https://github.com/ChrisColeTech/ComfyUI-GGUF-Loader) на `109a281`.

| Файл | city96 | leejet | Nif00 | molbal | ChrisColeTech | GGUF-Next |
| --- | --- | --- | --- | --- | --- | --- |
| Anima turbo Q4_K_M | ✅ | ✅ | ✅ картинка отличается от city96 | ✅ картинка отличается от city96 | ✅ бит-в-бит с city96 | ✅ бит-в-бит с city96 |
| LTX-2.5 Distilled Q4_K_M | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ полная генерация |
| MiniMax H3 Q4_K (sd.cpp, без метаданных) | ❌ неизвестная архитектура | ✅ | ❌ неизвестная архитектура | ✅ | ✅ | ✅ полная генерация |
| Qwen2.5-VL-7B Q4_K_M | ✅ | ✅ бит-в-бит | ✅ слегка отличается | ✅ бит-в-бит | ✅ бит-в-бит | ✅ бит-в-бит |
| Gemma 4 12B Q5_K_M (энкодер LTX-2.5) | ❌ `gemma4` отклонён | ❌ `gemma4` отклонён | ❌ `KeyError` | ✅ | ❌ I16 не поддерживается | ✅ |
| Qwen3-VL-32B UD-Q2_K_XL (энкодер MiniMax H3) | ❌ `TypeError` | ❌ не те ключи | ✅ 50 с, 3.0 ГБ VRAM | ✅ 101 с, 2.7 ГБ VRAM | ❌ не те размеры слоёв | ✅ **20 с, 1.8 ГБ VRAM** |

- molbal и Nif00 расходятся с city96 на большинстве картинок. Разница идёт от их пути DynamicVRAM, а не от Triton-бэкенда molbal: с выключенным бэкендом картинка та же. Nif00 совпадает с city96 с `--disable-dynamic-vram`.
- ChrisColeTech нужны OpenCV и torchaudio, которые не ставит ни его `requirements.txt`, ни ComfyUI, а сам `requirements.txt` в нынешнем виде невыполним. Для теста оба поставлены вручную.

Энкодер Gemma 4 от LTX-2.5 загружают только GGUF-Next и molbal. В GGUF-Next LTX-2.5 и MiniMax H3 проходят от промпта до кадров только из GGUF-файлов:

<p align="center">
  <img src="docs/ltx25.webp" alt="Видео LTX-2.5 из GGUF-файлов" width="720"><br>
  LTX-2.5 Distilled Q4_K_M + Gemma 4 12B Q5_K_M. 1280×704, 97 кадров, двухстадийный воркфлоу из шаблона LTX-2.5 в ComfyUI. <a href="docs/ltx25.mp4">MP4 со звуком</a>
</p>

<p align="center">
  <img src="docs/minimax-h3.webp" alt="Видео MiniMax H3 из GGUF-файлов" width="720"><br>
  MiniMax H3 Q4_K + Qwen3-VL-32B UD-Q2_K_XL. 960×544, 73 кадра, 20 шагов. <a href="docs/minimax-h3.mp4">MP4 со звуком</a>
</p>

Оба видео сгенерировал Claude (ИИ-агент Anthropic), пока тестировал пак: по одному сиду, без отбора и правок. Они показывают, что модели работают, а не лучшее, на что эти модели способны. Превью — 12 fps и 720 px в ширину, MP4 — полный выход в 24 fps. На 4 ГБ VRAM и 15 ГБ RAM трансформеры считались на GPU: LTX-2.5 — 25 минут, MiniMax H3 — 18. Текстовые энкодеры шли на CPU (`--novram`), потому что энкодер Gemma 4 в ComfyUI не помещается в 4 ГБ, см. [модели](docs/models.md#текстовые-энкодеры). Промпт у обеих: «A red fox walks through a snowy pine forest at sunrise, golden light between the trees, snowflakes drifting in the air, cinematic tracking shot. Snow crunches under its paws, a soft wind moves through the pines.»

## Установка

Нужна рабочая ComfyUI с Python 3.9 или новее. Сначала удали или отключи оригинальный ComfyUI-GGUF: оба пака регистрируют одинаковые имена узлов, и побеждает тот, что загрузился последним. Чтобы отключить оригинал, переименуй его папку в `ComfyUI-GGUF.disabled`. Если GGUF-Next найдёт вторую копию, он предупредит об этом при старте.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Zrn59/ComfyUI-GGUF-Next
pip install -r ComfyUI-GGUF-Next/requirements.txt
```

Так ставится текущий `main`. Список изменений: [CHANGELOG.md](CHANGELOG.md).

В `requirements.txt` перечислены `gguf>=0.13.0`, `sentencepiece` и `protobuf`. Версии не закреплены. `torch`, `numpy` и `transformers` не указаны. Уже установленный пакет не обновляется и не откатывается. Для файлов MXFP4, NVFP4 и Q1_0 нужен `pip install -U gguf`.

### Windows portable

Запускать из папки, где лежит `run_nvidia_gpu.bat`:

```bat
git clone https://github.com/Zrn59/ComfyUI-GGUF-Next ComfyUI\custom_nodes\ComfyUI-GGUF-Next
.\python_embeded\python.exe -s -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-GGUF-Next\requirements.txt
```

## Использование

Узлы лежат в категории `bootleg`, как в оригинале:

| Узел | Заменяет |
| --- | --- |
| Unet Loader (GGUF) | Load Diffusion Model |
| Unet Loader (GGUF/Advanced) | то же плюс `dequant_dtype`, `patch_dtype`, `patch_on_device`, `compile_dequant`, `mmap_policy`, `model_dtype`, `dynamic_vram` |
| CLIPLoader (GGUF), Dual/Triple/QuadrupleCLIPLoader (GGUF) | стандартные загрузчики CLIP, для `.gguf` и `.safetensors`, с той же опцией `device` (default / cpu) |

- Диффузионные модели кладутся в `models/unet` или `models/diffusion_models`. Текстовые энкодеры — в `models/text_encoders` или `models/clip`.
- Qwen2.5-VL и Qwen3-VL нужен их `mmproj-*.gguf` в той же папке. Загрузчик ищет его по имени файла без суффикса кванта. Единственный `mmproj` в папке берётся, только если тип его проектора подходит к энкодеру.
- `compile_dequant` компилирует ядра деквантования через `torch.compile`. Нужен `triton`. Первые шаги идут медленнее, пока идёт компиляция. Значения в fp16/bf16 округляются иначе, чем в обычном пути, и на каждом тензоре скомпилированный путь ближе к fp32. На моделях с малым числом шагов это меняет мелкие детали картинки, как и штатный узел TorchCompileModel ([сравнение](docs/quants.md#compile_dequant)). Работает вместе с узлом TorchCompileModel.
- LoRA работают со стандартными загрузчиками LoRA.
- Модель больше свободной RAM не копируется в RAM. Её веса остаются в mmap и читаются из файла. Если ComfyUI определил медленный диск (HDD), модель копируется, когда RAM и своп могут её вместить. Опция `mmap_policy` расширенного загрузчика задаёт это явно: `copy to RAM` (как в оригинале) или `keep mmap`.
- `model_dtype` задаёт dtype неквантованных весов и вычислений; `default` оставляет выбор ComfyUI под твою видеокарту.
- `dynamic_vram` (экспериментально, по умолчанию выключено) отдаёт веса GGUF динамическому загрузчику VRAM в ComfyUI (comfy-aimdo), который сам перекладывает их между диском, RAM и VRAM. В наших тестах картинка бит-в-бит та же, что и в обычном пути, с LoRA и без и с TorchCompileModel, а Qwen-Image 2.1 Q4_K_M на 4 ГБ сэмплирует примерно на 6% быстрее. Нужна ComfyUI с dynamic VRAM (не запущенная с `--disable-dynamic-vram`); иначе используется обычный путь. `dequant_dtype` и `patch_dtype` действуют только в обычном пути.
- Переменные окружения не читаются: каждая настройка — опция узла.

Список моделей, типы квантов и скорость: [docs/models.md](docs/models.md), [docs/quants.md](docs/quants.md).

## Известные проблемы

Найдены [бенчмарком](#бенчмарк) в v0.1.0.

Исправлено в 0.1.1:

- **Текстовый энкодер Mistral 3 / Ministral-3 (ERNIE-Image) не загружался** на ComfyUI 0.42 и новее: `KeyError: 'default_num_special_tokens'`.
- **С медленного диска модель больше свободной RAM работала в 2–3 раза медленнее оригинала**, потому что веса, не поместившиеся в страничный кеш, перечитывались на каждом шаге (Flux Q8_0 598 с против 294 с на HDD). Теперь, если `comfy.storage.fast_storage()` из ComfyUI сообщает, что диск медленный, модель копируется в RAM и своп, как в оригинале, если они могут её вместить. В бенчмарке это выровняло прогоны с HDD с оригиналом. ComfyUI определяет тип диска не везде (на btrfs отвечает «неизвестно»); там для модели на медленном диске поставь `mmap_policy` = `copy to RAM`.
- **`test_compile_path` падал на gguf master на RTX 30xx.** F8_E4M3 — это одно приведение типа, сливать там нечего, поэтому он больше не компилируется.

Остаётся:

- **При малом числе шагов модель в mmap может быть медленнее**, чем скопированная: Qwen-Image 20B на 8 шагах (225 с против 193 с), HunyuanVideo 1.5 на 4 шагах (380 с против 310 с). `mmap_policy` = `copy to RAM` копирует её, как оригинал.
- **На 4 ГБ Ideogram 4 и Qwen-Image 2.1 не помещались в VRAM** при деквантовании первого шага. С 0.1.3 загрузчик сообщает ComfyUI, сколько VRAM нужно самому большому весу на время деквантования (от 4 до 13.5 байт на элемент, замерено для каждого типа), а не только под результат. В ComfyUI 0.46.4 этот OOM на Qwen-Image 2.1 Q4_K_M больше не воспроизводится, ни с этой правкой, ни без неё; Ideogram 4 заново не проверялся. Если OOM всё же случится, запускай ComfyUI с `--reserve-vram 1`.

## Чего не делает

- Текстовые энкодеры GPT-OSS (энкодер Lens) и Ming-Image не загружаются ни из какого GGUF, ни в одной раскладке тензоров: ComfyUI собирает их MoE-экспертов операцией, которая есть только у его собственных форматов квантования. Запланировано на 0.2. Qwen3.5 и Gemma 4 в раскладке llama.cpp загружаются начиная с 0.1.2 (проверено на GGUF от Unsloth: Qwen3.5-0.8B, Qwen3.5-9B и gemma-4-E2B).
- Большие токен-эмбеддинги текстовых энкодеров деквантуются в fp16 при загрузке, как в оригинале.
- С LoRA квантованный вес деквантуется и патчится на каждом шаге, как в оригинале. Это экономит VRAM.
- `compile_dequant` — один переключатель на весь процесс.
- Модель больше RAM читается с диска на каждом шаге, поэтому её скорость зависит от диска.

Подробнее: [docs/README.md](docs/README.md). Предложения: [Discussions](https://github.com/Zrn59/ComfyUI-GGUF-Next/discussions).

## Тесты

| Проверка | Результат |
| --- | --- |
| pytest: 25 тестов ядер, слоёв и загрузчика. CPU и CUDA, с `torch.compile` и без, gguf 0.13.0, 0.17.1, 0.19.0 и master | все проходят |
| Каждое ядро деквантования, для которого в gguf-py 0.19 есть эталон (24 типа), синтетические данные, выход в fp32, CPU и CUDA. У Q1_0 и Q8_K свои тесты | бит-в-бит |
| Картинка Anima против city96: Unet Loader (GGUF), Advanced, с LoRA, оба режима mmap (`mmap_policy`, до 0.1.3 — переменная `GGUF_RELEASE_MMAP`) | бит-в-бит |
| Кодирование текста Qwen2.5-VL-7B против city96 и leejet | бит-в-бит |
| `compile_dequant` на каждом квантованном тензоре файла Anima | никогда не дальше от fp32, чем обычный путь |
| Бенчмарк: 2481 задача, 22 диффузионные модели, 10 семейств текстовых энкодеров, 10 других паков | [результаты выше](#бенчмарк), сырые данные на [GitHub](https://github.com/Zrn59/ComfyUI-GGUF-Next-benchmark) и [Hugging Face](https://huggingface.co/datasets/Zrn59/ComfyUI-GGUF-Next-benchmark) |
| LTX-2.5 и MiniMax H3, текст в видео со звуком, только из GGUF | видео выше |
| `pip install -r requirements.txt` в venv с ComfyUI | добавляет только `gguf` и `protobuf`, `pip check` чистый |

CI гоняет pytest на каждый пуш. Как запустить и полный список проверок: [docs/testing.md](docs/testing.md). Все изменения перечислены в [CHANGELOG.md](CHANGELOG.md).

## Авторы

- **[Zrn59](https://github.com/Zrn59)**, ведущий разработчик. Идея форка и решения о том, что он должен уметь: какие модели, типы квантов и текстовые энкодеры поддерживать, с какими паками сравнивать, что считать готовым. Код вместе с Claude, проверка изменений на реальных моделях и большая часть найденных здесь багов, приёмка каждого результата и решение, что идёт в релиз. В бенчмарке — что тестировать (модели, паки, сценарии), корректировка методики замеров и решения, какие прогоны добавить.
- **Claude** (Opus 5.5, ИИ-агент Anthropic, в Claude Code), соразработчик. Писал код вместе с Zrn59: ядра деквантования, изменения загрузчика и слоёв, тесты и документацию. Прогонял первые сравнения с другими паками и сгенерировал примеры видео. В отдельной сессии написал код бенчмарка и три дня вёл его прогон, следя за задачами, логами и результатами.

Автор коммитов — Zrn59, Claude указан соавтором.

## Лицензия

Apache-2.0. См. [LICENSE](LICENSE), [NOTICE](NOTICE) и [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- Оригинальный проект: © [city96](https://github.com/city96/ComfyUI-GGUF) и контрибьюторы ComfyUI-GGUF.
- Маппинг mmproj для Qwen3-VL, отпечатки Ideogram4, Krea2, MiniMax и Qwen-Image 2.1, а также сопоставление ключей и поправки Qwen3.5 в раскладке llama.cpp взяты из [leejet/ComfyUI-GGUF](https://github.com/leejet/ComfyUI-GGUF).
- Чтение форматов ConvRot в GGUF (Q8_CR, Q4_CR, Q4_CR_L, Q1_CR_XL), карта ключей Gemma 4 в раскладке llama.cpp, ключи токенизаторов в виде сырых байтов и заглушки Qwen3-VL без mmproj сделаны по [molbal/ComfyUI-GGUF](https://github.com/molbal/ComfyUI-GGUF) (Apache-2.0).
- Пересборка токенизатора Gemma 4 из метаданных GGUF сделана по [Nif00/ComfyUI-GGUF](https://github.com/Nif00/ComfyUI-GGUF) (Apache-2.0).
- Поворот Адамара для ConvRot совпадает с [comfy_kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Comfy-Org, Apache-2.0).
- Ядра деквантования портированы с эталонного кода gguf-py / ggml из [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
