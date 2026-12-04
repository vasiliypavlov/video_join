# video_join

**Smart video joining, jump-cut smoothing, and seam restoration for AI-generated clips and video chains.**  
**Умная склейка видеороликов, устранение рывков на стыках и сглаживание резких скачков внутри готовых видео.**

[🇬🇧 English](#english-version) · [🇷🇺 Русский](#russian-version) · [💝 Support / Поддержать проект](#support--поддержать-проект)

---

## Table of Contents / Содержание

**English**
1. [Overview & Key Features](#en-overview)
2. [Visual Comparisons & Examples (`docs/`)](#en-examples)
3. [Requirements & Installation](#en-install)
4. [Terminal Command Scenarios](#en-scenarios)
5. [ComfyUI Connection & CPU Fallback](#en-comfyui)
6. [Docs, AI Spec & License](#en-license)

**Русский**
1. [Обзор и возможности](#ru-overview)
2. [Наглядные примеры и сравнения (`docs/`)](#ru-examples)
3. [Требования и установка](#ru-install)
4. [Сценарии запуска в терминале](#ru-scenarios)
5. [Подключение ComfyUI и режим CPU](#ru-comfyui)
6. [Спецификация для ИИ, документация и лицензия](#ru-license)

**Project**
- [Support / Поддержать проект](#support--поддержать-проект)

---

<a id="english-version"></a>
# 🇬🇧 English Version

<a id="en-overview"></a>
## 1. Overview & Key Features

`video_join` (`join_clips.py`) solves the most common issues when stitching AI-generated clips (Kling, Wan, Veo, Runway, LTX, etc.) or video segments together:

- **Per-seam smart `auto` mode (default):** analyzes every boundary individually:
  - **Duplicate boundary frame** -> trims the duplicate frame for an exact frame-to-frame cut (`drop_duplicate`).
  - **Smooth continuation on the same scene** -> clean cut (`hard_cut`) with zero quality loss.
  - **Motion/shift jump on the same scene** -> adaptive mini-morph bridge (`M = 3..6` frames, zero original frames dropped).
  - **Different scenes** -> smooth AI morph bridge via ComfyUI (`FILM` / `RIFE`), or static FFmpeg dissolve (`soft_fade`) in CPU mode.
  - **Global override for same-shot seams:** `--auto-cut {auto,hard,fade}` — `auto` (default) decides by metrics, `hard` always cuts sharply, `fade` never cuts sharply (mini-morph or smoothing dissolve instead).
- **Single-video jump smoothing (`smooth`):** scans an already-joined video file for hidden sharp cuts or motion jumps and repairs them in-place with an interpolated bridge without touching clean segments.
- **Audio Crossfade enabled by default:** smoothly blends audio across cuts, fades, and morph bridges (no silent gaps or audio clicks; can be disabled with `--no-audio-crossfade`).
- **Format normalization:** automatically aligns resolution (`--fit pad` or `crop`), FPS (`--interp dup`, `minterpolate`, or `rife`), and trims black padding frames added by video generators.
- **CPU-only or ComfyUI AI mode:** works out of the box with pure FFmpeg (CPU), or uses ComfyUI (`FILM` / `RIFE`) via local input folder or direct HTTP upload. If ComfyUI is unreachable, asks whether to continue on CPU (with clear limitation warnings) or exit.
- **Safe file handling:** prompts before overwriting an existing output file (unless `-y` / `--overwrite` is passed) and supports bilingual CLI help/prompts (`--lang en` / `--lang ru` / `auto`).

---

<a id="en-examples"></a>
## 2. Visual Comparisons & Examples (`docs/`)

All real sample clips, audio-preserved outputs, and side-by-side seam previews are stored in [`docs/`](docs/).

### Case A — Motion Jump + Different Resolutions (`720x1310` + `720x1280`)
`auto` detects the motion jump (`jump_ratio = 10.56`) on the same scene, normalizes resolutions, inserts a 5-frame adaptive `FILM` morph bridge (`M = 6`), and blends audio across the bridge.

| Before (`hard_cut` jump) vs After (`auto` + `FILM` mini-morph) |
| :---: |
| ![Case A seam comparison](docs/case_a_seam_compare.gif) |

- Source clips: [`case_a_clip1.mp4`](docs/case_a_clip1.mp4) · [`case_a_clip2.mp4`](docs/case_a_clip2.mp4)
- Before (sharp jump): [`case_a_before_cut.mp4`](docs/case_a_before_cut.mp4)
- After (`auto` mini-morph `M=6` + audio): [`case_a_after_auto.mp4`](docs/case_a_after_auto.mp4)
- Manual long morph (`M=24` + audio crossfade): [`case_a_morph_full.mp4`](docs/case_a_morph_full.mp4)

### Case B — Camera Shift & Low SSIM (`0.379`)
Static crossfade produces double-image ghosting on camera pan (`101` frames). `auto` with `FILM` switches to a crisp 5-frame morph bridge (`116` frames) with zero ghosting.

| Before (`soft_fade` ghosting) vs After (`auto` + `FILM` mini-morph) |
| :---: |
| ![Case B seam comparison](docs/case_b_seam_compare.gif) |

- Source clips: [`case_b_clip1.mp4`](docs/case_b_clip1.mp4) · [`case_b_clip2.mp4`](docs/case_b_clip2.mp4)
- Before (ghosting dissolve): [`case_b_before_fade.mp4`](docs/case_b_before_fade.mp4)
- After (`auto` mini-morph `M=6` + audio): [`case_b_after_auto.mp4`](docs/case_b_after_auto.mp4)

### Case C — Micro-Jitter (`1 px`) on Same Scene Continuation
High similarity (`ZNCC = 0.9901`), yet a small micro-step (`jump_ratio = 2.4`) makes a hard cut twitch visibly. `auto` applies a tiny 2-frame bridge (`M = 3`) to remove the twitch.

| Before (micro-jerk) vs After (`auto` mini-morph `M=3`) |
| :---: |
| ![Case C seam comparison](docs/case_c_seam_compare.gif) |

- Source clips: [`case_c_clip1.mp4`](docs/case_c_clip1.mp4) · [`case_c_clip2.mp4`](docs/case_c_clip2.mp4)
- Before (micro-jerk cut): [`case_c_before_cut.mp4`](docs/case_c_before_cut.mp4)
- After (`auto` mini-morph `M=3`, +2 frames): [`case_c_after_auto.mp4`](docs/case_c_after_auto.mp4)

### Case D — Shared Boundary Frame (`PSNR 34.87 dB`)
Clips generated in "last frame -> first frame" chain mode share an identical boundary frame. `auto` classifies it as `duplicate` and drops the redundant frame for a lossless frame-accurate join (`87` frames).

- Source clips: [`case_d_clip1.mp4`](docs/case_d_clip1.mp4) · [`case_d_clip2.mp4`](docs/case_d_clip2.mp4)
- Result (`drop_duplicate`, exact join): [`case_d_exact_match.mp4`](docs/case_d_exact_match.mp4)

### Single-Video `smooth` Mode — Fixing a Jump Inside One File
Takes an already-merged clip ([`case_a_before_cut.mp4`](docs/case_a_before_cut.mp4)), automatically locates the internal jump at frame `48`, and inserts a smooth morph + audio crossfade without needing original separate source clips.

| Before (internal jump) vs After (`smooth` + `FILM`) |
| :---: |
| ![Smooth mode comparison](docs/case_smooth_compare.gif) |

- Smoothed single-file output: [`case_smooth_after.mp4`](docs/case_smooth_after.mp4)

---

<a id="en-install"></a>
## 3. Requirements & Installation

- **Python 3.8+**
- **FFmpeg & FFprobe** available in `PATH` (for Windows, FFmpeg from ComfyUI portable or [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) works)
- Optional Python packages (`numpy` speeds up frame metrics, `pytest` for tests):
  ```bash
  pip install -r requirements.txt
  ```
- **Optional ComfyUI (only for `--seam-vfi film` / `rife` or `--interp rife`):**
  Requires [`ComfyUI-Frame-Interpolation`](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) (`>= 1.0.11` for `FILM VFI`) and [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite). Check built-in CLI help anytime:
  ```bash
  python join_clips.py --lang en -h
  ```

---

<a id="en-scenarios"></a>
## 4. Terminal Command Scenarios

**1. Inspect clips and preview seam plan without rendering**
Scans a folder (or explicit files), checks resolutions/FPS/black padding, and prints what `auto` will do at each seam.
```bash
python join_clips.py analyze --input-dir clips
```

**2. Fast automatic join on CPU only (no ComfyUI needed)**
Joins all clips in `clips/` using smart `auto` decisions, duplicate trimming, FFmpeg dissolves on cuts, and Audio Crossfade.
```bash
python join_clips.py join --input-dir clips --out final.mp4
```

**3. Best-quality automatic join with ComfyUI FILM**
Uses `FILM VFI` for morph bridges on scene cuts and motion jumps while keeping pure cuts and duplicate removal lossless.
```bash
python join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film --comfy-url http://127.0.0.1:8188 --log -y
```

**4. Smooth sharp jumps inside a single already-joined video**
Scans one video file for hidden internal cuts/jumps and smooths them automatically with FILM morph + audio crossfade.
```bash
python join_clips.py smooth --input broken_edit.mp4 --out smoothed.mp4 --seam-vfi film --comfy-url http://127.0.0.1:8188 --log -y
```

**5. Join specific files in explicit order & crop to uniform aspect ratio**
Passes exact file paths instead of scanning a folder and crops mismatched aspect ratios (`--fit crop`) instead of adding black bars.
```bash
python join_clips.py join --input part1.mp4 part2.mp4 part3.mp4 --out final.mp4 --fit crop --seam-vfi film -y
```

**6. Interactive manual review of each seam (`manual`)**
Asks you step by step what to apply at every seam (`cut`, `fade`, `morph`, `crossfade`, `exact`) and prints a reusable `--seam-override` string.
If `--seam-vfi` is not given, picking `morph` / `crossfade` in the menu asks which interpolation backend to use (**FILM** for large motion, **RIFE** for speed) and re-plans the whole chain with it; an explicit `--seam-vfi none` keeps the CPU-only behaviour.
```bash
python join_clips.py join --input-dir clips --out final.mp4 --mode manual --seam-vfi film --log
```

**7. Replay fixed per-seam overrides non-interactively**
Applies custom actions to specific seam numbers (1-based) while keeping `auto` logic for all other seams.
```bash
python join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film --seam-override "1:cut,2:morph:16,3:fade:10" -y
```

**8. Force a long cinematic morph bridge (`M=24`) on every seam**
Switches to `exact` + `morph` with multiplier `24` (inserts a 23-frame AI morph bridge between clips with audio crossfade).
```bash
python join_clips.py join --input-dir clips --out morph_long.mp4 --mode exact --seam-vfi film --seam-mode morph --seam-multiplier 24 --log -y
```

**9. Disable Audio Crossfade or customize audio fade length**
Audio crossfade is active by default; use `--no-audio-crossfade` for raw concatenated audio or adjust `--audio-fade-ms`.
```bash
python join_clips.py join --input-dir clips --out raw_audio.mp4 --no-audio-crossfade -y
python join_clips.py join --input-dir clips --out soft_audio.mp4 --audio-fade-ms 120 -y
```

**10. Normalize mixed-FPS clips smoothly (CPU `minterpolate` or ComfyUI `rife`)**
Avoids frame-duplication stutter when mixing 24/25/30/60 fps clips by interpolating frames cleanly.
```bash
python join_clips.py join --input-dir mixed_fps --out smooth_fps.mp4 --fps 30 --interp minterpolate -y
```

**11. Windows local ComfyUI input folder staging (faster + auto cleanup)**
Passes the local `ComfyUI/input` directory directly so temporary seam chunks are copied locally and cleaned up automatically.
```bash
python join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film --comfy-url http://127.0.0.1:8188 --comfy-input "D:\ComfyUI_Windows_portable\ComfyUI\input" -y
```

---

<a id="en-comfyui"></a>
## 5. ComfyUI Connection & CPU Fallback

- **`--comfy-url`** defaults to `COMFY_URL` environment variable or `http://127.0.0.1:8188`. If your ComfyUI runs on another port (e.g., `8000` in ComfyUI Desktop), pass `--comfy-url http://127.0.0.1:8000`.
- **`--comfy-input`** is optional. If omitted, `join_clips.py` uploads temporary seam clips directly via HTTP (`POST /upload/image`). If provided, it copies them locally and deletes temporary `seam_*.mp4` files on completion.
- **Unreachable ComfyUI prompt:** if `--seam-vfi film`/`rife` or `--interp rife` is requested while ComfyUI is offline, the script explains CPU-mode limitations (static dissolve instead of AI morph) and asks `[c = CPU / Q = quit]` before processing.

---

<a id="en-license"></a>
## 6. Docs, AI Spec & License

- **Full Technical Specification (for AI models & contributors):** [`AI_TECH_SPEC.md`](AI_TECH_SPEC.md) and [`README_chain.md`](legacy/README_chain.md)
- **License:** [GNU General Public License v3.0 (GPL-3.0)](LICENSE)

---
---

<a id="russian-version"></a>
# 🇷🇺 Русская версия

<a id="ru-overview"></a>
## 1. Обзор и возможности

`video_join` (`join_clips.py`) решает главные проблемы при склейке ИИ-роликов (Kling, Wan, Veo, Runway, LTX и др.) и видеофрагментов в единый ролик без скачков:

- **Умный режим `auto` (по умолчанию):** оценивает каждый стык отдельно и выбирает оптимальное действие:
  - **Общий граничный кадр** -> удаляет дубликат для точной склейки кадр-в-кадр (`drop_duplicate`).
  - **Ровное продолжение того же плана** -> чистая склейка (`hard_cut`) без мыла.
  - **Скачок движения или микро-сдвиг на том же плане** -> адаптивный мини-морф (`M = 3..6` кадров, без потери исходных кадров).
  - **Разные сцены** -> ИИ морф-мост через ComfyUI (`FILM` / `RIFE`) либо статичное растворение FFmpeg (`soft_fade`) в режиме CPU.
  - **Глобальный переключатель для стыков одного плана:** `--auto-cut {auto,hard,fade}` — `auto` (по умолчанию) решает по метрикам, `hard` всегда даёт резкий стык, `fade` никогда не даёт резкого (мини-морф или сглаживающее растворение).
- **Сглаживание одного готового видео (`smooth`):** сканирует уже склеенный ролик на скрытые внутренние скачки и рывки и аккуратно сглаживает только проблемные переходы, не трогая ровные участки.
- **Audio Crossfade включён по умолчанию:** плавно сшивает звук на стыках и внутри морф-мостов без щелчков и провалов в тишину (при необходимости отключается флагом `--no-audio-crossfade`).
- **Автонормализация:** выравнивает разные разрешения (`--fit pad` или `crop`), разные FPS (`--interp dup`, `minterpolate`, `rife`) и обрезает чёрные поля (`black padding`), которые иногда добавляют видеогенераторы.
- **Работает на CPU и с ComfyUI:** базовые режимы работают полностью на FFmpeg; при `--seam-vfi film/rife` подключается к ComfyUI (локально через папку `input` или напрямую по HTTP). Если ComfyUI недоступен, скрипт предупредит об ограничениях CPU и даст выбор: продолжить на CPU или завершить работу.
- **Защита от случайной перезаписи и двуязычный CLI:** спрашивает подтверждение, если выходной файл уже существует (флаг `-y` отключает запрос), справка и подсказки доступны на русском и английском (`--lang ru` / `--lang en` / `auto`).

---

<a id="ru-examples"></a>
## 2. Наглядные примеры и сравнения (`docs/`)

Все реальные исходники, готовые ролики со звуком и GIF-сравнения «До | После» лежат в папке [`docs/`](docs/).

### Кейс A — Скачок движения и разные разрешения (`720x1310` + `720x1280`)
Режим `auto` обнаружил резкий скачок движения (`jump_ratio = 10.56`) на продолжении сцены, привёл кадр к `720x1310`, вставил 5-кадровый адаптивный морф-мост через `FILM` (`M = 6`) и сшил аудиодорожку.

| До (резкий стык `hard_cut`) и После (`auto` + мини-морф `FILM`) |
| :---: |
| ![Сравнение кейса A](docs/case_a_seam_compare.gif) |

- Исходники: [`case_a_clip1.mp4`](docs/case_a_clip1.mp4) · [`case_a_clip2.mp4`](docs/case_a_clip2.mp4)
- До (резкий скачок на стыке): [`case_a_before_cut.mp4`](docs/case_a_before_cut.mp4)
- После (`auto`, мини-морф `M=6` + звук): [`case_a_after_auto.mp4`](docs/case_a_after_auto.mp4)
- Ручной длинный морф (`M=24` + Audio Crossfade): [`case_a_morph_full.mp4`](docs/case_a_morph_full.mp4)

### Кейс B — Сдвиг камеры и низкий SSIM (`0.379`)
Обычное растворение (`101` кадр) даёт заметное двоение контуров при панораме камеры. С `FILM` режим `auto` заменяет растворение на чёткий 5-кадровый морф-мост (`116` кадров) без двоения и вырезания исходных кадров.

| До (растворение `soft_fade` с двоением) и После (`auto` + `FILM`) |
| :---: |
| ![Сравнение кейса B](docs/case_b_seam_compare.gif) |

- Исходники: [`case_b_clip1.mp4`](docs/case_b_clip1.mp4) · [`case_b_clip2.mp4`](docs/case_b_clip2.mp4)
- До (мыльное растворение): [`case_b_before_fade.mp4`](docs/case_b_before_fade.mp4)
- После (`auto`, мини-морф `M=6` + звук): [`case_b_after_auto.mp4`](docs/case_b_after_auto.mp4)

### Кейс C — Микро-дёрганье (`1 px`) на продолжении одного плана
Кадры очень похожи (`ZNCC = 0.9901`), но небольшой шаг объекта (`jump_ratio = 2.4`) создаёт ощутимый рывок. `auto` вставляет короткий 2-кадровый мост (`M = 3`), делая переход незаметным.

| До (микро-рывок) и После (`auto` мини-морф `M=3`) |
| :---: |
| ![Сравнение кейса C](docs/case_c_seam_compare.gif) |

- Исходники: [`case_c_clip1.mp4`](docs/case_c_clip1.mp4) · [`case_c_clip2.mp4`](docs/case_c_clip2.mp4)
- До (микро-рывок на стыке): [`case_c_before_cut.mp4`](docs/case_c_before_cut.mp4)
- После (`auto`, мини-морф `M=3`, +2 кадра): [`case_c_after_auto.mp4`](docs/case_c_after_auto.mp4)

### Кейс D — Общий граничный кадр (`PSNR 34.87 dB`)
Классическая цепочка «последний кадр A = первый кадр B». Режим `auto` распознаёт дубликат (`duplicate`) и удаляет лишний повтор, собирая ролик точно кадр-в-кадр (`87` кадров).

- Исходники: [`case_d_clip1.mp4`](docs/case_d_clip1.mp4) · [`case_d_clip2.mp4`](docs/case_d_clip2.mp4)
- Результат (точная склейка `drop_duplicate`): [`case_d_exact_match.mp4`](docs/case_d_exact_match.mp4)

### Режим `smooth` — исправление скачка внутри ОДНОГО видео
На вход подаётся уже склеенный файл со скрытым резким переходом ([`case_a_before_cut.mp4`](docs/case_a_before_cut.mp4)). Команда `smooth` сама находит скачок на 48-м кадре и сглаживает его морф-мостом + Audio Crossfade без исходных кусков.

| До (скачок внутри файла) и После (`smooth` + `FILM`) |
| :---: |
| ![Сравнение режима smooth](docs/case_smooth_compare.gif) |

- Результат сглаживания одного файла: [`case_smooth_after.mp4`](docs/case_smooth_after.mp4)

---

<a id="ru-install"></a>
## 3. Требования и установка

- **Python 3.8+**
- **FFmpeg и FFprobe** в переменной `PATH` (на Windows подходит `ffmpeg` из сборки ComfyUI portable или [gyan.dev](https://www.gyan.dev/ffmpeg/builds/))
- Опциональные Python-зависимости (`numpy` заметно ускоряет сравнение кадров, `pytest` нужен для тестов):
  ```bash
  pip install -r requirements.txt
  ```
- **Опционально — ComfyUI (нужен только для `--seam-vfi film` / `rife` и `--interp rife`):**
  Требуются ноды [`ComfyUI-Frame-Interpolation`](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) (версия `>= 1.0.11` для `FILM VFI`) и [`ComfyUI-VideoHelperSuite`](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite). Подробную встроенную справку можно открыть в любой момент:
  ```bash
  python join_clips.py --lang ru -h
  ```

---

<a id="ru-scenarios"></a>
## 4. Сценарии запуска в терминале

**1. Предварительный анализ папки с клипами (без рендера)**
Показывает параметры каждого ролика (размер, FPS, чёрные поля) и план решений `auto` по каждому стыку.
```bash
python join_clips.py analyze --input-dir clips
```

**2. Быстрая автоматическая склейка на CPU (без ComfyUI)**
Собирает все клипы из `clips/` в режиме `auto`: удаляет дубликаты кадров, чистые планы режет ровно, а разные сцены сводит растворением FFmpeg со звуком.
```bash
python join_clips.py join --input-dir clips --out final.mp4
```

**3. Максимальное качество: `auto` + нейросетевой интерполятор FILM в ComfyUI**
Подключает `FILM VFI` для вставки плавных морф-мостов на скачках движения и сменах сцен, сохраняя подробный JSON-отчёт (`--log`) и перезаписывая файл без вопросов (`-y`).
```bash
python join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film --comfy-url http://127.0.0.1:8188 --log -y
```

**4. Сглаживание резких склеек внутри ОДНОГО готового видеофайла (`smooth`)**
Находит внутренние скачки внутри готового ролика и плавно заменяет их морф-мостом и Audio Crossfade, не трогая остальной видеоряд.
```bash
python join_clips.py smooth --input broken_edit.mp4 --out smoothed.mp4 --seam-vfi film --comfy-url http://127.0.0.1:8188 --log -y
```

**5. Склейка конкретных файлов в заданном порядке с обрезкой под один формат (`--fit crop`)**
Указывает точный список роликов вместо папки и обрезает несовпадающие края кадра (`crop`) вместо добавления чёрных полос (`pad`).
```bash
python join_clips.py join --input part1.mp4 part2.mp4 part3.mp4 --out final.mp4 --fit crop --seam-vfi film -y
```

**6. Ручной интерактивный разбор каждого стыка (`manual`)**
Показывает метрики стыка и спрашивает действие (`cut`, `fade`, `morph`, `crossfade`, `exact`), а в конце выводит готовую строку `--seam-override` для повтора.
Если `--seam-vfi` не задан, при выборе `morph` / `crossfade` скрипт спросит, какой движок интерполяции использовать (**FILM** - большие движения, **RIFE** - скорость), и перепланирует всю цепочку под него; явный `--seam-vfi none` оставляет режим только на CPU.
```bash
python join_clips.py join --input-dir clips --out final.mp4 --mode manual --seam-vfi film --log
```

**7. Повторная сборка с точечными правками через `--seam-override`**
Переопределяет только нужные номера стыков (с 1), оставляя для всех остальных автоматику `auto`.
```bash
python join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film --seam-override "1:cut,2:morph:16,3:fade:10" -y
```

**8. Длинный художественный морф-мост (`M=24`) на всех стыках**
Принудительно вставляет длинный 23-кадровый ИИ-морф между роликами в режиме `exact` с плавным аудиопереходом.
```bash
python join_clips.py join --input-dir clips --out morph_long.mp4 --mode exact --seam-vfi film --seam-mode morph --seam-multiplier 24 --log -y
```

**9. Отключение Audio Crossfade или настройка длины аудиоперехода**
По умолчанию кроссфейд звука включён во всех режимах; его можно выключить флагом `--no-audio-crossfade` или изменить длину на прямых стыках через `--audio-fade-ms`.
```bash
python join_clips.py join --input-dir clips --out raw_audio.mp4 --no-audio-crossfade -y
python join_clips.py join --input-dir clips --out soft_audio.mp4 --audio-fade-ms 120 -y
```

**10. Выравнивание роликов с разным FPS без «залипания» (`minterpolate`)**
Если в папке смешаны видео с 24/25/30/60 fps, плавно дорисовывает кадры на CPU (либо `--interp rife` через ComfyUI).
```bash
python join_clips.py join --input-dir mixed_fps --out smooth_fps.mp4 --fps 30 --interp minterpolate -y
```

**11. Windows: ускоренная передача в локальную папку ComfyUI и автоочистка временных файлов**
Передаёт путь к `ComfyUI\input` — временные куски не гоняются по HTTP и автоматически удаляются из `input` после рендера.
```bash
python join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film --comfy-url http://127.0.0.1:8188 --comfy-input "D:\ComfyUI_Windows_portable\ComfyUI\input" -y
```

---

<a id="ru-comfyui"></a>
## 5. Подключение ComfyUI и режим CPU

- **`--comfy-url`** берётся из флага, затем из переменной `COMFY_URL`, а по умолчанию равен `http://127.0.0.1:8188`. Если ComfyUI работает на другом порту (например, `8000` в ComfyUI Desktop), передайте `--comfy-url http://127.0.0.1:8000`.
- **`--comfy-input`** указывать необязательно: если флаг не задан, `join_clips.py` сам загрузит временные фрагменты в ComfyUI по HTTP (`POST /upload/image`). Если путь указан, файлы копируются напрямую и удаляются после сборки.
- **Если ComfyUI не запущен:** при указании `--seam-vfi film/rife` или `--interp rife` скрипт выведет причину, предупредит об ограничениях режима CPU (статичное растворение вместо ИИ-морфа) и предложит выбор `[c = CPU / Q = завершить]`.

---

<a id="ru-license"></a>
## 6. Спецификация для ИИ, документация и лицензия

- **Подробная техническая спецификация (для ИИ-моделей и разработчиков):** [`AI_TECH_SPEC.md`](AI_TECH_SPEC.md) и [`README_chain.md`](legacy/README_chain.md)
- **Лицензия:** [GNU General Public License v3.0 (GPL-3.0)](LICENSE)

---

## Support / Поддержать проект

**USDT (TRC-20):**

```text
TG7fET9fATyShXwY9So7EBYbzN7htwf5nz
```

**TON / USDT (TON):**

```text
UQB550MBpr2IXxBz9seAm7N9kLqOiFGOJWIx4AqB7C3p-MkE
```

**Bitcoin (BTC):**

```text
bc1pqr3ds2yrt2z7z94q5js3sat6q5cf3uzlelsz2fkkqyuhlxr7us0smvf0ch
```
