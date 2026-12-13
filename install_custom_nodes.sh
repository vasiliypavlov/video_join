#!/usr/bin/env bash
#
# install_custom_nodes.sh - установка нод, необходимых для video_join (join_clips.py)
#
# Использование:
#   bash install_custom_nodes.sh /путь/к/ComfyUI
#   COMFYUI_DIR=/путь/к/ComfyUI bash install_custom_nodes.sh
#
# Опции:
#   --cupy     поставить cupy для CUDA-операций RIFE (быстрее, нужна NVIDIA-сборка cupy)
#   --no-cupy  (по умолчанию) вариант без cupy
#   --no-deps  не ставить зависимости RIFE
#   --no-patch не применять патч ноды RIFE (инкрементальная сборка кадров + float16)
#
set -euo pipefail

COMFYUI_DIR=""
USE_CUPI="no"
SKIP_DEPS="no"
SKIP_PATCH="no"

for arg in "$@"; do
  case "$arg" in
    --cupy)    USE_CUPI="yes" ;;
    --no-cupy) USE_CUPI="no" ;;
    --no-deps) SKIP_DEPS="yes" ;;
    --no-patch) SKIP_PATCH="yes" ;;
    -*)        echo "Неизвестный аргумент: $arg"; exit 1 ;;
    *)         COMFYUI_DIR="$arg" ;;
  esac
done

if [ -z "$COMFYUI_DIR" ] && [ -n "${COMFYUI_DIR:-}" ]; then
  COMFYUI_DIR="$COMFYUI_DIR"
fi

if [ -z "$COMFYUI_DIR" ]; then
  echo "Укажите каталог ComfyUI: bash install_custom_nodes.sh /путь/к/ComfyUI" >&2
  exit 1
fi

if [ ! -d "$COMFYUI_DIR" ]; then
  echo "Каталог не найден: $COMFYUI_DIR" >&2
  exit 1
fi

CUSTOM="$COMFYUI_DIR/custom_nodes"
mkdir -p "$CUSTOM"

# --- Python, которым запускается ComfyUI -------------------------------------
PY=""
for cand in "$COMFYUI_DIR/venv/bin/python" "$COMFYUI_DIR/.venv/bin/python" "$(command -v python3 || true)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then PY="$cand"; break; fi
done
if [ -z "$PY" ]; then
  echo "Не найден интерпретатор Python. Проверьте окружение ComfyUI." >&2
  exit 1
fi
echo "Python: $PY"

# --- ComfyUI-Frame-Interpolation (нода RIFE VFI) -------------------------------
FI_DIR="$CUSTOM/ComfyUI-Frame-Interpolation"
FI_REPO="https://github.com/Fannovel16/comfyui-frame-interpolation.git"
FI_COMMIT="26545cc2dd95bc3d27f056016300673bdeee78f5"

if [ -d "$FI_DIR/.git" ]; then
  echo "ComfyUI-Frame-Interpolation уже установлен, обновляю..."
  git -C "$FI_DIR" fetch --quiet origin main || true
  git -C "$FI_DIR" checkout --quiet "$FI_COMMIT" || echo "  (не удалось зафиксировать $FI_COMMIT, оставляю текущий HEAD)"
else
  echo "Клонирую ComfyUI-Frame-Interpolation..."
  git clone --quiet "$FI_REPO" "$FI_DIR"
  git -C "$FI_DIR" checkout --quiet "$FI_COMMIT" || echo "  (коммит $FI_COMMIT не найден, оставляю текущий HEAD)"
fi

if [ "$SKIP_DEPS" = "yes" ]; then
  echo "Зависимости пропущены (--no-deps)."
else
  echo "Ставлю зависимости RIFE..."
  if [ "$USE_CUPI" = "yes" ]; then
    "$PY" -m pip install -r "$FI_DIR/requirements-with-cupy.txt"
  else
    "$PY" -m pip install -r "$FI_DIR/requirements-no-cupy.txt"
  fi
fi

mkdir -p "$FI_DIR/ckpts/rife"

# --- Патч ноды RIFE VFI ------------------------------------------------------
# Инкрементальная сборка кадров (пик RAM ниже в несколько раз) + виджет
# out_dtype (float32/float16). Патч идемпотентен, исходный файл сохраняется
# как __init__.py.orig, откат - patch_rife_node.py --revert.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ "$SKIP_PATCH" = "yes" ]; then
  echo "Патч RIFE VFI пропущен (--no-patch)."
else
  echo "Применяю патч RIFE VFI..."
  "$PY" "$SCRIPT_DIR/patch_rife_node.py" "$COMFYUI_DIR"
fi

# --- Проверка остальных паков -------------------------------------------------
check_pack() {
  local name="$1" dir="$2"
  if [ -d "$CUSTOM/$dir" ]; then
    echo "OK   $name найден ($dir)"
  else
    echo "WARN $name не найден ($dir) - установите через ComfyUI Manager"
  fi
}
check_pack "ComfyUI-VideoHelperSuite" "ComfyUI-VideoHelperSuite"
check_pack "ComfyUI_essentials"       "ComfyUI_essentials"
check_pack "ComfyUI_ProPainter_Nodes" "ComfyUI_ProPainter_Nodes"
check_pack "ComfyUI-SeedVR2_VideoUpscaler" "ComfyUI-SeedVR2_VideoUpscaler"

if [ -f "$SCRIPT_DIR/propainter_offload_node.py" ]; then
  cp -f "$SCRIPT_DIR/propainter_offload_node.py" "$CUSTOM/propainter_offload_node.py"
  echo "OK   установлена нода ProPainterOutpaintOffload ($CUSTOM/propainter_offload_node.py)"
fi
if [ -f "$SCRIPT_DIR/seedvr2_offload_node.py" ]; then
  cp -f "$SCRIPT_DIR/seedvr2_offload_node.py" "$CUSTOM/seedvr2_offload_node.py"
  echo "OK   установлены ноды SeedVR2VideoUpscalerOffload и ImageSharpenChunked ($CUSTOM/seedvr2_offload_node.py)"
fi

# Нода FILM VFI (модель для больших движений) нужна для режима морфа стыка.
if [ -f "$FI_DIR/vfi_models/film.py" ]; then
  echo "OK   нода FILM VFI найдена (ComfyUI-Frame-Interpolation/vfi_models/film.py)"
else
  echo "WARN в пакете ComfyUI-Frame-Interpolation нет ноды FILM VFI - режим"
  echo "     --seam-vfi film и --seam-mode morph не заработают. Нужен пакет"
  echo "     версии 1.0.11 или новее."
fi

# --- Модель rife49.pth --------------------------------------------------------
# Нода RIFE VFI скачивает rife49.pth сама при первом запуске
# (custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/rife49.pth).
# Если автоматическая загрузка заблокирована, качаем вручную:
if [ ! -f "$FI_DIR/ckpts/rife/film_net_fp32.pt" ]; then
  echo "Модель film_net_fp32.pt (для FILM) будет скачана автоматически при первом запуске."
fi

if [ ! -f "$FI_DIR/ckpts/rife/rife49.pth" ]; then
  echo "Модель rife49.pth будет скачана автоматически при первом запуске."
  echo "Ручная загрузка (при отсутствии интернета у ComfyUI):"
  echo "  curl -L -o <FI_DIR>/ckpts/rife/rife49.pth https://huggingface.co/marduk191/rife/resolve/main/rife49.pth"
fi

cat <<'EOF'

Готово. Дальше:
  1. Перезапустите ComfyUI.
  2. Скопируйте оба ролика в каталог ComfyUI/input/.
  3. Для аутпейнта/апскейла в UI можно загрузить propainter_outpaint_offload_safe.json и seedvr2_upscale_offload_safe.json, либо запускайте join_clips.py.
  4. В узлах "Video A (first)" и "Video B (second)" выберите свои файлы.
  5. Проверьте K (длина перехода) и M (множитель RIFE), затем Queue.

Если RAM всё ещё не хватает: в ноде RIFE VFI поставьте dtype=float16,
а out_dtype=float16 - тогда итоговый ряд займёт вдвое меньше памяти.
Проверить состояние патча:  python3 patch_rife_node.py --check <каталог ComfyUI>
Откатить патч:             python3 patch_rife_node.py --revert <каталог ComfyUI>
EOF
