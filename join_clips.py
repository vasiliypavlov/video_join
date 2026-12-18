#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
join_clips.py - сборка цепочки коротких роликов (video_01, video_02, ...) в один файл.

Что делает:
  1. находит ролики в папке и сортирует их естественным порядком;
  2. анализирует каждый (разрешение, fps, число кадров, кодеки, звук);
  3. сравнивает последний кадр каждого ролика с первым кадром следующего
     и решает, как сшивать: кадр в кадр (duplicate drop), кросс-фейд или резкий стык;
  4. приводит все ролики к одному формату (размер, fps, SAR, пиксельный формат, звук);
  5. собирает финальный файл и пишет отчёт (JSON) с решениями по каждому стыку.

Режимы сшивки (--mode):
  exact   если граничные кадры совпадают (PSNR >= --match-db) - второй ролик начинается
          со следующего кадра, дубликат выбрасывается: стык кадр в кадр без рывка;
  xfade   кросс-фейд длиной --xfade-ms на каждом стыке (ffmpeg xfade/acrossfade);
  cut     резкая склейка по первому кадру;
  dip     видео склеивается кадр в кадр как exact, но звук на стыке гаснет и
          нарастает ("провальный" кросс-фейд, --dip-ms): куски не накладываются,
          длина звука равна длине видео, рассинхрон не накапливается;
  auto    решение по КАЖДОМУ стыку отдельно (в цепочке из трёх роликов один стык
          может быть резким, другой - морфом). Стык классифицируется по метрикам
          граничных кадров:
            duplicate (общий кадр, PSNR >= --match-db) - склейка кадр в кадр;
            same_plan (ZNCC* >= 0.55, структура та же) - резкий стык или короткое
                     статичное растворение (--fade-ms): интерполятор здесь даёт
                     двойные контуры или стойку, между кадрами нет движения;
            different (ZNCC* < 0.55, другая сцена) - морф через ComfyUI
                     (зона Z = M+1), а без ComfyUI - длинное статичное растворение.
          Метрики: PSNR (совпадение в пикселях), ZNCC* (корреляция структур со
          сдвигом - основной признак), SSIM* (сходство, в плоских местах
          завышено), dL (скачок яркости, "ночь -> день").
          Глобальный переключатель для стыков одного плана: --auto-cut
          {auto,hard,fade} (auto - по метрикам, hard - всегда резкий стык,
          fade - никогда не резкий).
          Ручная правка любого стыка: --seam-override "1:cut,2:morph:16".

Поиск точки склейки (--seam-search): если ролики "разъехались" по времени, общий кадр
ищется в окне хвоста предыдущего ролика и головы следующего; найденные лишние кадры по
краям обрезаются, склейка идёт по найденной точке.

Стыки через ComfyUI (--seam-vfi, --seam-mode):
  --seam-vfi {none,rife,film} - интерполятор зоны стыка:
      none  стыки считает скрипт (режимы exact/cut/xfade/dip/auto), ComfyUI не нужен;
      rife  зона стыка (K кадров) считается нодой RIFE - воркфлоу video_join_v3_api.json;
      film  то же, но интерполятор FILM - воркфлоу video_join_v3_film_api.json.
      Договорённость о числе кадров у RIFE и FILM одинаковая: (n-1)*M+1,
      поэтому таймлайн и звук не меняются.
  --seam-mode {crossfade,morph} - как устроена зона стыка:
      crossfade  обычное растворение, поверх него - интерполяция (K кадров);
      morph      настоящий морф: интерполятор строит переход между последним
                 кадром A и первым кадром B, результат смешивается с растворением
                 (по краям зоны - растворение, в центре - морф). Зона = M+1 кадров,
                 поэтому таймлайн удлиняется и звук пересчитывается.
                 Воркфлоу: video_join_v4_api.json (FILM) или video_join_v4_rife_api.json.
  --seam-multiplier - множитель интерполятора M (в морфе это длина зоны: Z = M+1).

  Как это работает:
  - ролики нормализуются и копируются в ComfyUI/input;
  - для каждого стыка ComfyUI собирает зону перехода;
  - скрипт подставляет эти зоны между роликами и собирает финал сам;
  - перед запуском проверяется, что нужная нода есть в установленном ComfyUI.

Приведение fps (--interp): ролики с разной частотой кадров приводятся к общей.
  dup          по умолчанию: фильтр ffmpeg fps= - кадры дублируются, появляется "залипание";
  minterpolate интерполяция по векторам движения средствами ffmpeg (CPU, медленно);
  rife         интерполяция через RIFE в ComfyUI (ролик режется на чанки, чтобы не выесть RAM);
  film         интерполяция через Google FILM в ComfyUI (чанки по <=32 кадра в fp32).
Понижение fps всегда идёт выбрасыванием кадров - это корректно по движению.

Примеры:
  python3 join_clips.py analyze --input-dir clips
  python3 join_clips.py join --input-dir clips --out final.mp4
  python3 join_clips.py smooth --input video.mp4 --out smooth.mp4 --seam-vfi film
  python3 join_clips.py --input video_01.mp4 video_02.mp4 --out final.mp4
  python3 join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film \
      --comfy-url http://127.0.0.1:8188 --seam-multiplier 12
"""
import argparse
import base64
import copy
import hashlib
import json
import locale
import math
import os
import re
import shutil
import signal
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

try:
    import numpy as np
except ImportError:  # numpy не обязателен: сравнение кадров сделаем на байтах
    np = None

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".wmv", ".flv", ".ts", ".mp4v", ".mpeg", ".mpg"}
AUDIO_EXT = {".wav", ".m4a", ".aac", ".mp3", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif"}


def _is_audio_output_path(path):
    """Возвращает True, если расширение выходного пути относится к аудиоформатам."""
    if not path:
        return False
    return os.path.splitext(str(path))[1].lower() in AUDIO_EXT
AUDIO_RATE = 48000
AUDIO_CHANNELS = "stereo"
DEFAULT_HARD_CUT_DECLICK_MS = 15
DEFAULT_EXACT_OVERLAP_S = 0.040
MAX_AUDIO_OVERLAP_S = 0.30
MORPH_MICRO_AUDIO_MAX_S = 0.22
MORPH_AMBIENT_TAIL_MAX_S = 0.15
AUDIO_CURVES = ("qsin", "tri", "hsin", "exp", "log")
AUDIO_MODES = ("auto", "crossfade", "dip", "cut")

# Какой API-воркфлоу соответствует паре (режим зоны, интерполятор)
SEAM_WORKFLOWS = {
    ("crossfade", "rife"): "video_join_v3_api.json",
    ("crossfade", "film"): "video_join_v3_film_api.json",
    ("morph", "film"): "video_join_v4_api.json",
    ("morph", "rife"): "video_join_v4_rife_api.json",
}

VFI_NODES = ("RIFE VFI", "FILM VFI")

_HERE_DIR = os.path.dirname(os.path.abspath(__file__))
if _HERE_DIR not in sys.path:
    sys.path.insert(0, _HERE_DIR)
import seam_presets as sp


def json_safe(obj):
    """Сериализатор для отчёта: numpy-типы в JSON не умеют (numpy.bool_ в том числе)."""
    if np is not None:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
    raise TypeError("не сериализуемый тип: %s" % type(obj).__name__)


def detect_cli_lang(argv=None):
    """Определяет язык CLI (--help и интерактив): учитывает --lang и локаль терминала."""
    args = list(argv) if argv is not None else []
    for i, a in enumerate(args):
        if a == "--lang" and i + 1 < len(args):
            val = args[i + 1].strip().lower()
            if val in ("ru", "en"):
                return val
        elif a.startswith("--lang="):
            val = a.split("=", 1)[1].strip().lower()
            if val in ("ru", "en"):
                return val
    for env_key in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        val = (os.environ.get(env_key) or "").strip().lower()
        if val and val not in ("c", "posix", "c.utf-8", "c.utf8"):
            return "ru" if val.startswith("ru") else "en"
    try:
        loc = (locale.getlocale()[0] or "").lower()
        if loc:
            return "ru" if (loc.startswith("ru") or "russian" in loc) else "en"
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            lid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            if (lid & 0x3FF) == 0x19:  # LANG_RUSSIAN
                return "ru"
        except Exception:
            pass
    return "en"


_RUNTIME_LANG = None


def _tr(lang, en, ru):
    return ru if lang == "ru" else en


def set_runtime_lang(lang):
    global _RUNTIME_LANG
    if lang in ("en", "ru"):
        _RUNTIME_LANG = lang
    else:
        _RUNTIME_LANG = None


def _msg(en, ru):
    lang = _RUNTIME_LANG or detect_cli_lang(sys.argv[1:])
    return ru if lang == "ru" else en


def check_ffmpeg_tools():
    missing = [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    if missing:
        raise SystemExit(_msg(
            "Required tool(s) not found in PATH: %s. Install FFmpeg first." % ", ".join(missing),
            "В PATH не найдены обязательные утилиты: %s. Установите FFmpeg." % ", ".join(missing),
        ))


def ensure_parent_dir(path):
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)




def _dir_writable(d):
    if not d or not os.path.isdir(d):
        return False
    probe = None
    try:
        fd, probe = tempfile.mkstemp(prefix=".wj_perm_", dir=d)
        os.close(fd)
        return True
    except Exception:
        return False
    finally:
        if probe and os.path.exists(probe):
            try:
                os.remove(probe)
            except Exception:
                pass


def _pick_auto_output_base_dir(paths, input_dir=None):
    cands = []
    if paths:
        abs_dirs = [os.path.dirname(os.path.abspath(p)) for p in paths]
        if len(set(abs_dirs)) == 1:
            cands.append(abs_dirs[0])
        elif abs_dirs:
            try:
                cands.append(os.path.commonpath(abs_dirs))
            except Exception:
                cands.append(abs_dirs[0])
            cands.append(abs_dirs[0])
    if input_dir:
        cands.append(os.path.abspath(input_dir))
    cands.append(os.getcwd())
    seen = set()
    for c in cands:
        if not c or c in seen:
            continue
        seen.add(c)
        if _dir_writable(c):
            return c
    return os.getcwd()


def allocate_auto_output_dir(paths, input_dir=None, prefix="join_video_"):
    """Создаёт уникальную папку join_video_<N> в папке с входными роликами (или в cwd, если нет прав на запись)."""
    base = _pick_auto_output_base_dir(paths, input_dir=input_dir)
    n = 1
    while True:
        cand = os.path.join(base, "%s%d" % (prefix, n))
        if not os.path.exists(cand):
            os.makedirs(cand, exist_ok=True)
            return os.path.abspath(cand)
        n += 1


def resolve_batch_output_dir(paths, args):
    """Определяет выходную папку для пакетной обработки (--out-dir или авто join_video_<N>)."""
    out_dir = getattr(args, "out_dir", None)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        return os.path.abspath(out_dir)
    out_arg = getattr(args, "out", None)
    if out_arg:
        ext = os.path.splitext(out_arg)[1].lower()
        if ext in VIDEO_EXT:
            raise SystemExit(_msg(
                "For multiple clips (%d), specify --out-dir instead of a single file --out %s"
                % (len(paths), out_arg),
                "Для пакетной обработки (%d файлов) используйте --out-dir вместо одиночного --out %s"
                % (len(paths), out_arg),
            ))
        os.makedirs(out_arg, exist_ok=True)
        return os.path.abspath(out_arg)
    chosen = allocate_auto_output_dir(paths, input_dir=getattr(args, "input_dir", None))
    print(_msg(
        "Output directory: %s" % chosen,
        "Папка вывода: %s" % chosen,
    ))
    return chosen


def resolve_single_output_path(paths, args, default_name="output.mp4"):
    """Определяет выходной файл для 1 ролика / join: --out, --out-dir/<name> или join_video_<N>/<name>."""
    out_arg = getattr(args, "out", None)
    if out_arg:
        return os.path.abspath(out_arg)
    out_dir = getattr(args, "out_dir", None)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        return os.path.abspath(os.path.join(out_dir, default_name))
    chosen_dir = allocate_auto_output_dir(paths, input_dir=getattr(args, "input_dir", None))
    out_path = os.path.join(chosen_dir, default_name)
    print(_msg(
        "Output directory: %s" % chosen_dir,
        "Папка вывода: %s" % chosen_dir,
    ))
    return out_path
def resolve_cache_dir(args):
    """Локальный каталог кэша для стыков и FPS-интерполяции (None, если --no-cache)."""
    if getattr(args, "no_cache", False):
        return None
    explicit = getattr(args, "cache_dir", None)
    if explicit:
        return os.path.abspath(explicit)
    out_p = getattr(args, "out", None)
    if out_p:
        return os.path.join(os.path.dirname(os.path.abspath(out_p)), ".join_clips_cache")
    return None


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _hash_video_pixels(path):
    """Хеш декодированных YUV420p-кадров (устойчив к заголовкам/таймстемпам контейнера)."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    h = hashlib.sha256()
    try:
        while True:
            chunk = p.stdout.read(1048576)
            if not chunk:
                break
            h.update(chunk)
        _, _err = p.communicate()
        if p.returncode == 0:
            return h.hexdigest()
    except Exception:
        try:
            p.kill()
            p.wait()
        except Exception:
            pass
    return _sha256_file(path)


def _hash_audio_pcm(path):
    if not path or not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if path.lower().endswith(".wav") and os.path.getsize(path) > 44:
            f.seek(44)
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _cache_fetch(cache_dir, key_name, dst_path):
    if not cache_dir:
        return None
    src = os.path.join(cache_dir, key_name)
    if os.path.isfile(src) and os.path.getsize(src) > 0:
        ensure_parent_dir(dst_path)
        shutil.copy2(src, dst_path)
        return dst_path
    return None


def _cache_store(cache_dir, key_name, src_path):
    if not cache_dir or not os.path.isfile(src_path):
        return
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, key_name)
    tmp_dst = "%s.tmp.%d.%s" % (dst, os.getpid(), uuid.uuid4().hex[:8])
    try:
        shutil.copy2(src_path, tmp_dst)
        os.replace(tmp_dst, dst)
    except Exception:
        try:
            if os.path.exists(tmp_dst):
                os.remove(tmp_dst)
        except OSError:
            pass


def confirm_overwrite(out_path, overwrite=False):
    abs_out = os.path.abspath(out_path)
    if overwrite or not os.path.exists(abs_out):
        return
    prompt = _msg(
        "Output file already exists: %s. Overwrite? [y/N]: " % abs_out,
        "Файл назначения уже существует: %s. Перезаписать? [y/N]: " % abs_out,
    )
    try:
        ans = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = ""
    if ans not in ("y", "yes", "д", "да"):
        raise SystemExit(_msg(
            "Aborted: destination file exists (pass -y / --overwrite to overwrite).",
            "Отмена: файл назначения уже существует (используйте -y / --overwrite для перезаписи).",
        ))


def resolve_report_path(report_arg, out_path=None, input_dir=None):
    """Путь к JSON-отчёту или None, если отчёт не запрошен."""
    if not report_arg:
        return None
    if report_arg == "__AUTO__":
        if out_path:
            return os.path.splitext(os.path.abspath(out_path))[0] + ".report.json"
        base_dir = os.path.abspath(input_dir or ".")
        return os.path.join(base_dir, "analyze.report.json")
    return os.path.abspath(report_arg)


# --------------------------------------------------------------------------- утилиты
def run(cmd, check=True, capture=True):
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE if capture else None,
                       stderr=subprocess.PIPE)
    if check and p.returncode != 0:
        err = (p.stderr or b"").decode("utf-8", "replace")[-2000:]
        raise RuntimeError("command failed (%s):\n%s" % (" ".join(cmd), err))
    return p


def run_bytes(cmd):
    p = run(cmd)
    return p.stdout


_FPS_MODE = None


def decode_frames(path, vf=None, pix_fmt="gray", extra=None):
    """Декодирует кадры ролика БЕЗ приведения к постоянной частоте кадров.

    Нужно для файлов с нерегулярными таймстемпами (VFR - например, после
    setpts с -fps_mode passthrough). При обычном декоде ffmpeg сводит такой
    поток к CFR и часть кадров теряется: из 124 кадров остаётся 50, и
    индексы кадров в разных проходах разъезжаются. После такой обрезки
    детектор чёрного padding'а отрезал не то.

    Опция (-fps_mode passthrough, в старых ffmpeg -vsync 0) подбирается
    один раз и запоминается.
    """
    global _FPS_MODE
    modes = [["-fps_mode", "passthrough"], ["-vsync", "0"]]
    if _FPS_MODE:
        modes = [[_FPS_MODE, "passthrough" if _FPS_MODE == "-fps_mode" else "0"]]
    last = None
    for mode in modes:
        cmd = ["ffmpeg", "-v", "error", "-i", path] + mode
        if vf:
            cmd += ["-vf", vf]
        if extra:
            cmd += list(extra)
        cmd += ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p.returncode == 0:
            _FPS_MODE = mode[0]
            return p.stdout
        last = p
    err = (last.stderr or b"").decode("utf-8", "replace")[-800:] if last else ""
    raise RuntimeError("ffmpeg не смог декодировать %s:\n%s" % (path, err))


def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(name))]


def ffprobe(path):
    out = run(["ffprobe", "-v", "error", "-print_format", "json",
               "-show_streams", "-show_format", path]).stdout
    data = json.loads(out)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    fmt = data.get("format", {})
    info = {
        "path": path,
        "name": os.path.basename(path),
        "size_bytes": int(fmt.get("size", 0)),
        "duration": float(fmt.get("duration", 0.0) or 0.0),
        "has_video": v is not None,
        "has_audio": a is not None,
    }
    if v:
        info.update({
            "width": int(v.get("width", 0)),
            "height": int(v.get("height", 0)),
            "codec": v.get("codec_name"),
            "pix_fmt": v.get("pix_fmt"),
            "sar": v.get("sample_aspect_ratio", "1:1"),
            "fps": parse_fps(v.get("avg_frame_rate") or v.get("r_frame_rate")),
            "r_fps": parse_fps(v.get("r_frame_rate")),
        })
    if a:
        info.update({
            "audio_codec": a.get("codec_name"),
            "sample_rate": int(a.get("sample_rate", 0) or 0),
            "channels": int(a.get("channels", 0) or 0),
        })
    return info


def parse_fps(text):
    if not text or text in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in str(text):
            num, den = str(text).split("/")
            den = float(den)
            return float(num) / den if den else 0.0
        return float(text)
    except Exception:
        return 0.0


def count_frames(path):
    """Точное число кадров (полный декод) - нужно для кадро-точной нарезки."""
    out = run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
               "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path]).stdout
    txt = out.decode().strip().splitlines()
    if txt and txt[0].strip().isdigit():
        return int(txt[0].strip())
    info = ffprobe(path)
    return int(round(info.get("duration", 0.0) * info.get("fps", 0.0)))


def frame_raw(path, index, width, height, scale_to=None):
    """Один кадр как сырой RGB24 (без записи файла).
    scale_to - привести кадр к общему размеру, чтобы сравнение было корректным
    для роликов разного разрешения."""
    vf = "select=eq(n\\,%d)" % index
    if scale_to:
        vf += ",scale=%d:%d" % (scale_to[0], scale_to[1])
    data = run_bytes(["ffmpeg", "-v", "error", "-i", path, "-vf", vf,
                      "-vsync", "0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    width, height = scale_to if scale_to else (width, height)
    need = width * height * 3
    if len(data) < need:
        raise RuntimeError("не удалось прочитать кадр %d из %s" % (index, path))
    if np is not None:
        return np.frombuffer(data[:need], dtype=np.uint8).astype(np.float32)
    return data[:need]


def compare_frames(a, b):
    """MAE и PSNR между двумя кадрами (0..255)."""
    if np is not None:
        diff = np.abs(a - b)
        mae = float(diff.mean())
        mse = float((diff ** 2).mean())
    else:
        n = min(len(a), len(b))
        s = 0
        s2 = 0
        for i in range(n):
            d = abs(a[i] - b[i])
            s += d
            s2 += d * d
        mae = s / n
        mse = s2 / n
    psnr = float("inf") if mse == 0 else 10.0 * math_log10(255.0 ** 2 / mse)
    return {"mae": round(mae, 4), "psnr_db": (None if psnr == float("inf") else round(psnr, 2)),
            "identical": mse == 0}


def frame_luma(path, width, height):
    """Средняя яркость каждого кадра - дешёвая проверка на "чёрный" кадр."""
    w = 64
    h = max(2, int(round(w * float(height) / float(width) / 2.0)) * 2)
    data = decode_frames(path, vf="scale=%d:%d" % (w, h), pix_fmt="gray")
    n = w * h
    count = len(data) // n
    if count == 0:
        return []
    if np is not None:
        a = np.frombuffer(data[:count * n], dtype=np.uint8).reshape(count, h, w)
        return [float(x) for x in a.mean(axis=(1, 2))]
    return [float(sum(data[i * n:(i + 1) * n])) / n for i in range(count)]


def _is_empty_black_frame(frame_bytes, mean_val, thresh):
    """Проверяет, является ли тёмный кадр пустым чёрным padding-ом (а не затуханием/тёмной сценой).

    Учитывает не только среднюю яркость, но и наличие бликов/деталей (p99 и max):
    настоящий fade-out (напр. светящиеся объекты на тёмном фоне) имеет высокий
    p99/max и не обрезается; режется только реально пустой плоский чёрный кадр.
    """
    if thresh <= 0.0 or mean_val >= thresh:
        return False
    mx_limit = max(20.0, float(thresh) * 1.35)
    p99_limit = max(10.0, float(thresh) * 0.65)
    if np is not None:
        arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        mx = float(arr.max()) if arr.size else 0.0
        if mx > mx_limit:
            return False
        p99 = float(np.percentile(arr, 99)) if arr.size else 0.0
        return p99 <= p99_limit
    if not frame_bytes:
        return True
    mx = max(frame_bytes)
    if mx > mx_limit:
        return False
    samp = frame_bytes[::4] if len(frame_bytes) >= 4 else frame_bytes
    s = sorted(samp)
    p99 = float(s[min(len(s) - 1, int(len(s) * 0.99))])
    return p99 <= p99_limit


def black_trim_range(path, width, height, thresh=18.0, frames=None):
    """Диапазон кадров [start, end) без пустых чёрных "голов" и "хвостов".

    Некоторые генераторы добивают ролик чёрными кадрами (padding). В отличие от
    наивного порога по средней яркости, дополнительно проверяет отсутствие
    ярких деталей/бликов (p99/max), чтобы не срезать тёмные сцены и плавный fade-out.
    """
    w, h = _small_dims((width, height))
    data = decode_frames(path, vf="scale=%d:%d" % (w, h), pix_fmt="gray")
    px = w * h
    n = len(data) // px if px > 0 else 0
    if n == 0:
        return 0, 0
    if frames is not None and n != frames:
        return 0, frames

    def _mean_at(idx):
        fr = data[idx * px:(idx + 1) * px]
        if np is not None:
            return fr, float(np.frombuffer(fr, dtype=np.uint8).mean())
        return fr, float(sum(fr)) / px

    start = 0
    while start < n:
        fr, m = _mean_at(start)
        if not _is_empty_black_frame(fr, m, thresh):
            break
        start += 1
    end = n
    while end > start:
        fr, m = _mean_at(end - 1)
        if not _is_empty_black_frame(fr, m, thresh):
            break
        end -= 1
    if start >= end:                      # ролик целиком чёрный
        return 0, max(1, n)
    return start, end


def math_log10(x):
    import math
    return math.log10(x)


# --------------------------------------------------------------------------- поиск и нормализация
OUTPUT_STEM_RE = re.compile(
    r"^(?:final(?:video)?|out(?:put)?|joined|merged|result|smooth)(?:$|[_-]|\d)",
    re.IGNORECASE,
)


def detect_filename_order_issues(paths):
    """Проверяет, образуют ли файлы в папке единую однозначную нумерацию.

    Допускает пропуски номеров при едином шаблоне (video_1, video_2, video_5 — OK),
    но сигнализирует о смешанных шаблонах (video_1 + video6), отсутствии цифр или
    файлах, похожих на прошлый результат сборки (finalvideo, out_*).
    """
    if len(paths) < 2:
        return {"ambiguous": False, "reasons": [], "tags": {}}

    entries = []
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        tpl = re.sub(r"\d+", "#", stem).lower()
        nums = tuple(int(x) for x in re.findall(r"\d+", stem))
        entries.append((p, stem, tpl, nums))

    unique_tpls = set(e[2] for e in entries)
    reasons = []
    tags = {}

    if len(unique_tpls) > 1:
        reasons.append(_msg(
            "mixed filename patterns (%d templates)" % len(unique_tpls),
            "смешаны разные шаблоны имён (%d вида)" % len(unique_tpls),
        ))
        for p, stem, tpl, _ in entries:
            if OUTPUT_STEM_RE.match(stem):
                tags[p] = _msg("[looks like previous render]", "[похож на прошлый рендер]")

    if any(tags.values()):
        reasons.append(_msg(
            "output-like filename in input folder",
            "в папке найден файл, похожий на результат прошлой сборки",
        ))

    if all(len(e[3]) == 0 for e in entries):
        reasons.append(_msg(
            "filenames have no numeric sequence index",
            "в именах файлов нет числовой нумерации",
        ))

    if len(unique_tpls) == 1 and entries[0][3]:
        num_tuples = [e[3] for e in entries]
        if len(set(num_tuples)) < len(num_tuples):
            reasons.append(_msg(
                "duplicate numeric index in filenames",
                "повторяющиеся номера в именах файлов",
            ))

    return {"ambiguous": bool(reasons), "reasons": reasons, "tags": tags}


def resolve_ambiguous_clip_order(paths, scan, input_dir, lang="en"):
    """Показывает список файлов при неоднозначном порядке и даёт выбрать цепочку вручную."""
    if not scan or not scan.get("ambiguous"):
        return paths

    reasons_txt = "; ".join(scan.get("reasons", []))
    print("")
    print(_tr(lang,
              "Warning: ambiguous filename sequence in '%s' (%s)." % (input_dir, reasons_txt),
              "Внимание: неоднозначный порядок файлов в '%s' (%s)." % (input_dir, reasons_txt)))

    tags = scan.get("tags", {})
    for idx, p in enumerate(paths, 1):
        meta_txt = ""
        try:
            inf = ffprobe(p)
            parts = []
            if inf.get("width") and inf.get("height"):
                parts.append("%dx%d" % (inf["width"], inf["height"]))
            if inf.get("fps"):
                parts.append("%.1ffps" % inf["fps"])
            if inf.get("duration"):
                parts.append("%.1fs" % inf["duration"])
            if parts:
                meta_txt = "  (%s)" % ", ".join(parts)
        except Exception:
            pass
        tag_txt = ("  " + tags[p]) if p in tags else ""
        print("  %2d) %s%s%s" % (idx, os.path.basename(p), meta_txt, tag_txt))

    n = len(paths)
    print(_tr(
        lang,
        "Order options: [Enter]=accept 1..%d | e.g. 3,4,5,2=custom sequence & drop unlisted | [s]=step-by-step | [q]=quit" % n,
        "Выбор порядка: [Enter]=принять 1..%d | напр. 3,4,5,2=свой порядок и отбросить лишние | [s]=пошагово | [q]=выход" % n,
    ))

    chosen = None
    while chosen is None:
        try:
            raw = input(_tr(lang, "Select clip order: ", "Укажите порядок файлов: ")).strip()
        except EOFError:
            print(_tr(lang, "  (EOF: using default natural order)", "  (EOF: оставляем порядок по умолчанию)"))
            return paths
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))

        low = raw.lower()
        if raw == "":
            return paths
        if low == "q":
            raise SystemExit(_tr(lang, "Aborted by user", "Отменено пользователем"))

        if low == "s":
            seq = []
            used = set()
            while len(seq) < n:
                rem = [str(k) for k in range(1, n + 1) if k not in used]
                prompt_msg = (
                    _tr(lang,
                        "  Next clip number %s [%s, Enter=finish]: " % ("#%d" % (len(seq) + 1), ",".join(rem)),
                        "  Номер следующего файла %s [%s, Enter=готово]: " % ("#%d" % (len(seq) + 1), ",".join(rem)))
                )
                try:
                    step_raw = input(prompt_msg).strip()
                except EOFError:
                    break
                except KeyboardInterrupt:
                    raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
                if step_raw == "":
                    if not seq:
                        print(_tr(lang, "  Select at least 1 clip.", "  Выберите хотя бы 1 файл."))
                        continue
                    break
                try:
                    num = int(step_raw)
                except ValueError:
                    print(_tr(lang, "  Enter an integer 1..%d." % n, "  Введите целое число 1..%d." % n))
                    continue
                if not (1 <= num <= n):
                    print(_tr(lang, "  Number must be 1..%d." % n, "  Номер должен быть от 1 до %d." % n))
                    continue
                if num in used:
                    print(_tr(lang, "  Clip %d is already in the sequence." % num,
                              "  Файл %d уже добавлен в цепочку." % num))
                    continue
                used.add(num)
                seq.append(num)
            if seq:
                chosen = [paths[k - 1] for k in seq]
            continue

        # Список номеров через запятую или пробел (напр. "3,4,5,2" или "3 4 5 2")
        tokens = [t for t in re.split(r"[\s,;]+", raw) if t]
        nums = []
        valid = True
        for t in tokens:
            try:
                num = int(t)
            except ValueError:
                valid = False
                break
            if not (1 <= num <= n):
                valid = False
                break
            nums.append(num)
        if not valid or not nums:
            print(_tr(lang,
                      "  Invalid input. Enter Enter, numbers like 3,4,5,2, 's', or 'q'.",
                      "  Некорректный ввод. Введите Enter, номера вроде 3,4,5,2, 's' или 'q'."))
            continue
        chosen = [paths[k - 1] for k in nums]

    print(_tr(lang, "Selected order:", "Выбранный порядок:"))
    for idx, p in enumerate(chosen, 1):
        print("  %2d) %s" % (idx, os.path.basename(p)))
    quoted = " ".join('"%s"' % p for p in chosen)
    print(_tr(lang,
              "Replay exact order without prompt: --input %s" % quoted,
              "Повтор без опроса: --input %s" % quoted))
    return chosen


def collect_clips(input_dir, files=None, pattern=None, allow_audio=False):
    if files:
        paths = list(files)
        for p in paths:
            if not os.path.isfile(p):
                raise SystemExit("файл не найден: %s" % p)
    else:
        paths = []
        audio_paths = []
        for name in os.listdir(input_dir):
            full = os.path.join(input_dir, name)
            if name.startswith("join_video_") or not os.path.isfile(full):
                continue
            if pattern and pattern not in name:
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in VIDEO_EXT:
                paths.append(full)
            elif allow_audio and ext in AUDIO_EXT:
                audio_paths.append(full)
        if not paths and audio_paths:
            paths = audio_paths
    if not files:
        # в папке сортируем естественным порядком (video_2 раньше video_10)
        paths = sorted(paths, key=natural_key)
    if not paths:
        raise SystemExit("ролики не найдены" + (" в папке %s" % input_dir if input_dir else ""))
    return paths


def _clip_fit_stats(src_w, src_h, target_w, target_h):
    """Оценка зазора при pad, обрезки при crop и искажения при stretch в пикселях и процентах."""
    if not src_w or not src_h or not target_w or not target_h:
        return {
            "pad_gap": 0, "crop_cut": 0, "crop_loss_pct": 0.0,
            "stretch_pct": 0.0, "in_w": target_w, "in_h": target_h,
        }
    s_dec = min(target_w / float(src_w), target_h / float(src_h))
    dec_w = max(2, int(round(src_w * s_dec / 2.0)) * 2)
    dec_h = max(2, int(round(src_h * s_dec / 2.0)) * 2)
    pad_gap = max(max(0, target_w - dec_w), max(0, target_h - dec_h))
    s_inc = max(target_w / float(src_w), target_h / float(src_h))
    inc_w = src_w * s_inc
    inc_h = src_h * s_inc
    crop_cut = max(max(0, int(round(inc_w - target_w))), max(0, int(round(inc_h - target_h))))
    area = inc_w * inc_h
    loss_pct = max(0.0, 100.0 * (1.0 - (target_w * target_h) / float(area))) if area > 0 else 0.0
    src_ar = src_w / float(src_h)
    tgt_ar = target_w / float(target_h)
    ar_ratio = max(src_ar / tgt_ar, tgt_ar / src_ar) if src_ar > 0 and tgt_ar > 0 else 1.0
    stretch_pct = max(0.0, (ar_ratio - 1.0) * 100.0)
    return {
        "pad_gap": pad_gap,
        "crop_cut": crop_cut,
        "crop_loss_pct": loss_pct,
        "stretch_pct": stretch_pct,
        "in_w": min(target_w, dec_w),
        "in_h": min(target_h, dec_h),
    }


def resolve_clip_fit(fit, stats, max_stretch=None):
    """Разрешает итоговый fit для клипа с учётом порога --max-stretch."""
    if fit == "stretch" and max_stretch is not None:
        if float(stats.get("stretch_pct", 0.0)) > float(max_stretch) + 1e-6:
            return "crop" if float(stats.get("crop_loss_pct", 0.0)) <= 12.0 else "blur"
    return fit


def _fit_vf_expr(width, height, fit="pad", crop_anchor="center"):
    """FFmpeg filter fragment for pad/crop/blur/stretch/outpaint(pad-preview) with crop_anchor."""
    if fit == "stretch":
        return "scale=%d:%d:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1" % (width, height)
    if fit == "crop":
        if crop_anchor == "top":
            cx, cy = "0", "0"
        elif crop_anchor == "bottom":
            cx, cy = "(iw-ow)", "(ih-oh)"
        else:
            cx, cy = "(iw-ow)/2", "(ih-oh)/2"
        return (
            "scale=%d:%d:force_original_aspect_ratio=increase,"
            "crop=%d:%d:%s:%s,setsar=1"
        ) % (width, height, width, height, cx, cy)
    if fit == "blur":
        blur_r = max(2, min(24, min(width, height) // 16))
        return (
            "split[vj_bg][vj_fg];"
            "[vj_bg]scale=%d:%d:force_original_aspect_ratio=increase,"
            "crop=%d:%d,boxblur=%d:2,setsar=1[vj_bg2];"
            "[vj_fg]scale=%d:%d:force_original_aspect_ratio=decrease,setsar=1[vj_fg2];"
            "[vj_bg2][vj_fg2]overlay=(W-w)/2:(H-h)/2,setsar=1"
        ) % (width, height, width, height, blur_r, width, height)
    return (
        "scale=%d:%d:force_original_aspect_ratio=decrease,"
        "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1"
    ) % (width, height, width, height)


def normalize_clip(src, dst, width, height, fps, fit="pad", crf=16, frames=None,
                   interp="dup", src_fps=None, src_range=None, crop_anchor="center"):
    """Единый формат: размер, SAR 1:1, fps, yuv420p, без звука.

    frames      - точное число кадров на выходе (кадро-точная сборка);
    interp      - "dup" / "drop", "minterpolate" (повышение FPS по векторам),
                  "optical" (понижение FPS minterpolate bidir) или "blend" (framerate);
    src_fps     - исходная частота кадров;
    src_range   - диапазон исходных кадров [start, end), например после обрезки
                  чёрного padding'а;
    crop_anchor - якорь обрезки при fit='crop': center, top, bottom."""
    parts = []
    if src_range:
        parts.append("select=between(n\\,%d\\,%d),setpts=N/FRAME_RATE/TB"
                     % (src_range[0], src_range[1] - 1))
    parts.append(_fit_vf_expr(width, height, fit=fit, crop_anchor=crop_anchor))
    vf = ",".join(parts)
    if interp == "optical" and (not src_fps or src_fps > fps + 0.01):
        vf += ",minterpolate=fps=%s:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1" % fps
    elif interp == "blend" and (not src_fps or src_fps > fps + 0.01):
        vf += ",framerate=fps=%s:interp_start=15:interp_end=240:scene=8.2" % fps
    elif interp == "minterpolate" and src_fps and src_fps < fps - 0.01:
        vf += ",minterpolate=fps=%s:mi_mode=mci:mc_mode=aobmc:vsbmc=1" % fps
    else:
        vf += ",fps=%s" % fps
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src, "-an", "-vf", vf]
    if frames:
        cmd += ["-frames:v", str(frames)]
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
            "-pix_fmt", "yuv420p", dst]
    run(cmd)
    return dst


def extract_audio(src, dst, duration=None):
    """Звук ролика в едином формате (48 кГц, стерео, pcm), обрезанный по длине видео.
    Если звука нет - тишина той же длины."""
    has = ffprobe(src)["has_audio"]
    if has:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", src, "-vn",
               "-af", "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)]
        if duration:
            cmd += ["-t", "%.6f" % duration]
        cmd += ["-c:a", "pcm_s16le", dst]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
               "-i", "anullsrc=r=%d:cl=%s" % (AUDIO_RATE, AUDIO_CHANNELS),
               "-t", "%.6f" % (duration or 0.0), "-c:a", "pcm_s16le", dst]
    run(cmd)
    return dst


def trim_video(src, dst, start, count, fps, crf=16, width=None, height=None):
    """Кадры [start, start+count) ровно (select по индексу + сброс таймстемпов).

    width/height - если заданы, кадр приводится к этому размеру (вписывание
    с полями) и SAR 1:1. Это нужно для кусков, пришедших из ComfyUI: VHS
    округляет размер загруженного ролика вверх до кратного 8 (формат
    AnimateDiff), и без приведения размеры сегментов разойдутся.
    """
    if count <= 0:
        raise RuntimeError("пустой отрезок")
    vf = "select=between(n\\,%d\\,%d),setpts=N/FRAME_RATE/TB" % (start, start + count - 1)
    if width and height:
        vf += (",scale=%d:%d:force_original_aspect_ratio=decrease,"
               "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1"
               % (width, height, width, height))
    run(["ffmpeg", "-y", "-v", "error", "-i", src, "-an", "-vf", vf,
         "-r", "%.6f" % fps, "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
         "-pix_fmt", "yuv420p", dst])
    return dst


def trim_audio(src, dst, start, duration):
    run(["ffmpeg", "-y", "-v", "error", "-ss", "%.6f" % start, "-i", src, "-t", "%.6f" % duration,
         "-c:a", "pcm_s16le", dst])
    return dst


def fade_audio(src, dst, start, duration, fade_in=0.0, fade_out=0.0, curve="qsin"):
    """Кусок звука с затуханием на краях (fade in / fade out)."""
    filters = []
    if fade_in > 0:
        filters.append("afade=t=in:st=0:d=%.6f:curve=%s" % (fade_in, curve))
    if fade_out > 0:
        filters.append("afade=t=out:st=%.6f:d=%.6f:curve=%s" % (max(duration - fade_out, 0.0), fade_out, curve))
    af = ",".join(filters) if filters else "anull"
    run(["ffmpeg", "-y", "-v", "error", "-ss", "%.6f" % start, "-i", src, "-t", "%.6f" % duration,
         "-af", af, "-c:a", "pcm_s16le", dst])
    return dst


def build_silence_audio(duration, out):
    """Тишина заданной длительности (когда --no-audio-crossfade выключает звук морф-моста)."""
    dur = max(float(duration), 0.001)
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", "anullsrc=r=%d:cl=%s:d=%.6f" % (AUDIO_RATE, AUDIO_CHANNELS, dur),
         "-t", "%.6f" % dur, "-c:a", "pcm_s16le", out])
    return out


def _atempo_chain(rate):
    """Цепочка фильтров FFmpeg atempo (каждый этап в безопасном диапазоне 0.5..2.0)."""
    r = max(0.25, min(4.0, float(rate)))
    stages = []
    while r < 0.5:
        stages.append("atempo=0.5000")
        r /= 0.5
    while r > 2.0:
        stages.append("atempo=2.0000")
        r /= 2.0
    stages.append("atempo=%.6f" % r)
    return ",".join(stages)


def _read_wav_edge_stats(wav_path, start_s, dur_s):
    """Оценивает RMS и импульсность (crest factor) участка extracted PCM WAV без ffmpeg."""
    import struct, wave
    try:
        with wave.open(wav_path, "rb") as w:
            sr = w.getframerate() or AUDIO_RATE
            ch = w.getnchannels() or 1
            n_total = w.getnframes()
            i0 = max(0, min(n_total, int(round(start_s * sr))))
            cnt = max(0, min(n_total - i0, int(round(dur_s * sr))))
            if cnt <= 0:
                return 0.0, 1.0
            w.setpos(i0)
            raw = w.readframes(cnt)
    except Exception:
        return 0.0, 1.0
    if not raw:
        return 0.0, 1.0
    if np is not None:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1 and arr.size >= ch:
            arr = arr[: (arr.size // ch) * ch].reshape(-1, ch).mean(axis=1)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    else:
        vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
        sq = sum(v * v for v in vals) / max(len(vals), 1)
        rms = math.sqrt(sq) / 32768.0
        peak = max((abs(v) for v in vals), default=0) / 32768.0
    crest = (peak / rms) if rms > 1e-6 else 1.0
    return rms, crest


def detect_morph_audio_mode(aud_a, a_end, aud_b, b_start, dur, avail_a, avail_b):
    """Авто-выбор озвучки длинного морф-моста: 'stretch' (atempo вперёд) или 'ambient'."""
    if avail_a < 0.35 or avail_b < 0.35:
        return "ambient"
    win_probe_a = min(0.5, max(a_end, 0.0))
    win_probe_b = min(0.5, max(avail_b, 0.0))
    rms_a, crest_a = _read_wav_edge_stats(aud_a, max(0.0, a_end - win_probe_a), win_probe_a)
    rms_b, crest_b = _read_wav_edge_stats(aud_b, b_start, win_probe_b)
    if max(rms_a, rms_b) < 0.012:
        return "ambient"
    if max(crest_a, crest_b) > 7.5:
        return "ambient"
    return "stretch"


def _dip_zone_audio_midpoint(zone_audio, out_wav, dur, fade_d, curve="qsin"):
    """Провальный фейд в середине аудио-зоны стыка: вход=1.0 -> спад к 0 в середине -> подъём к 1.0 на выходе."""
    half = max(dur / 2.0, 0.002)
    d = min(max(float(fade_d), 0.002), half * 0.98)
    c = curve if curve in AUDIO_CURVES else "qsin"
    fc = (
        "[0:a]asplit=2[a1][a2];"
        "[a1]atrim=start=0:end=%.6f,asetpts=PTS-STARTPTS,"
        "afade=t=out:st=%.6f:d=%.6f:curve=%s[o1];"
        "[a2]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS,"
        "afade=t=in:st=0:d=%.6f:curve=%s[o2];"
        "[o1][o2]concat=n=2:v=0:a=1[aout]"
    ) % (half, max(half - d, 0.0), d, c, half, max(dur, half + 0.001), d, c)
    run(["ffmpeg", "-y", "-v", "error", "-i", zone_audio,
         "-filter_complex", fc, "-map", "[aout]",
         "-ar", str(AUDIO_RATE), "-ac", "2", "-c:a", "pcm_s16le", out_wav])
    return out_wav


def _clip_audio_seam_budget(rem_a, rem_b, dur_zone=0.0, orig_a=None, orig_b=None):
    """Рассчитывает адаптивные лимиты аудио-окна под длину склеиваемых клипов.

    Короткие ролики (5-10 с) не терпят агрессивного растяжения WSOLA (r < 0.70) и
    захвата >30% длины: масштабируем окно под длину клипа, чтобы избежать гула и эха.
    Возвращает (max_win_a, max_win_b, r_target, r_min, max_ov).
    """
    rem_a = max(0.0, float(rem_a))
    rem_b = max(0.0, float(rem_b))
    dur_zone = max(0.0, float(dur_zone))
    ref_len = min(rem_a, rem_b)
    if ref_len >= 12.0:
        frac, abs_cap, r_target, r_min, max_ov = 0.16, 1.80, 0.88, 0.80, 0.28
    elif ref_len >= 6.5:
        frac, abs_cap, r_target, r_min, max_ov = 0.20, 1.60, 0.86, 0.78, 0.24
    elif ref_len >= 3.2:
        frac, abs_cap, r_target, r_min, max_ov = 0.26, 1.40, 0.83, 0.72, 0.22
    else:
        frac, abs_cap, r_target = 0.38, 1.20, 0.74
        r_min = 0.45 if ref_len < 2.2 else 0.62
        max_ov = min(0.20, max(0.06, dur_zone * 0.45))

    def _side_cap(rem, orig):
        core_keep = min(0.35, rem * 0.35)
        cap = min(rem * frac, abs_cap, max(0.0, rem - core_keep))
        if orig is not None and orig > 0 and rem < orig:
            used_other = max(0.0, float(orig) - rem)
            max_total_frac = 0.60 if ref_len < 3.2 else 0.48
            cap = min(cap, max(0.0, float(orig) * max_total_frac - used_other))
        return cap

    return _side_cap(rem_a, orig_a), _side_cap(rem_b, orig_b), r_target, r_min, max_ov


def build_morph_bridge_audio(auds, base, seam, zone, fps, out, tail_cap=None, warm_lowpass=False):
    """Audio Crossfade для вставляемого морф-моста (без тишины, гула и эхо-хвостов).

    Ограничивает длину краевых затуханий (<= 75-85 мс, ниже порога заметного эха),
    убирает саб-басовый гул на сложении (highpass) и не режет верхнюю середину до 2.2 кГц.
    """
    dur = zone / float(fps)
    if dur <= 0.0:
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "anullsrc=r=%d:cl=%s" % (AUDIO_RATE, AUDIO_CHANNELS),
             "-t", "0.001", "-c:a", "pcm_s16le", out])
        return out
    a_start, a_end = base[seam]
    b_start, b_end = base[seam + 1]
    # Пропускаем мёртвые нулевые миллисекунды на краях (AAC-прайминг <= 80 мс)
    _, _micro_ta, _p75_a = detect_audio_edge_silence(auds[seam], a_start, a_end, bin_ms=10)
    _micro_hb, _, _p75_b = detect_audio_edge_silence(auds[seam + 1], b_start, b_end, bin_ms=10)
    if 0.0 < _micro_ta <= 0.08 and (a_end - a_start - _micro_ta) >= max(dur, 0.12):
        a_end -= _micro_ta
    if 0.0 < _micro_hb <= 0.08 and (b_end - b_start - _micro_hb) >= max(dur, 0.12):
        b_start += _micro_hb
    # Короткие края <= 75-85 мс не дают эха и не требуют низкочастотной мути 2.2 кГц
    if warm_lowpass:
        max_tail = min(tail_cap if tail_cap is not None else 0.085, 0.085)
    else:
        max_tail = min(tail_cap, 0.075) if tail_cap is not None else min(dur, 0.075)
    wa = min(dur, max_tail, max(a_end - a_start, 0.0))
    wb = min(dur, max_tail, max(b_end - b_start, 0.0))
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    if warm_lowpass:
        fmt += ",highpass=f=60,lowpass=f=6500"
    else:
        fmt += ",highpass=f=40"
    curve = "exp" if warm_lowpass else "tri"
    inputs = ["-f", "lavfi", "-i",
              "anullsrc=r=%d:cl=%s:d=%.6f" % (AUDIO_RATE, AUDIO_CHANNELS, dur)]
    parts = ["[0:a]atrim=0:%.6f,asetpts=PTS-STARTPTS[sil]" % dur]
    idx = 1
    if wa > 0.001:
        inputs += ["-ss", "%.6f" % max(a_end - wa, 0.0), "-t", "%.6f" % wa, "-i", auds[seam]]
        parts.append(
            "[%d:a]%s,areverse,afade=t=out:st=0:d=%.6f:curve=%s,"
            "apad,atrim=0:%.6f,asetpts=PTS-STARTPTS[ba]" % (idx, fmt, wa, curve, dur)
        )
        idx += 1
        mix_inputs = ["[sil]", "[ba]"]
    else:
        mix_inputs = ["[sil]"]
    if wb > 0.001:
        inputs += ["-ss", "%.6f" % b_start, "-t", "%.6f" % wb, "-i", auds[seam + 1]]
        parts.append(
            "[%d:a]%s,afade=t=out:st=0:d=%.6f:curve=%s,"
            "apad=whole_dur=%.6f,atrim=0:%.6f,areverse,asetpts=PTS-STARTPTS[bb]"
            % (idx, fmt, wb, curve, dur, dur)
        )
        idx += 1
        mix_inputs.append("[bb]")
    if len(mix_inputs) == 1:
        parts.append("[sil]anull[a]")
    else:
        parts.append(
            "%samix=inputs=%d:duration=first:dropout_transition=0:normalize=0,"
            "atrim=0:%.6f[a]" % ("".join(mix_inputs), len(mix_inputs), dur)
        )
    run(["ffmpeg", "-y", "-v", "error"] + inputs + [
        "-filter_complex", ";".join(parts), "-map", "[a]", "-c:a", "pcm_s16le", out
    ])
    return out


def _append_anchored_stretch_side(inputs, parts, src_path, src_start, src_act, out_len,
                                  side, out_label, fmt, total_file_dur=None):
    """Строит ветку растяжения A ('a') или B ('b') без apad-провалов в ноль и без дубля declick_tail.

    Для A сохраняет начальный 1.0x якорь у стыка с aseg[i] (0 щелчков на входе);
    для B сохраняет конечный 1.0x якорь у стыка с aseg[i+1] (0 щелчков на выходе) и
    использует избыток источника (+headroom) после конца растягиваемого куска, чтобы atempo
    никогда не добивал конец нулевой тишиной.
    """
    src_start = max(0.0, float(src_start))
    src_act = max(0.01, float(src_act))
    out_len = max(0.01, float(out_len))
    src_end = src_start + src_act
    headroom_avail = max(0.0, (float(total_file_dur) - src_end)) if total_file_dur else 0.0
    r_nom = src_act / out_len

    # Почти 1.0x (разница < 1.2%): избегаем WSOLA atempo полностью
    if r_nom >= 0.988 and (headroom_avail >= max(0.0, out_len - src_act) or out_len <= src_act + 0.002):
        idx = len(inputs) // 6
        inputs += ["-ss", "%.6f" % src_start, "-t", "%.6f" % min(out_len, src_act + headroom_avail), "-i", src_path]
        parts.append(
            "[%d:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[%s]"
            % (idx, fmt, out_len, out_len, out_label)
        )
        return

    anchor = min(0.024, src_act * 0.14, out_len * 0.14)
    ov_anc = min(0.012, anchor * 0.50)

    if side == "a" and anchor >= 0.008 and ov_anc >= 0.003:
        body_in_start = src_start + anchor
        body_in_dur = max(0.02, src_act - anchor)
        body_out_dur = max(0.02, out_len - anchor)
        need_body = body_out_dur
        extra_hr = min(0.14, headroom_avail)
        # Запас по r (0.045s) + реальный headroom гарантируют длину atempo >= need_body без нулей apad
        r_body = max(0.25, min(0.995, body_in_dur / (body_out_dur + 0.045)))
        in_dur = body_in_dur + extra_hr
        anc_dur = anchor + ov_anc
        i_anc = len(inputs) // 6
        inputs += ["-ss", "%.6f" % src_start, "-t", "%.6f" % anc_dur, "-i", src_path]
        i_body = len(inputs) // 6
        inputs += ["-ss", "%.6f" % body_in_start, "-t", "%.6f" % in_dur, "-i", src_path]
        parts.append(
            "[%d:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[%s_anc]"
            % (i_anc, fmt, anc_dur, anc_dur, out_label)
        )
        parts.append(
            "[%d:a]%s,%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[%s_body]"
            % (i_body, fmt, _atempo_chain(r_body), need_body, need_body, out_label)
        )
        parts.append(
            "[%s_anc][%s_body]acrossfade=d=%.6f:c1=qsin:c2=qsin,atrim=0:%.6f,asetpts=PTS-STARTPTS[%s]"
            % (out_label, out_label, ov_anc, out_len, out_label)
        )
    elif side == "b" and anchor >= 0.008 and ov_anc >= 0.003:
        # Для B якорь [src_end - anchor - ov_anc .. src_end] встаёт в конец ровно на [out_len - anchor - ov_anc .. out_len]
        body_in_dur = max(0.02, src_act - anchor)
        body_out_dur = max(0.02, out_len - anchor)
        need_body = body_out_dur
        extra_hr = min(0.14, anchor + headroom_avail)
        r_body = max(0.25, min(0.995, body_in_dur / (body_out_dur + 0.045)))
        in_dur = body_in_dur + extra_hr
        anc_dur = anchor + ov_anc
        i_body = len(inputs) // 6
        inputs += ["-ss", "%.6f" % src_start, "-t", "%.6f" % in_dur, "-i", src_path]
        i_anc = len(inputs) // 6
        inputs += ["-ss", "%.6f" % max(0.0, src_end - anc_dur), "-t", "%.6f" % anc_dur, "-i", src_path]
        parts.append(
            "[%d:a]%s,%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[%s_body]"
            % (i_body, fmt, _atempo_chain(r_body), need_body, need_body, out_label)
        )
        parts.append(
            "[%d:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[%s_anc]"
            % (i_anc, fmt, anc_dur, anc_dur, out_label)
        )
        parts.append(
            "[%s_body][%s_anc]acrossfade=d=%.6f:c1=qsin:c2=qsin,atrim=0:%.6f,asetpts=PTS-STARTPTS[%s]"
            % (out_label, out_label, ov_anc, out_len, out_label)
        )
    else:
        r_eff = max(0.25, min(0.995, src_act / (out_len + 0.040)))
        extra_hr = min(0.14, headroom_avail)
        idx = len(inputs) // 6
        inputs += ["-ss", "%.6f" % src_start, "-t", "%.6f" % (src_act + extra_hr), "-i", src_path]
        parts.append(
            "[%d:a]%s,%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[%s]"
            % (idx, fmt, _atempo_chain(r_eff), out_len, out_len, out_label)
        )


def build_morph_stretch_audio(aud_a, seg_a_end, aud_b, seg_b_start, win_a, win_b, dur, out,
                              curve="hsin", ov_override=None):
    """Растягивает хвост A и голову B вперёд (мягкий atempo без обратного воспроизведения).

    Длина результата строго равна win_a + dur + win_b; начало и конец сфазированы
    с прилегающими сольными сегментами A и B через 1.0x-якоря (без нулевых провалов и эха).
    """
    if ov_override is not None and ov_override > 0:
        ov = min(float(ov_override), win_a + dur * 0.4, win_b + dur * 0.4)
    else:
        ov = min(MAX_AUDIO_OVERLAP_S, max(0.06, dur * 0.40), max(0.06, min(win_a, win_b) * 0.35))
    half_ext = (dur + ov) / 2.0
    out_a = win_a + half_ext
    out_b = win_b + half_ext
    dur_a_file = ffprobe(aud_a).get("duration") or seg_a_end
    dur_b_file = ffprobe(aud_b).get("duration") or (seg_b_start + win_b)
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    inputs, parts = [], []
    _append_anchored_stretch_side(
        inputs, parts, aud_a, max(seg_a_end - win_a, 0.0), win_a, out_a,
        "a", "sa", fmt, total_file_dur=dur_a_file,
    )
    _append_anchored_stretch_side(
        inputs, parts, aud_b, seg_b_start, win_b, out_b,
        "b", "sb", fmt, total_file_dur=dur_b_file,
    )
    parts.append(
        "[sa][sb]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
        % (ov, curve, curve, win_a + dur + win_b)
    )
    run(["ffmpeg", "-y", "-v", "error"] + inputs + [
        "-filter_complex", ";".join(parts), "-map", "[a]", "-c:a", "pcm_s16le", out
    ])
    return out


def build_exact_overlap_audio(aud_a, a_end, aud_b, b_start, ov, out, curve="tri"):
    """Честный audio crossfade (30-40 мс) на exact-стыке за счёт звука отброшенного дубля B.

    Хвост A [a_end - ov .. a_end] перекрёстно сводится с отброшенным дублем
    головы B [b_start - ov .. b_start]. Итоговая длина строго равна ov, рассинхрона нет.
    """
    c = curve if curve in AUDIO_CURVES else "tri"
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    run(["ffmpeg", "-y", "-v", "error",
         "-ss", "%.6f" % max(a_end - ov, 0.0), "-t", "%.6f" % ov, "-i", aud_a,
         "-ss", "%.6f" % max(b_start - ov, 0.0), "-t", "%.6f" % ov, "-i", aud_b,
         "-filter_complex",
         "[0:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[a0];"
         "[1:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[a1];"
         "[a0][a1]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
         % (fmt, ov, ov, fmt, ov, ov, ov, c, c, ov),
         "-map", "[a]", "-c:a", "pcm_s16le", out])
    return out


def build_compensated_crossfade_audio(aud_a, a_end, aud_b, b_start, dur_ov, out,
                                      curve="qsin", slack_b=0.0, avail_a=0.0, avail_b=0.0):
    """Перекрёстный audio acrossfade произвольной длины без рассинхрона.

    Если отброшенного дубля (slack_b) хватает на dur_ov, сводит напрямую; если не хватает —
    плавно компенсирует длину крайних окон через якорный atempo (вперёд), сохраняя точную сумму
    длин (win_a + win_b) равной видео-таймлайну. Возвращает (out, trim_a, trim_b, used_ov).
    """
    c = curve if curve in AUDIO_CURVES else "qsin"
    dur_ov = max(0.0, float(dur_ov))
    slack_b = max(0.0, float(slack_b))
    avail_a = max(0.0, float(avail_a))
    avail_b = max(0.0, float(avail_b))

    used_slack = min(slack_b, dur_ov, avail_a)
    if dur_ov <= 0.002:
        build_silence_audio(0.001, out)
        return out, 0.0, 0.0, 0.0

    if dur_ov - used_slack <= 0.002 and used_slack >= 0.005:
        build_exact_overlap_audio(aud_a, a_end, aud_b, b_start, used_slack, out, curve=c)
        return out, used_slack, 0.0, used_slack

    need = dur_ov - used_slack
    cap_a, cap_b, r_target, r_min, _ = _clip_audio_seam_budget(avail_a, avail_b, dur_zone=need)
    win_a = min(cap_a if cap_a > 0.05 else avail_a * 0.40, max(need * (r_target / max(1.0 - r_target, 0.05)), need * 1.5, 0.20))
    win_b = min(cap_b if cap_b > 0.05 else avail_b * 0.40, max(need * (r_target / max(1.0 - r_target, 0.05)), need * 1.5, 0.20))
    max_r_ratio = (1.0 - r_min) / max(r_min, 0.25)
    max_need = min(need, win_a * 2.0 * max_r_ratio, (used_slack + win_b) * 2.0 * max_r_ratio)
    if win_a < 0.025 or win_b < 0.025 or max_need < 0.005:
        if used_slack >= 0.008:
            build_exact_overlap_audio(aud_a, a_end, aud_b, b_start, used_slack, out, curve=c)
            return out, used_slack, 0.0, used_slack
        return None, 0.0, 0.0, 0.0

    need = max_need
    eff_ov = used_slack + need
    out_dur = win_a + win_b
    out_a = win_a + need * 0.5
    out_b = used_slack + win_b + need * 0.5
    dur_a_file = ffprobe(aud_a).get("duration") or a_end
    dur_b_file = ffprobe(aud_b).get("duration") or (b_start + win_b)
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    inputs, parts = [], []
    _append_anchored_stretch_side(
        inputs, parts, aud_a, max(a_end - win_a, 0.0), win_a, out_a,
        "a", "sa", fmt, total_file_dur=dur_a_file,
    )
    _append_anchored_stretch_side(
        inputs, parts, aud_b, max(b_start - used_slack, 0.0), used_slack + win_b, out_b,
        "b", "sb", fmt, total_file_dur=dur_b_file,
    )
    parts.append(
        "[sa][sb]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
        % (eff_ov, c, c, out_dur)
    )
    run(["ffmpeg", "-y", "-v", "error"] + inputs + [
        "-filter_complex", ";".join(parts), "-map", "[a]", "-c:a", "pcm_s16le", out
    ])
    return out, win_a, win_b, eff_ov


AUDIO_SILENCE_MODES = ("off", "bridge")


def detect_audio_edge_silence(wav_path, start_s, end_s, bin_ms=10):
    """Оценивает длительность тишины (в секундах) в начале и в конце участка WAV.

    Использует адаптивный порог относительно 75-го перцентиля активного RMS
    отрезка, чтобы ловить пустые и по-настоящему тихие кончики (<= ~20% p75 RMS),
    не захватывая активное затухание звука. Возвращает (lead_s, trail_s, active_p75).
    """
    import struct, wave
    span = max(0.0, float(end_s) - float(start_s))
    if span < 0.12 or not wav_path or not os.path.exists(wav_path):
        return 0.0, 0.0, 0.0
    try:
        with wave.open(wav_path, "rb") as w:
            sr = w.getframerate() or AUDIO_RATE
            ch = w.getnchannels() or 1
            n_total = w.getnframes()
            i0 = max(0, min(n_total, int(round(float(start_s) * sr))))
            i1 = max(i0, min(n_total, int(round(float(end_s) * sr))))
            cnt = i1 - i0
            if cnt <= 0:
                return 0.0, 0.0, 0.0
            w.setpos(i0)
            raw = w.readframes(cnt)
    except Exception:
        return 0.0, 0.0, 0.0
    if not raw:
        return 0.0, 0.0, 0.0
    vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
    step_frames = max(48, int(round(sr * (bin_ms / 1000.0))))
    step_vals = step_frames * ch
    n_bins = len(vals) // step_vals
    if n_bins < 4:
        return 0.0, 0.0, 0.0
    scale = 32768.0 * 32768.0 * step_vals
    bins = []
    for k in range(n_bins):
        seg = vals[k * step_vals:(k + 1) * step_vals]
        bins.append(math.sqrt(sum(v * v for v in seg) / scale))
    active = sorted(v for v in bins if v > 0.002)
    if not active:
        return 0.0, 0.0, 0.0
    p75 = active[min(len(active) - 1, int(0.75 * (len(active) - 1)))]
    # Ловим как мёртвую цифровую тишину, так и по-настоящему тихие хвосты (<= ~20% p75 RMS)
    thr = max(0.004, min(0.060, p75 * 0.20))
    bin_s = step_frames / float(sr)
    min_active_bins = max(2, int(round(0.25 / bin_s)))
    min_run = max(2, int(round(0.04 / bin_s))) if n_bins >= 25 else 2

    # Требуем 2-3 подряд активных бина, чтобы единичный щелчок в тишине не сорвал срезку хвоста
    lead_bins = 0
    limit_lead = max(0, n_bins - min_active_bins)
    while lead_bins < limit_lead:
        run_end = min(n_bins, lead_bins + min_run)
        if run_end > lead_bins and all(bins[k] >= thr for k in range(lead_bins, run_end)):
            break
        lead_bins += 1

    trail_bins = 0
    limit_trail = max(0, n_bins - lead_bins - min_active_bins)
    while trail_bins < limit_trail:
        idx = n_bins - 1 - trail_bins
        run_start = max(0, idx - min_run + 1)
        if all(bins[k] >= thr for k in range(run_start, idx + 1)):
            break
        trail_bins += 1

    return lead_bins * bin_s, trail_bins * bin_s, p75


def build_silence_bridge_audio(aud_a, a_end, aud_b, b_start, dur_zone, out,
                               curve="qsin", trail_a=0.0, head_b=0.0,
                               avail_a=0.0, avail_b=0.0, desired_ov=None):
    """Подтягивает звук через пустые и затухающие аудио-паузы на стыке БЕЗ срезки кадров видео.

    Вырезает обнаруженную тишину/тихий хвост в конце A и/или начале B и бережно
    компенсирует окно примыкания через якорный WSOLA atempo с сохранением длины
    win_a + dur_zone + win_b (без низкочастотного гула, нулевых провалов и эха).
    Возвращает (out, win_a, win_b, trim_a, trim_b) или (None, 0, 0, 0, 0).
    """
    c = curve if curve in AUDIO_CURVES else "qsin"
    dur_zone = max(0.0, float(dur_zone))
    trail_a = max(0.0, float(trail_a))
    head_b = max(0.0, float(head_b))
    avail_a = max(0.0, float(avail_a))
    avail_b = max(0.0, float(avail_b))

    if (trail_a + head_b < 0.020) or avail_a < 0.50 or avail_b < 0.50:
        return None, 0.0, 0.0, 0.0, 0.0

    def _bridge_side_limits(avail, gap):
        if avail >= 7.0:
            # Для длинных/10с роликов ограничиваем окно <= 2.2с и r >= 0.78, чтобы избежать гула и WSOLA-эха
            cap = min(avail * 0.26, 2.20, max(0.45, avail - 0.50))
            r_tgt, r_lo = 0.87, 0.78
        elif avail >= 3.5:
            frac = 0.44 if gap > avail * 0.28 else 0.34
            cap = min(avail * frac, 1.80, max(0.45, avail - 0.35))
            r_tgt, r_lo = 0.83, 0.72
        else:
            cap = min(avail * 0.82, max(0.40, avail - 0.22))
            r_tgt = 0.75
            r_lo = 0.46 if gap > avail * 0.25 else 0.60
        return cap, r_tgt, r_lo

    max_win_a, rt_a, rmin_a = _bridge_side_limits(avail_a, trail_a)
    max_win_b, rt_b, rmin_b = _bridge_side_limits(avail_b, head_b)

    if desired_ov is not None and desired_ov > 0:
        ov_est = max(0.05, min(0.65, float(desired_ov)))
    else:
        ov_est = max(0.05, min(0.40, 0.05 + 0.22 * (trail_a + head_b) + 0.25 * dur_zone))
    half_ext_est = (dur_zone + ov_est) * 0.5
    win_a = min(max_win_a, max(0.36, trail_a + max(0.32, (trail_a + half_ext_est) * (rt_a / max(1.0 - rt_a, 0.1)))))
    win_b = min(max_win_b, max(0.36, head_b + max(0.32, (head_b + half_ext_est) * (rt_b / max(1.0 - rt_b, 0.1)))))
    if win_a < 0.32 or win_b < 0.32:
        return None, 0.0, 0.0, 0.0, 0.0

    ov = min(ov_est, min(win_a, win_b) * 0.55)
    half_ext = (dur_zone + ov) * 0.5
    out_a = win_a + half_ext
    out_b = win_b + half_ext
    ov = min(ov, min(out_a, out_b) * 0.85)
    max_trim_a = max(0.0, min(2.40, win_a - max(0.22, rmin_a * (out_a + 0.025))))
    max_trim_b = max(0.0, min(2.40, win_b - max(0.22, rmin_b * (out_b + 0.025))))

    trim_a = min(trail_a, max_trim_a)
    trim_b = min(head_b, max_trim_b)
    if trim_a + trim_b < 0.018:
        return None, 0.0, 0.0, 0.0, 0.0

    act_a = max(0.18, win_a - trim_a)
    act_b = max(0.18, win_b - trim_b)
    out_dur = win_a + dur_zone + win_b

    dur_a_file = ffprobe(aud_a).get("duration") or a_end
    dur_b_file = ffprobe(aud_b).get("duration") or (b_start + win_b)
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    inputs, parts = [], []
    _append_anchored_stretch_side(
        inputs, parts, aud_a, max(a_end - win_a, 0.0), act_a, out_a,
        "a", "sa", fmt, total_file_dur=dur_a_file,
    )
    _append_anchored_stretch_side(
        inputs, parts, aud_b, b_start + trim_b, act_b, out_b,
        "b", "sb", fmt, total_file_dur=dur_b_file,
    )
    parts.append(
        "[sa][sb]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
        % (ov, c, c, out_dur)
    )
    run(["ffmpeg", "-y", "-v", "error"] + inputs + [
        "-filter_complex", ";".join(parts), "-map", "[a]", "-c:a", "pcm_s16le", out
    ])
    return out, win_a, win_b, trim_a, trim_b


def parse_audio_overrides(spec):
    """Разбирает строку --audio-override, напр.: '1:crossfade@250ms:exp,2:dip@120ms:tri,3:cut'."""
    out = {}
    if not spec:
        return out
    for raw in str(spec).split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise SystemExit(_msg(
                "Invalid --audio-override token '%s' (expected N:mode[@ms][:curve])" % tok,
                "Некорректный формат --audio-override '%s' (нужно N:режим[@мс][:кривая])" % tok,
            ))
        idx_s, rest = tok.split(":", 1)
        try:
            idx = int(idx_s.strip()) - 1
            if idx < 0:
                raise ValueError
        except ValueError:
            raise SystemExit(_msg(
                "Invalid seam index in --audio-override: '%s'" % idx_s,
                "Некорректный номер стыка в --audio-override: '%s'" % idx_s,
            ))
        parts = [p.strip().lower() for p in rest.split(":") if p.strip()]
        if not parts:
            raise SystemExit(_msg(
                "Missing audio mode in --audio-override token '%s'" % tok,
                "Не указан режим звука в --audio-override '%s'" % tok,
            ))
        head = parts[0]
        curve = parts[1] if len(parts) > 1 else None
        if curve is not None and curve not in AUDIO_CURVES:
            raise SystemExit(_msg(
                "Unknown audio curve '%s' (allowed: %s)" % (curve, ", ".join(AUDIO_CURVES)),
                "Неизвестная кривая звука '%s' (допустимы: %s)" % (curve, ", ".join(AUDIO_CURVES)),
            ))
        ms_val = None
        if "@" in head:
            m_name, ms_txt = head.split("@", 1)
            ms_txt = ms_txt.strip().rstrip("ms").strip()
            try:
                ms_val = max(0, int(round(float(ms_txt))))
            except ValueError:
                raise SystemExit(_msg(
                    "Invalid duration in --audio-override '%s'" % tok,
                    "Некорректная длина (мс) в --audio-override '%s'" % tok,
                ))
        else:
            m_name = head
        if m_name in ("none", "hard_cut", "silence"):
            m_name = "cut"
        if m_name not in ("auto", "crossfade", "dip", "cut", "morph_stretch", "morph_ambient"):
            raise SystemExit(_msg(
                "Unknown audio mode '%s' in --audio-override" % m_name,
                "Неизвестный режим звука '%s' в --audio-override" % m_name,
            ))
        out[idx] = {"mode": m_name, "ms": ms_val, "curve": curve}
    return out


def _audio_override_token(seam, idx_zero):
    mode = seam.get("audio_mode")
    ms = seam.get("audio_ms")
    curve = seam.get("audio_curve")
    if not mode or (mode == "auto" and ms is None and not curve):
        return None
    tok = "%d:%s" % (idx_zero + 1, mode)
    if ms is not None and mode in ("crossfade", "dip", "auto"):
        tok += "@%dms" % int(round(ms))
    if curve and mode != "cut":
        tok += ":%s" % curve
    return tok


def dip_segments(start, end, fade_in_len, fade_out_len):
    """Делит отрезок звука на куски: затухание в начале, середина, затухание в конце.

    Куски не накладываются - в отличие от acrossfade, длина звука не меняется,
    поэтому звук и картинка остаются синхронными."""
    length = max(end - start, 0.0)
    if length <= 0:
        return []
    if fade_in_len + fade_out_len >= length:
        # отрезок короче двух затуханий - гасим его целиком
        half = length / 2.0
        return [(start, length, half, half)]
    parts = []
    if fade_in_len > 0:
        parts.append((start, fade_in_len, fade_in_len, 0.0))
    middle = length - fade_in_len - fade_out_len
    if middle > 0:
        parts.append((start + fade_in_len, middle, 0.0, 0.0))
    if fade_out_len > 0:
        parts.append((end - fade_out_len, fade_out_len, 0.0, fade_out_len))
    return parts


def build_dip_audio(auds, spans, dip, tmp):
    """Звуковая дорожка с "провальным" кросс-фейдом на стыках.

    На стыке последние dip мс предыдущего ролика затухают, первые dip мс следующего
    - нарастают. Куски не накладываются, поэтому общая длина звука равна длине
    видео и рассинхрон не накапливается (в отличие от наложения через acrossfade)."""
    parts = []
    n = len(auds)
    for i in range(n):
        start, end = spans[i]
        length = max(end - start, 0.0)
        fade_in = min(dip, length / 2.0) if i > 0 else 0.0
        fade_out = min(dip, length / 2.0) if i < n - 1 else 0.0
        for k, (ps, pd, fi, fo) in enumerate(dip_segments(start, end, fade_in, fade_out)):
            out_path = os.path.join(tmp, "dip_%02d_%d.wav" % (i, k))
            fade_audio(auds[i], out_path, ps, pd, fi, fo)
            parts.append(out_path)
    return parts


def concat_files(paths, out, kind="video"):
    """Склейка через filter concat: кадры идут строго по порядку, без потерь на стыках."""
    n = len(paths)
    inputs = []
    for p in paths:
        inputs += ["-i", p]
    if kind == "video":
        chain = "".join("[%d:v]" % i for i in range(n))
        graph = "%sconcat=n=%d:v=1:a=0[vout]" % (chain, n)
        cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + ["-filter_complex", graph,
               "-map", "[vout]", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", out]
    else:
        chain = "".join("[%d:a]" % i for i in range(n))
        graph = "%sconcat=n=%d:v=0:a=1[aout]" % (chain, n)
        cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + ["-filter_complex", graph,
               "-map", "[aout]", "-c:a", "pcm_s16le", out]
    run(cmd)
    return out


def mux(video, audio, out):
    """Склейка видео и звука. Длительность задаёт видео: звук добивается тишиной (apad),
    чтобы -shortest не срезал последний кадр."""
    dur = ffprobe(video)["duration"]
    run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", audio,
         "-map", "0:v:0", "-map", "1:a:0", "-af", "apad", "-t", "%.6f" % dur,
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out])
    return out


def export_audio_only(wav_path, out_path):
    """Экспортирует готовую WAV-дорожку (48 кГц стерео) в выбранный аудиоформат без видеопотока."""
    ensure_parent_dir(out_path)
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".wav":
        if os.path.abspath(wav_path) != os.path.abspath(out_path):
            shutil.copyfile(wav_path, out_path)
        return out_path
    if ext in (".m4a", ".mp4", ".mov"):
        codec_args = ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    elif ext == ".aac":
        codec_args = ["-c:a", "aac", "-b:a", "192k"]
    elif ext == ".mp3":
        codec_args = ["-c:a", "libmp3lame", "-b:a", "192k"]
    elif ext == ".flac":
        codec_args = ["-c:a", "flac"]
    elif ext == ".ogg":
        codec_args = ["-c:a", "libvorbis", "-q:a", "6"]
    elif ext == ".opus":
        codec_args = ["-c:a", "libopus", "-b:a", "160k"]
    elif ext in (".aiff", ".aif"):
        codec_args = ["-c:a", "pcm_s16be"]
    else:
        codec_args = ["-c:a", "aac", "-b:a", "192k"]
    run(["ffmpeg", "-y", "-v", "error", "-i", wav_path, "-vn"] + codec_args + [out_path])
    return out_path


# --------------------------------------------------------------------------- ComfyUI (RIFE-зоны)
class ComfyUIError(RuntimeError):
    """Ошибка работы с сервером или графом ComfyUI (хранит этап и шаг сбоя)."""
    def __init__(self, message, reason="error", stage=None, step_info=None,
                 node_id=None, node_type=None, detail=None):
        super().__init__(message)
        self.reason = reason
        self.stage = stage
        self.step_info = step_info
        self.node_id = node_id
        self.node_type = node_type
        self.detail = detail


def comfy_post_json(url, path, payload, timeout=30):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")
            parsed = json.loads(body)
            if isinstance(parsed, dict) and ("error" in parsed or "node_errors" in parsed):
                return parsed
        except Exception:
            pass
        raise ComfyUIError(
            _msg("ComfyUI HTTP %d on %s: %s" % (exc.code, path, body[:300]),
                 "ComfyUI вернул HTTP %d на %s: %s" % (exc.code, path, body[:300])),
            reason="http_error",
            detail=body[:300] or str(exc),
        ) from exc


def comfy_get_json(url, path, timeout=30):
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def comfy_get_bytes(url, path, timeout=120):
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as resp:
        return resp.read()


_ACTIVE_COMFY_LOCK = threading.Lock()
_ACTIVE_COMFY_JOB = {"url": None, "pids": []}


def _set_active_comfy_job(comfy_url, pids=None):
    with _ACTIVE_COMFY_LOCK:
        if not comfy_url:
            _ACTIVE_COMFY_JOB["url"] = None
            _ACTIVE_COMFY_JOB["pids"] = []
            return
        _ACTIVE_COMFY_JOB["url"] = str(comfy_url).rstrip("/")
        clean = []
        for p in (pids or []):
            if p and str(p) not in clean:
                clean.append(str(p))
        _ACTIVE_COMFY_JOB["pids"] = clean


def _get_active_comfy_job():
    with _ACTIVE_COMFY_LOCK:
        return _ACTIVE_COMFY_JOB["url"], list(_ACTIVE_COMFY_JOB["pids"])


def comfy_post_ok(url, path, payload=None, timeout=2.5):
    """POST JSON в ComfyUI; корректно переносит пустой ответ HTTP 200 (как /interrupt и /queue)."""
    data = b"" if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def comfy_cancel_job(comfy_url=None, pids=None, timeout=2.5, announce=False):
    """Досрочно останавливает активную/очередную задачу на сервере ComfyUI (/queue delete + /interrupt)."""
    cur_url, cur_pids = _get_active_comfy_job()
    url = str(comfy_url).rstrip("/") if comfy_url else cur_url
    if not url:
        return False
    pid_list = []
    for p in (pids if pids is not None else cur_pids):
        if p and str(p) not in pid_list:
            pid_list.append(str(p))

    if announce:
        print(_msg(
            "\n  Interrupted (Ctrl+C): cancelling ComfyUI job...",
            "\n  Прервано (Ctrl+C): останавливаю задачу на сервере ComfyUI...",
        ), flush=True)

    sent = False
    if pid_list:
        try:
            comfy_post_ok(url, "/queue", {"delete": pid_list}, timeout=timeout)
            sent = True
        except Exception:
            pass
    try:
        comfy_post_ok(url, "/interrupt", {}, timeout=timeout)
        sent = True
    except Exception:
        pass
    _set_active_comfy_job(None)
    return sent


def is_cuda_oom_error(exc):
    """Определяет ошибку нехватки видеопамяти (CUDA / Torch out-of-memory)."""
    msg = str(exc or "").lower()
    return (
        "out of memory" in msg
        or "allocation on device" in msg
        or "cuda out of memory" in msg
        or "outofmemoryerror" in msg
        or "oom" == getattr(exc, "reason", None)
    )


def comfy_free_memory(comfy_url, unload_models=True, free_memory=True, timeout=8.0):
    """Просит ComfyUI выгрузить модели и очистить кэш CUDA VRAM (POST /free)."""
    if not comfy_url:
        return False
    try:
        comfy_post_ok(
            comfy_url,
            "/free",
            {"unload_models": bool(unload_models), "free_memory": bool(free_memory)},
            timeout=timeout,
        )
        return True
    except Exception:
        return False


def comfy_get_vram_info(comfy_url, timeout=4.0):
    """Возвращает {name, total_bytes, free_bytes, total_gb, free_gb} с GPU ComfyUI или None."""
    if not comfy_url:
        return None
    try:
        stats = comfy_get_json(comfy_url, "/system_stats", timeout=timeout)
    except Exception:
        return None
    if not isinstance(stats, dict):
        return None
    devs = stats.get("devices")
    if not isinstance(devs, list) or not devs:
        return None
    picked = None
    for d in devs:
        if not isinstance(d, dict):
            continue
        dtype = str(d.get("type") or "").lower()
        dname = str(d.get("name") or "").lower()
        if "cuda" in dtype or "cuda" in dname or "rtx" in dname or "gtx" in dname or "gpu" in dname:
            picked = d
            break
    if picked is None:
        picked = devs[0] if isinstance(devs[0], dict) else None
    if not picked:
        return None
    vt = picked.get("vram_total") or picked.get("torch_vram_total") or 0
    vf = picked.get("vram_free")
    if vf is None:
        vf = picked.get("torch_vram_free") or 0
    try:
        vt = int(vt)
        vf = int(vf)
    except (TypeError, ValueError):
        return None
    if vt <= 0:
        return None
    gib = float(1024 ** 3)
    return {
        "name": str(picked.get("name") or "GPU"),
        "total_bytes": vt,
        "free_bytes": max(0, vf),
        "total_gb": round(vt / gib, 2),
        "free_gb": round(max(0, vf) / gib, 2),
    }


def _scale_dims_to_max_side(w, h, max_side):
    """Пропорционально уменьшает (w, h) до max_side (кратно 2)."""
    w = int(w or 0)
    h = int(h or 0)
    if w <= 0 or h <= 0 or max(w, h) <= int(max_side):
        return w, h
    scale = float(max_side) / float(max(w, h))
    nw = max(16, (int(round(w * scale)) // 2) * 2)
    nh = max(16, (int(round(h * scale)) // 2) * 2)
    return nw, nh


def _patch_vfi_low_vram(prompt, mode="tight"):
    """Настраивает параметры VFI-нод (FILM / RIFE) под экономию VRAM."""
    changed = False
    for _nid, spec in prompt.items():
        if not isinstance(spec, dict):
            continue
        ct = spec.get("class_type")
        ins = spec.setdefault("inputs", {})
        if ct == "FILM VFI":
            cur_cc = ins.get("clear_cache_after_n_frames", 10)
            target_cc = 1 if mode == "oom_retry" else min(int(cur_cc or 10), 2)
            if cur_cc != target_cc:
                ins["clear_cache_after_n_frames"] = target_cc
                changed = True
        elif ct == "RIFE VFI":
            cur_cc = ins.get("clear_cache_after_n_frames", 10)
            target_cc = 1 if mode == "oom_retry" else min(int(cur_cc or 10), 2)
            if cur_cc != target_cc:
                ins["clear_cache_after_n_frames"] = target_cc
                changed = True
            if ins.get("batch_size", 1) != 1:
                ins["batch_size"] = 1
                changed = True
            if mode == "oom_retry":
                if ins.get("dtype") != "float16":
                    ins["dtype"] = "float16"
                    changed = True
                if float(ins.get("scale_factor", 1.0) or 1.0) > 0.5:
                    ins["scale_factor"] = 0.5
                    changed = True
                if ins.get("ensemble"):
                    ins["ensemble"] = False
                    changed = True
    return changed


def comfy_upload_file(url, local_path, remote_name=None, timeout=120):
    """Загружает файл в ComfyUI через HTTP POST /upload/image (если --comfy-input не задан)."""
    fname = remote_name or os.path.basename(local_path)
    boundary = "----videojoin_" + uuid.uuid4().hex
    with open(local_path, "rb") as f:
        payload = f.read()
    parts = [
        ("--%s\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n" % boundary).encode("utf-8"),
        ("--%s\r\nContent-Disposition: form-data; name=\"image\"; filename=\"%s\"\r\n"
         "Content-Type: video/mp4\r\n\r\n" % (boundary, fname)).encode("utf-8"),
        payload,
        ("\r\n--%s--\r\n" % boundary).encode("utf-8"),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        url.rstrip("/") + "/upload/image",
        data=body,
        headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        return res.get("name") or fname
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        raise ComfyUIError(
            _msg(
                "ComfyUI unreachable while uploading %s (%s)" % (fname, exc),
                "ComfyUI недоступен при загрузке %s (%s)" % (fname, exc),
            ),
            reason="server_down",
            detail=str(exc),
        ) from exc


def comfy_stage_input(local_path, remote_name, comfy_input=None, comfy_url=None):
    """Кладёт входной клип в ComfyUI/input или загружает по HTTP. Возвращает (имя_в_Comfy, локальный_путь_или_None)."""
    if comfy_input and os.path.isdir(comfy_input):
        dst = os.path.join(comfy_input, remote_name)
        shutil.copy2(local_path, dst)
        return remote_name, dst
    if comfy_url:
        uploaded = comfy_upload_file(comfy_url, local_path, remote_name=remote_name)
        return uploaded, None
    raise RuntimeError(_msg(
        "Neither --comfy-input nor --comfy-url is configured for staging ComfyUI inputs.",
        "Не задан ни --comfy-input, ни --comfy-url для передачи файлов в ComfyUI.",
    ))


def _comfy_prompt_order(prompt):
    """Топологический порядок узлов API-воркфлоу: {node_id: (step_1_based, total, class_type, title)}."""
    if not isinstance(prompt, dict):
        return {}
    def _nkey(k):
        s = str(k)
        return (0, int(s), s) if s.isdigit() else (1, 0, s)

    ordered = []
    visited = set()
    visiting = set()

    def _collect_deps(obj):
        deps = []
        if isinstance(obj, list) and len(obj) == 2 and not isinstance(obj[0], (list, dict)):
            dep_id = str(obj[0])
            if dep_id in prompt:
                deps.append(dep_id)
        elif isinstance(obj, dict):
            for v in obj.values():
                deps.extend(_collect_deps(v))
        elif isinstance(obj, list):
            for v in obj:
                deps.extend(_collect_deps(v))
        return deps

    def _visit(nid):
        sid = str(nid)
        if sid in visited or sid in visiting:
            return
        visiting.add(sid)
        spec = prompt.get(sid) or prompt.get(nid) or {}
        for dep in _collect_deps(spec.get("inputs") or {}):
            _visit(dep)
        visiting.discard(sid)
        visited.add(sid)
        ordered.append(sid)

    for k in sorted(prompt.keys(), key=_nkey):
        _visit(k)

    total = len(ordered)
    out = {}
    for idx, sid in enumerate(ordered, 1):
        spec = prompt.get(sid) or {}
        cls_t = str(spec.get("class_type") or "node")
        meta = spec.get("_meta") or {}
        title = str(meta.get("title") or cls_t)
        out[sid] = (idx, total, cls_t, title)
    return out


def _format_comfy_step_desc(order_map, node_id=None, node_type=None, progress=None,
                            queue_state=None, queue_pos=0, completed_nodes=None):
    """Человекочитаемое описание текущего или последнего шага выполнения в ComfyUI."""
    nid_s = str(node_id) if node_id is not None else None
    if nid_s and order_map and nid_s in order_map:
        step_idx, total, cls_t, _title = order_map[nid_s]
        nt = node_type or cls_t
        desc = _msg(
            "step %d/%d: node #%s (%s)" % (step_idx, total, nid_s, nt),
            "шаг %d/%d: узел #%s (%s)" % (step_idx, total, nid_s, nt),
        )
        if progress and len(progress) == 2 and progress[1]:
            desc += " [%s/%s]" % (progress[0], progress[1])
        return desc
    if node_type:
        desc = _msg(
            "node %s%s" % ("#%s " % nid_s if nid_s else "", node_type),
            "узел %s%s" % ("#%s " % nid_s if nid_s else "", node_type),
        )
        if progress and len(progress) == 2 and progress[1]:
            desc += " [%s/%s]" % (progress[0], progress[1])
        return desc
    if completed_nodes:
        last_nid, last_nt = completed_nodes[-1]
        if order_map and str(last_nid) in order_map:
            step_idx, total, cls_t, _ = order_map[str(last_nid)]
            return _msg(
                "after step %d/%d: node #%s (%s)" % (step_idx, total, last_nid, last_nt or cls_t),
                "после шага %d/%d: узел #%s (%s)" % (step_idx, total, last_nid, last_nt or cls_t),
            )
        return _msg(
            "after node #%s (%s)" % (last_nid, last_nt),
            "после узла #%s (%s)" % (last_nid, last_nt),
        )
    if queue_state == "running":
        return _msg("executing in ComfyUI (queue running)", "выполняется в ComfyUI (в работе)")
    if queue_state == "pending":
        return _msg("waiting in queue (#%d)" % queue_pos, "в очереди (#%d)" % queue_pos)
    return _msg("before execution started", "до начала выполнения")


def _format_comfy_prompt_error(res, order_map=None):
    """Разбирает ответ /prompt с ошибкой валидации или отклонения графа по узлам."""
    err = (res or {}).get("error") or {}
    base_msg = err.get("message") or ""
    node_errors = (res or {}).get("node_errors") or {}
    parts = []
    if isinstance(node_errors, dict):
        for nid, nerr in node_errors.items():
            step_lbl = _format_comfy_step_desc(
                order_map, node_id=str(nid),
                node_type=(nerr.get("class_type") if isinstance(nerr, dict) else None),
            )
            msgs = []
            if isinstance(nerr, dict):
                for e in nerr.get("errors") or []:
                    if isinstance(e, dict):
                        msgs.append(e.get("details") or e.get("message") or str(e))
                    else:
                        msgs.append(str(e))
            parts.append("%s: %s" % (step_lbl, "; ".join(msgs) if msgs else str(nerr)))
    if parts:
        return ("%s (%s)" % (base_msg, "; ".join(parts))) if base_msg else "; ".join(parts)
    if base_msg:
        details = err.get("details")
        return ("%s (%s)" % (base_msg, details)) if details else str(base_msg)
    return json.dumps(res, ensure_ascii=False)[:500]


def _parse_comfy_history_error(entry, order_map=None):
    """Извлекает структурированную ошибку и шаг сбоя из /history/{pid}."""
    status = (entry or {}).get("status") or {}
    if status.get("status_str") != "error":
        return None
    parts = []
    first_nid = None
    first_nt = None
    for msg in status.get("messages") or []:
        if isinstance(msg, (list, tuple)) and len(msg) > 1 and isinstance(msg[1], dict):
            info = msg[1]
            text = info.get("exception_message") or info.get("exception_type") or ""
            ex_type = info.get("exception_type") or ""
            if ex_type and text and not str(text).startswith(str(ex_type)):
                text = "%s: %s" % (ex_type, text)
            nid = info.get("node_id")
            nt = info.get("node_type") or ""
            if nid is not None and order_map and str(nid) in order_map:
                step_lbl = _format_comfy_step_desc(order_map, node_id=str(nid), node_type=nt or None)
            elif nt or nid is not None:
                step_lbl = _format_comfy_step_desc(order_map, node_id=nid, node_type=nt or None)
            else:
                step_lbl = ""
            if first_nid is None and nid is not None:
                first_nid = str(nid)
            if not first_nt and nt:
                first_nt = nt
            if step_lbl and text:
                parts.append("%s — %s" % (step_lbl, str(text).strip()))
            elif text:
                parts.append(str(text).strip())
    if not parts:
        parts.append(json.dumps(status, ensure_ascii=False)[:300])
    return {
        "message": "; ".join(parts),
        "node_id": first_nid,
        "node_type": first_nt,
    }


def comfy_history_error(entry, prompt=None):
    """Текст ошибки выполнения из записи истории ComfyUI (None - если всё в порядке)."""
    order_map = _comfy_prompt_order(prompt) if prompt else None
    parsed = _parse_comfy_history_error(entry, order_map=order_map)
    return parsed["message"] if parsed else None


def comfy_server_alive(comfy_url, timeout=4.0):
    """Проверяет, жив ли процесс/HTTP-сервер ComfyUI (/system_stats или /queue)."""
    base = comfy_url.rstrip("/")
    for ep in ("/system_stats", "/queue"):
        try:
            with urllib.request.urlopen(base + ep, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
                data = json.loads(raw) if raw.strip() else {}
                return True, data if isinstance(data, dict) else {}
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and ep == "/system_stats":
                continue
            return False, "HTTP %d" % exc.code
        except Exception as exc:
            return False, str(exc)
    return False, "unreachable"


def comfy_poll_queue_status(comfy_url, pid, timeout=5.0):
    """Проверяет состояние задачи pid в /queue: running / pending / absent / unknown."""
    q = comfy_get_json(comfy_url, "/queue", timeout=timeout)
    if not isinstance(q, dict) or ("queue_running" not in q and "queue_pending" not in q):
        return "unknown", 0, 0, 0
    running = q.get("queue_running") or []
    pending = q.get("queue_pending") or []
    pid_s = str(pid)
    for item in running:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == pid_s:
            return "running", 0, len(running), len(pending)
    for idx, item in enumerate(pending, 1):
        if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[1]) == pid_s:
            return "pending", idx, len(running), len(pending)
    return "absent", 0, len(running), len(pending)


def _has_batch_manager(prompt):
    return isinstance(prompt, dict) and any(
        (spec or {}).get("class_type") == "VHS_BatchManager"
        for spec in prompt.values()
    )


def _prompt_load_videos(prompt):
    if not isinstance(prompt, dict):
        return ()
    vids = []
    for k in sorted(prompt.keys(), key=str):
        spec = prompt.get(k) or {}
        if spec.get("class_type") == "VHS_LoadVideo":
            v = (spec.get("inputs") or {}).get("video")
            if v:
                vids.append(str(v))
    return tuple(vids)


def _queue_or_history_item_matches(item_tuple, client_id, ref_videos):
    if not isinstance(item_tuple, (list, tuple)) or len(item_tuple) < 3:
        return False
    extra = item_tuple[3] if len(item_tuple) >= 4 and isinstance(item_tuple[3], dict) else {}
    if extra.get("client_id") == client_id:
        return True
    item_prompt = item_tuple[2] if isinstance(item_tuple[2], dict) else {}
    if ref_videos and _has_batch_manager(item_prompt) and _prompt_load_videos(item_prompt) == ref_videos:
        return True
    return False


def _find_next_batch_pid(comfy_url, client_id, ref_videos, done_pids, tracker):
    """Ищет следующий prompt_id от VHS_BatchManager через WebSocket, /queue и недавний /history."""
    for spid in tracker.get_seen_pids():
        if spid not in done_pids:
            return spid
    try:
        q = comfy_get_json(comfy_url, "/queue", timeout=5.0)
        if isinstance(q, dict):
            for item in (q.get("queue_running") or []) + (q.get("queue_pending") or []):
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    cpid = str(item[1])
                    if cpid not in done_pids and _queue_or_history_item_matches(item, client_id, ref_videos):
                        return cpid
    except Exception:
        pass
    for ep in ("/history?max_items=25", "/history"):
        try:
            hist_all = comfy_get_json(comfy_url, ep, timeout=5.0)
        except Exception:
            hist_all = None
        if isinstance(hist_all, dict) and hist_all:
            for hpid, hentry in hist_all.items():
                spid = str(hpid)
                if spid in done_pids or not isinstance(hentry, dict):
                    continue
                if _queue_or_history_item_matches(hentry.get("prompt"), client_id, ref_videos):
                    return spid
            break
    return None


class _ComfyWsTracker:
    """Лёгкий stdlib WebSocket-трекер (/ws?clientId=...) для отслеживания узла и шага в реальном времени."""

    def __init__(self, comfy_url, client_id, order_map, batch_mode=False):
        self.comfy_url = comfy_url
        self.client_id = client_id
        self.order_map = order_map or {}
        self.batch_mode = bool(batch_mode)
        self.supported = False
        self.connected = False
        self.ws_drop_error = None
        self._prompt_id = None
        self._seen_pids = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock = None
        self._buf = bytearray()
        self._thread = None
        self._state = "queued"
        self._current_node_id = None
        self._node_start_t = None
        self._progress = None
        self._completed_nodes = []
        self._cached_nodes = set()
        self._error_info = None
        self._early_events = []

    def connect(self, timeout=1.5):
        """Пробует выполнить WebSocket handshake синхронно до POST /prompt."""
        u = urllib.parse.urlparse(self.comfy_url)
        host = u.hostname or "127.0.0.1"
        is_tls = (u.scheme == "https")
        port = u.port or (443 if is_tls else 80)
        base_path = u.path.rstrip("/")
        ws_path = "%s/ws?clientId=%s" % (base_path, urllib.parse.quote(self.client_id))
        host_hdr = "%s:%d" % (host, port) if u.port else host

        sock = None
        try:
            sock = socket.create_connection((host, port), timeout=timeout)
            if is_tls:
                ctx = ssl.create_default_context()
                sock = ctx.wrap_socket(sock, server_hostname=host)
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                "GET %s HTTP/1.1\r\n"
                "Host: %s\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Sec-WebSocket-Key: %s\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ) % (ws_path, host_hdr, key)
            sock.sendall(req.encode("ascii"))
            raw = b""
            while b"\r\n\r\n" not in raw and len(raw) < 16384:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                raw += chunk
            head, sep, rest = raw.partition(b"\r\n\r\n")
            if not sep:
                sock.close()
                return False
            first_line = head.split(b"\r\n", 1)[0].decode("latin1", "replace")
            if " 101 " not in first_line:
                sock.close()
                return False
            sock.settimeout(0.8)
            self._sock = sock
            self._buf.extend(rest)
            self.supported = True
            self.connected = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            return True
        except Exception:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
            return False

    def set_prompt_id(self, pid):
        with self._lock:
            spid = str(pid)
            self._prompt_id = spid
            if spid not in self._seen_pids:
                self._seen_pids.append(spid)
            early = list(self._early_events)
            self._early_events.clear()
        for ev_type, data in early:
            self._apply_event(ev_type, data)

    def get_seen_pids(self):
        with self._lock:
            return list(self._seen_pids)

    def clear_drop_error(self):
        with self._lock:
            self.ws_drop_error = None

    def snapshot(self):
        with self._lock:
            return {
                "supported": self.supported,
                "connected": self.connected,
                "state": self._state,
                "current_node_id": self._current_node_id,
                "node_start_t": self._node_start_t,
                "progress": self._progress,
                "completed_nodes": list(self._completed_nodes),
                "error_info": dict(self._error_info) if self._error_info else None,
                "ws_drop_error": self.ws_drop_error,
            }

    def stop(self):
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _recv_exact(self, n):
        while len(self._buf) < n:
            if self._stop.is_set():
                raise EOFError("stopped")
            try:
                chunk = self._sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                raise EOFError("WebSocket EOF")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_pong(self, payload):
        mask = os.urandom(4)
        plen = len(payload)
        hdr = bytearray([0x8A])
        if plen < 126:
            hdr.append(0x80 | plen)
        elif plen < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", plen))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", plen))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(hdr) + masked)

    def _read_message(self):
        msg_chunks = []
        msg_opcode = None
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            plen = b2 & 0x7F
            if plen == 126:
                (plen,) = struct.unpack("!H", self._recv_exact(2))
            elif plen == 127:
                (plen,) = struct.unpack("!Q", self._recv_exact(8))
            mask_key = self._recv_exact(4) if masked else None
            payload = self._recv_exact(plen) if plen else b""
            if mask_key:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
            if opcode == 0x8:
                return None, None
            if opcode == 0x9:
                try:
                    self._send_pong(payload)
                except Exception:
                    pass
                continue
            if opcode == 0xA:
                continue
            if opcode != 0x0:
                msg_opcode = opcode
            msg_chunks.append(payload)
            if fin:
                return msg_opcode, b"".join(msg_chunks)

    def _apply_event(self, ev_type, data):
        if not isinstance(data, dict):
            return
        with self._lock:
            pid = self._prompt_id
            msg_pid = data.get("prompt_id")
            if pid is None:
                if len(self._early_events) < 64:
                    self._early_events.append((ev_type, data))
                return
            if msg_pid is not None:
                mpid = str(msg_pid)
                if self.batch_mode:
                    if mpid not in self._seen_pids:
                        self._seen_pids.append(mpid)
                elif mpid != pid:
                    return
            if ev_type == "execution_start":
                self._state = "running"
            elif ev_type == "execution_cached":
                for x in data.get("nodes") or []:
                    self._cached_nodes.add(str(x))
            elif ev_type == "executing":
                nid = data.get("node")
                if nid is None:
                    self._state = "batch_done" if self.batch_mode else "done"
                else:
                    nid_s = str(nid)
                    if self._current_node_id and self._current_node_id != nid_s:
                        prev_spec = self.order_map.get(self._current_node_id)
                        prev_nt = prev_spec[2] if prev_spec else ""
                        self._completed_nodes.append((self._current_node_id, prev_nt))
                    if self._current_node_id != nid_s or self._node_start_t is None:
                        self._node_start_t = time.time()
                    self._current_node_id = nid_s
                    self._progress = None
                    self._state = "running"
            elif ev_type == "progress":
                val = data.get("value")
                mx = data.get("max")
                if data.get("node") is not None:
                    nid_s = str(data["node"])
                    if self._current_node_id != nid_s or self._node_start_t is None:
                        self._node_start_t = time.time()
                    self._current_node_id = nid_s
                elif self._node_start_t is None:
                    self._node_start_t = time.time()
                if val is not None and mx:
                    self._progress = (val, mx)
            elif ev_type == "execution_error":
                self._state = "error"
                self._error_info = dict(data)

    def _run(self):
        try:
            while not self._stop.is_set():
                opcode, raw = self._read_message()
                if opcode is None:
                    if not self._stop.is_set():
                        with self._lock:
                            if self._state not in ("done", "error"):
                                self.ws_drop_error = "WebSocket closed by server"
                    break
                if opcode == 0x1 and raw:
                    try:
                        pkt = json.loads(raw.decode("utf-8", "replace"))
                    except Exception:
                        continue
                    if isinstance(pkt, dict):
                        self._apply_event(pkt.get("type"), pkt.get("data"))
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    if self._state not in ("done", "error"):
                        self.ws_drop_error = str(exc) or "WebSocket connection lost"
        finally:
            with self._lock:
                self.connected = False


def _extract_comfy_output(entry):
    for node_out in (entry or {}).get("outputs", {}).values():
        for f in node_out.get("gifs", []) + node_out.get("videos", []) + node_out.get("images", []):
            if f.get("filename"):
                return f["filename"], f.get("subfolder", ""), f.get("type", "output")
    return None, None, None


def comfy_submit_and_wait(prompt, comfy_url, timeout=3600, label="comfy",
                          poll_interval=None, progress_interval=None):
    """Отправляет промпт в ComfyUI и мониторит выполнение: жив ли сервер, в очереди ли процесс, или на каком шаге упал."""
    poll_s = float(poll_interval if poll_interval is not None
                   else os.environ.get("VIDEO_JOIN_COMFY_POLL", "1.0"))
    poll_s = max(0.05, poll_s)
    hb_s = float(progress_interval if progress_interval is not None
                 else os.environ.get("VIDEO_JOIN_COMFY_HEARTBEAT", "10.0"))
    hb_s = max(0.2, hb_s)

    order_map = _comfy_prompt_order(prompt)
    is_batch = _has_batch_manager(prompt)
    ref_videos = _prompt_load_videos(prompt)
    client_id = str(uuid.uuid4())
    tracker = _ComfyWsTracker(comfy_url, client_id, order_map, batch_mode=is_batch)
    tracker.connect(timeout=1.5)

    active_pid = None
    _set_active_comfy_job(comfy_url, [])
    try:
        try:
            res = comfy_post_json(comfy_url, "/prompt", {"prompt": prompt, "client_id": client_id})
        except ComfyUIError:
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise ComfyUIError(
                _msg(
                    "ComfyUI server crashed or unreachable while submitting [%s] (%s)" % (label, exc),
                    "Сервер ComfyUI упал или недоступен при отправке [%s] (%s)" % (label, exc),
                ),
                reason="server_down",
                stage=label,
                detail=str(exc),
            ) from exc

        pid = res.get("prompt_id")
        if not pid:
            err_msg = _format_comfy_prompt_error(res, order_map=order_map)
            raise ComfyUIError(
                _msg(
                    "ComfyUI rejected [%s]: %s" % (label, err_msg),
                    "ComfyUI не принял [%s]: %s" % (label, err_msg),
                ),
                reason="prompt_rejected",
                stage=label,
                detail=err_msg,
            )

        active_pid = str(pid)
        _set_active_comfy_job(comfy_url, [active_pid])
        done_pids = set()
        batch_num = 1
        awaiting_next_batch = False
        batch_handoff_streak = 0
        tracker.set_prompt_id(active_pid)
        start_t = time.time()
        deadline = start_t + timeout
        last_print_t = start_t
        last_step_sig = None
        last_queue_state = None
        last_queue_pos = 0
        absent_streak = 0

        def _stage_lbl():
            return ("%s | batch %d" % (label, batch_num)) if is_batch else label

        def _oom_hint(err_text, node_type):
            if is_cuda_oom_error(err_text):
                if node_type == "ProPainterOutpaintOffload":
                    return _msg(
                        " | Tip: lower chunk_size (e.g. 12) or flow_scale (e.g. 0.375) in propainter_outpaint_offload_api.json, or use --fit blur",
                        " | Совет: уменьшите chunk_size (напр. до 12) или flow_scale (напр. до 0.375) в propainter_outpaint_offload_api.json, либо выберите --fit blur",
                    )
                if node_type == "ProPainterOutpaint":
                    return _msg(
                        " | Tip: copy propainter_offload_node.py to ComfyUI/custom_nodes/ and restart ComfyUI, or use --fit blur",
                        " | Совет: скопируйте propainter_offload_node.py в ComfyUI/custom_nodes/ и перезапустите ComfyUI, либо выберите --fit blur",
                    )
                if node_type == "FILM VFI":
                    return _msg(
                        " | Tip: FILM VFI (fp32) exceeds 8 GB VRAM at >=1080p; freeing VRAM / scaling seam bridge or switching to --seam-vfi rife",
                        " | Совет: FILM VFI (fp32) на >=1080p упирается в 8 ГБ VRAM; сработает очистка VRAM / сжатие зоны стыка или используйте --seam-vfi rife",
                    )
                if node_type == "RIFE VFI":
                    return _msg(
                        " | Tip: lower RIFE scale_factor (0.5) / dtype=float16 or --rife-chunk",
                        " | Совет: снизьте scale_factor (0.5) / dtype=float16 в RIFE или уменьшите --rife-chunk",
                    )
                if node_type in ("SeedVR2VideoUpscaler", "SeedVR2VideoUpscalerOffload"):
                    return _msg(
                        " | Tip: lower batch_size=1 and VAE tile_size=256 in seedvr2_upscale_offload_api.json, or use --upscale cpu_cas",
                        " | Совет: уменьшите batch_size=1 и tile_size=256 в seedvr2_upscale_offload_api.json, либо выберите --upscale cpu_cas",
                    )
            return ""

        def _current_step_desc(snap):
            return _format_comfy_step_desc(
                order_map,
                node_id=snap.get("current_node_id"),
                progress=snap.get("progress"),
                queue_state=last_queue_state,
                queue_pos=last_queue_pos,
                completed_nodes=snap.get("completed_nodes"),
            )

        def _confirm_server_down(err_exc):
            for attempt in range(3):
                alive, _stats = comfy_server_alive(comfy_url, timeout=3.0)
                if alive:
                    return False, None
                if attempt < 2:
                    time.sleep(min(0.6, poll_s))
            snap = tracker.snapshot()
            step_desc = _current_step_desc(snap)
            nid = snap.get("current_node_id")
            nt = order_map[nid][2] if (nid and nid in order_map) else None
            st_lbl = _stage_lbl()
            raise ComfyUIError(
                _msg(
                    "ComfyUI server crashed or stopped responding during [%s] at %s (%s)"
                    % (st_lbl, step_desc, err_exc),
                    "Сервер ComfyUI упал или перестал отвечать на этапе [%s], %s (%s)"
                    % (st_lbl, step_desc, err_exc),
                ),
                reason="server_down",
                stage=st_lbl,
                step_info=step_desc,
                node_id=nid,
                node_type=nt,
                detail=str(err_exc),
            )

        def _raise_node_error(parsed):
            st_lbl = _stage_lbl()
            hint = _oom_hint(parsed["message"], parsed.get("node_type"))
            raise ComfyUIError(
                _msg(
                    "ComfyUI [%s] failed at %s%s" % (st_lbl, parsed["message"], hint),
                    "ComfyUI [%s] упал на %s%s" % (st_lbl, parsed["message"], hint),
                ),
                reason="node_error",
                stage=st_lbl,
                step_info=parsed["message"],
                node_id=parsed.get("node_id"),
                node_type=parsed.get("node_type"),
                detail=parsed["message"],
            )

        while time.time() < deadline:
            snap = tracker.snapshot()

            # 1. Мгновенная ошибка выполнения узла из WebSocket
            if snap["error_info"]:
                ei = snap["error_info"]
                err_pid = str(ei.get("prompt_id") or active_pid)
                time.sleep(min(0.25, poll_s))
                try:
                    hist = comfy_get_json(comfy_url, "/history/" + err_pid, timeout=5.0)
                    entry = hist.get(err_pid)
                    if entry:
                        parsed = _parse_comfy_history_error(entry, order_map=order_map)
                        if parsed:
                            _raise_node_error(parsed)
                except ComfyUIError:
                    raise
                except Exception:
                    pass
                nid = ei.get("node_id")
                nt = ei.get("node_type") or ""
                step_desc = _format_comfy_step_desc(order_map, node_id=nid, node_type=nt or None)
                ex_msg = ei.get("exception_message") or ei.get("exception_type") or "execution_error"
                st_lbl = _stage_lbl()
                hint = _oom_hint(str(ex_msg), nt)
                raise ComfyUIError(
                    _msg(
                        "ComfyUI [%s] failed at %s — %s%s" % (st_lbl, step_desc, str(ex_msg).strip(), hint),
                        "ComfyUI [%s] упал на %s — %s%s" % (st_lbl, step_desc, str(ex_msg).strip(), hint),
                    ),
                    reason="node_error",
                    stage=st_lbl,
                    step_info=step_desc,
                    node_id=str(nid) if nid is not None else None,
                    node_type=nt or None,
                    detail=str(ex_msg),
                )

            # 2. Если промежуточный батч VHS_BatchManager завершился без файла — ищем следующий prompt_id
            if awaiting_next_batch:
                next_pid = _find_next_batch_pid(comfy_url, client_id, ref_videos, done_pids, tracker)
                if next_pid:
                    active_pid = next_pid
                    _set_active_comfy_job(comfy_url, [active_pid])
                    batch_num += 1
                    awaiting_next_batch = False
                    batch_handoff_streak = 0
                    absent_streak = 0
                    print(_msg(
                        "  ComfyUI [%s]: batch %d finished, continuing batch %d..." % (label, batch_num - 1, batch_num),
                        "  ComfyUI [%s]: батч %d завершён, переходим к батчу %d..." % (label, batch_num - 1, batch_num),
                    ), flush=True)
                    last_print_t = time.time()
                    continue
                batch_handoff_streak += 1
                if batch_handoff_streak >= 10:
                    _confirm_server_down("missing next VHS_BatchManager batch")
                    st_lbl = _stage_lbl()
                    raise ComfyUIError(
                        _msg(
                            "ComfyUI [%s] finished batch without video output and did not queue the next batch"
                            % st_lbl,
                            "ComfyUI [%s] завершил батч без итогового видео и не поставил следующий батч в очередь"
                            % st_lbl,
                        ),
                        reason="job_lost",
                        stage=st_lbl,
                    )
                time.sleep(min(0.4, poll_s))
                continue

            # 3. Проверка /history/{active_pid}
            entry = None
            try:
                hist = comfy_get_json(comfy_url, "/history/" + active_pid, timeout=10.0)
                entry = hist.get(active_pid) if isinstance(hist, dict) else None
            except ComfyUIError:
                raise
            except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
                _confirm_server_down(exc)

            if entry:
                parsed = _parse_comfy_history_error(entry, order_map=order_map)
                if parsed:
                    _raise_node_error(parsed)
                out_name, out_subfolder, out_type = _extract_comfy_output(entry)
                if out_name:
                    return out_name, out_subfolder, out_type
                if is_batch:
                    done_pids.add(active_pid)
                    next_pid = _find_next_batch_pid(comfy_url, client_id, ref_videos, done_pids, tracker)
                    if next_pid:
                        active_pid = next_pid
                        _set_active_comfy_job(comfy_url, [active_pid])
                        batch_num += 1
                        batch_handoff_streak = 0
                        absent_streak = 0
                        print(_msg(
                            "  ComfyUI [%s]: batch %d finished, continuing batch %d..." % (label, batch_num - 1, batch_num),
                            "  ComfyUI [%s]: батч %d завершён, переходим к батчу %d..." % (label, batch_num - 1, batch_num),
                        ), flush=True)
                        last_print_t = time.time()
                        continue
                    awaiting_next_batch = True
                    batch_handoff_streak = 0
                    time.sleep(min(0.25, poll_s))
                    continue

            # 4. Если WebSocket оборвался посередине — сразу проверяем, жив ли сервер
            if snap["ws_drop_error"]:
                _confirm_server_down(snap["ws_drop_error"])
                tracker.clear_drop_error()

            # 5. Проверка очереди /queue — отличает «процесс идёт» от «задача потеряна / сервер перезапущен»
            try:
                q_state, q_pos, _q_run, _q_pend = comfy_poll_queue_status(comfy_url, active_pid, timeout=5.0)
            except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
                _confirm_server_down(exc)
                q_state, q_pos = "unknown", 0

            if q_state in ("running", "pending"):
                last_queue_state = q_state
                last_queue_pos = q_pos
                absent_streak = 0
            elif q_state == "absent":
                # Перепроверяем /history/{active_pid} сразу на случай, если задача завершилась между двумя запросами
                try:
                    hist2 = comfy_get_json(comfy_url, "/history/" + active_pid, timeout=5.0)
                    entry2 = hist2.get(active_pid) if isinstance(hist2, dict) else None
                except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
                    _confirm_server_down(exc)
                    entry2 = None
                if entry2:
                    parsed2 = _parse_comfy_history_error(entry2, order_map=order_map)
                    if parsed2:
                        _raise_node_error(parsed2)
                    out_name, out_subfolder, out_type = _extract_comfy_output(entry2)
                    if out_name:
                        return out_name, out_subfolder, out_type
                    if is_batch:
                        done_pids.add(active_pid)
                        next_pid = _find_next_batch_pid(comfy_url, client_id, ref_videos, done_pids, tracker)
                        if next_pid:
                            active_pid = next_pid
                            batch_num += 1
                            absent_streak = 0
                            continue
                        awaiting_next_batch = True
                        batch_handoff_streak = 0
                        continue
                if is_batch:
                    next_pid = _find_next_batch_pid(comfy_url, client_id, ref_videos, done_pids | {active_pid}, tracker)
                    if next_pid:
                        done_pids.add(active_pid)
                        active_pid = next_pid
                        batch_num += 1
                        absent_streak = 0
                        continue
                absent_streak += 1
                if absent_streak >= 3:
                    _confirm_server_down("task vanished")
                    step_desc = _current_step_desc(tracker.snapshot())
                    st_lbl = _stage_lbl()
                    raise ComfyUIError(
                        _msg(
                            "ComfyUI [%s] restarted or dropped the job at %s (task missing from /queue and /history)"
                            % (st_lbl, step_desc),
                            "ComfyUI [%s] перезапустился или сбросил задачу на %s (задачи нет ни в /queue, ни в /history)"
                            % (st_lbl, step_desc),
                        ),
                        reason="job_lost",
                        stage=st_lbl,
                        step_info=step_desc,
                    )

            # 6. Живой статус в консоль: смена узла или регулярный heartbeat пока процесс идёт
            now = time.time()
            snap_now = tracker.snapshot()
            step_sig = (snap_now.get("current_node_id"), snap_now.get("progress"), last_queue_state, last_queue_pos, batch_num)
            node_changed = (
                snap_now.get("supported")
                and snap_now.get("current_node_id") is not None
                and (last_step_sig is None or step_sig[0] != last_step_sig[0])
            )
            if node_changed or (now - last_print_t >= hb_s):
                step_desc = _current_step_desc(snap_now)
                elapsed_s = int(now - start_t)
                st_lbl = _stage_lbl()
                prog = snap_now.get("progress")
                nst = snap_now.get("node_start_t")
                time_tag_en = "%ds / max %ds" % (elapsed_s, int(timeout))
                time_tag_ru = "%dc / макс %dc" % (elapsed_s, int(timeout))
                if prog and len(prog) == 2 and prog[1] and prog[0] is not None:
                    try:
                        p_val = float(prog[0])
                        p_max = float(prog[1])
                    except Exception:
                        p_val, p_max = 0.0, 0.0
                    if p_val > 0 and p_max > 0 and nst is not None:
                        node_elapsed = max(0.0, now - float(nst))
                        if node_elapsed >= 1.5 or p_val >= 2:
                            pct = min(100, int(round(100.0 * p_val / p_max)))
                            est_node_s = max(node_elapsed, node_elapsed * p_max / p_val)
                            est_total_s = max(elapsed_s, int(round((float(nst) - start_t) + est_node_s)))
                            left_s = max(0, int(round(est_node_s - node_elapsed)))
                            time_tag_en = "%d%%, %ds/~%ds, left ~%ds" % (pct, elapsed_s, est_total_s, left_s)
                            time_tag_ru = "%d%%, %dc/~%dc, осталось ~%dc" % (pct, elapsed_s, est_total_s, left_s)
                print(_msg(
                    "  ComfyUI [%s]: process running (%s, %s)" % (st_lbl, step_desc, time_tag_en),
                    "  ComfyUI [%s]: процесс идёт (%s, %s)" % (st_lbl, step_desc, time_tag_ru),
                ), flush=True)
                last_print_t = now
                last_step_sig = step_sig

            rem = deadline - time.time()
            if rem <= 0:
                break
            time.sleep(min(poll_s, rem))

        _confirm_server_down("timed out")
        step_desc = _current_step_desc(tracker.snapshot())
        st_lbl = _stage_lbl()
        raise ComfyUIError(
            _msg(
                "ComfyUI [%s] timed out after %d s at %s" % (st_lbl, timeout, step_desc),
                "ComfyUI [%s] не вернул результат за %d с (остановка на: %s)" % (st_lbl, timeout, step_desc),
            ),
            reason="timeout",
            stage=st_lbl,
            step_info=step_desc,
        )
    except KeyboardInterrupt:
        pids_to_cancel = [active_pid] if active_pid else None
        comfy_cancel_job(comfy_url, pids_to_cancel, announce=True)
        raise
    finally:
        _set_active_comfy_job(None)
        tracker.stop()


def workflow_vfi_multiplier(path):
    """Множитель интерполятора M из API-воркфлоу (None - если ноды нет).

    В воркфлоу множитель приходит ссылкой на узел-константу, поэтому
    значение нужно развернуть по ссылке."""
    try:
        with open(path, encoding="utf-8") as f:
            api = json.load(f)
    except Exception:
        return None
    for nid, spec in api.items():
        if spec.get("class_type") not in VFI_NODES:
            continue
        m = spec.get("inputs", {}).get("multiplier")
        if isinstance(m, list) and len(m) == 2:
            src_node = api.get(str(m[0])) or {}
            if str(src_node.get("class_type", "")).startswith("SimpleMathInt"):
                m = src_node.get("inputs", {}).get("value")
        if isinstance(m, (int, float)):
            return int(m)
    return None


def set_vfi_multiplier(prompt, value):
    """Проставляет множитель интерполятора M в промпте.

    Множитель в воркфлоу приходит ссылкой на узел-константу SimpleMathInt+,
    поэтому меняется значение в константе, а не в самой ноде интерполятора."""
    for nid, spec in prompt.items():
        if spec.get("class_type") not in VFI_NODES:
            continue
        m = spec.get("inputs", {}).get("multiplier")
        if isinstance(m, list) and len(m) == 2:
            src_node = prompt.get(str(m[0]))
            if src_node is not None and str(src_node.get("class_type", "")).startswith("SimpleMathInt"):
                src_node["inputs"]["value"] = int(value)
                return True
            return False
        spec["inputs"]["multiplier"] = int(value)
        return True
    return False


def check_vfi_node(comfy_url, backend, timeout=30):
    """Проверяет, что нужная нода интерполятора есть в установленном ComfyUI."""
    node_type = "RIFE VFI" if backend == "rife" else "FILM VFI"
    try:
        info = comfy_get_json(comfy_url, "/object_info/" + urllib.parse.quote(node_type), timeout=timeout)
    except Exception as e:
        raise SystemExit(_msg(
            "Cannot connect to ComfyUI at %s (%s). Start ComfyUI, pass the right --comfy-url (or COMFY_URL), or omit --seam-vfi for FFmpeg-only mode." % (comfy_url, e),
            "Не удалось подключиться к ComfyUI по адресу %s (%s). Запустите ComfyUI, укажите нужный --comfy-url (или COMFY_URL), либо уберите --seam-vfi для сборки только через FFmpeg." % (comfy_url, e),
        ))
    spec = info.get(node_type)
    if not spec:
        if backend == "film":
            raise SystemExit(_msg(
                "Node 'FILM VFI' not found in ComfyUI. Install ComfyUI-Frame-Interpolation >= 1.0.11.",
                "в вашем ComfyUI нет ноды 'FILM VFI'. Нужен пакет "
                "ComfyUI-Frame-Interpolation версии 1.0.11 или новее - в нём "
                "есть FILM VFI (модель для больших движений).",
            ))
        raise SystemExit(_msg(
            "Node 'RIFE VFI' not found in ComfyUI. Install ComfyUI-Frame-Interpolation.",
            "в вашем ComfyUI нет ноды 'RIFE VFI'. Нужен пакет "
            "ComfyUI-Frame-Interpolation.",
        ))
    required = ((spec.get("input") or {}).get("required") or {})
    if backend == "rife" and "out_dtype" not in required:
        print(_msg(
            "warning: video_join RIFE node patch is not applied (missing out_dtype) - seam RAM usage will be higher.",
            "внимание: патч video_join на ноду RIFE не применён (нет виджета out_dtype) - "
            "сборка зоны стыка съест больше RAM.",
        ))
        print(_msg(
            "  apply patch: python3 patch_rife_node.py /path/to/ComfyUI",
            "  применить патч: python3 patch_rife_node.py /путь/к/ComfyUI",
        ))
    return spec


def _workflow_outpaint_node_type(workflow_path):
    """Определяет class_type ноды outpaint в переданном API-воркфлоу."""
    if not workflow_path or not os.path.exists(workflow_path):
        return None
    try:
        with open(workflow_path, encoding="utf-8") as f:
            wf = json.load(f)
    except Exception:
        return None
    for spec in wf.values():
        ct = (spec or {}).get("class_type")
        if ct in ("ProPainterOutpaintOffload", "ProPainterOutpaint"):
            return ct
    return None


def check_outpaint_node(comfy_url, workflow_path=None, timeout=30):
    """Проверяет наличие ноды аутпейнта: приоритетно ProPainterOutpaintOffload, иначе штатная ProPainterOutpaint."""
    wanted = _workflow_outpaint_node_type(workflow_path)
    if wanted:
        try:
            info = comfy_get_json(comfy_url, "/object_info/" + urllib.parse.quote(wanted), timeout=timeout)
        except Exception as e:
            raise SystemExit(_msg(
                "Cannot connect to ComfyUI at %s (%s). Start ComfyUI or switch --fit to blur/crop/pad." % (comfy_url, e),
                "Не удалось подключиться к ComfyUI по адресу %s (%s). Запустите ComfyUI или выберите --fit blur/crop/pad." % (comfy_url, e),
            ))
        spec = info.get(wanted) if isinstance(info, dict) else None
        if not spec:
            if wanted == "ProPainterOutpaintOffload":
                raise SystemExit(_msg(
                    "Node 'ProPainterOutpaintOffload' not found in ComfyUI. Copy propainter_offload_node.py into ComfyUI/custom_nodes/ (requires ComfyUI_ProPainter_Nodes) or switch --fit to blur/crop/pad.",
                    "В вашем ComfyUI нет ноды 'ProPainterOutpaintOffload'. Скопируйте propainter_offload_node.py в ComfyUI/custom_nodes/ (требуется ComfyUI_ProPainter_Nodes) или выберите --fit blur/crop/pad.",
                ))
            raise SystemExit(_msg(
                "Node 'ProPainterOutpaint' not found in ComfyUI. Install ComfyUI_ProPainter_Nodes or switch --fit to blur/crop/pad.",
                "В вашем ComfyUI нет ноды 'ProPainterOutpaint'. Установите ComfyUI_ProPainter_Nodes либо выберите --fit blur/crop/pad.",
            ))
        return wanted, spec

    try:
        info_off = comfy_get_json(comfy_url, "/object_info/" + urllib.parse.quote("ProPainterOutpaintOffload"), timeout=timeout)
    except Exception as e:
        raise SystemExit(_msg(
            "Cannot connect to ComfyUI at %s (%s). Start ComfyUI or switch --fit to blur/crop/pad." % (comfy_url, e),
            "Не удалось подключиться к ComfyUI по адресу %s (%s). Запустите ComfyUI или выберите --fit blur/crop/pad." % (comfy_url, e),
        ))
    spec_off = info_off.get("ProPainterOutpaintOffload") if isinstance(info_off, dict) else None
    if spec_off:
        return "ProPainterOutpaintOffload", spec_off

    try:
        info_stock = comfy_get_json(comfy_url, "/object_info/" + urllib.parse.quote("ProPainterOutpaint"), timeout=timeout)
    except Exception as e:
        raise SystemExit(_msg(
            "Cannot connect to ComfyUI at %s (%s). Start ComfyUI or switch --fit to blur/crop/pad." % (comfy_url, e),
            "Не удалось подключиться к ComfyUI по адресу %s (%s). Запустите ComfyUI или выберите --fit blur/crop/pad." % (comfy_url, e),
        ))
    spec_stock = info_stock.get("ProPainterOutpaint") if isinstance(info_stock, dict) else None
    if spec_stock:
        print(_msg(
            "warning: ProPainterOutpaintOffload not installed -> using stock ProPainterOutpaint (may OOM on 8 GB VRAM). Copy propainter_offload_node.py to ComfyUI/custom_nodes/.",
            "внимание: нода ProPainterOutpaintOffload не установлена -> используется штатная ProPainterOutpaint (на 8 ГБ VRAM возможен OOM). Скопируйте propainter_offload_node.py в ComfyUI/custom_nodes/.",
        ))
        return "ProPainterOutpaint", spec_stock

    raise SystemExit(_msg(
        "Neither 'ProPainterOutpaintOffload' nor 'ProPainterOutpaint' found in ComfyUI. Install ComfyUI_ProPainter_Nodes + propainter_offload_node.py or switch --fit to blur/crop/pad.",
        "В вашем ComfyUI нет ноды 'ProPainterOutpaintOffload' / 'ProPainterOutpaint'. Установите ComfyUI_ProPainter_Nodes и propainter_offload_node.py либо выберите --fit blur/crop/pad.",
    ))


def print_comfy_status(comfy_url, backend, comfy_input=None):
    """Печатает подтверждение подключения к ComfyUI, состояние очереди и способ передачи клипов."""
    staging = (_msg("input dir: %s", "папка ввода: %s") % comfy_input) if comfy_input else _msg(
        "staging: HTTP /upload/image", "загрузка: HTTP /upload/image"
    )
    q_tag = ""
    try:
        q = comfy_get_json(comfy_url, "/queue", timeout=3)
        if isinstance(q, dict) and ("queue_running" in q or "queue_pending" in q):
            nr = len(q.get("queue_running") or [])
            np_ = len(q.get("queue_pending") or [])
            q_tag = _msg(
                " | server OK (queue: %d running, %d pending)" % (nr, np_),
                " | сервер OK (очередь: %d в работе, %d ждут)" % (nr, np_),
            )
    except Exception:
        pass
    vram_tag = ""
    vram = comfy_get_vram_info(comfy_url, timeout=3.0)
    if vram:
        vram_tag = _msg(
            " | GPU: %s (%.1f/%.1f GiB free)" % (vram["name"], vram["free_gb"], vram["total_gb"]),
            " | GPU: %s (свободно %.1f/%.1f ГБ)" % (vram["name"], vram["free_gb"], vram["total_gb"]),
        )
    print(_msg(
        "ComfyUI: %s | backend: %s%s%s | %s",
        "ComfyUI: %s | интерполятор: %s%s%s | %s",
    ) % (comfy_url, backend, q_tag, vram_tag, staging))


def prompt_comfy_cpu_fallback(args, reason):
    """При недоступном ComfyUI предупреждает об ограничениях CPU и предлагает: CPU, повтор подключения или выход."""
    print(_msg(
        "\nComfyUI is unavailable: %s" % reason,
        "\nComfyUI недоступен: %s" % reason,
    ))
    print(_msg(
        "CPU-only mode limitations (FFmpeg without ComfyUI):\n"
        "  - AI frame interpolation and morph bridges (FILM / RIFE) are disabled.\n"
        "  - Different scenes and jump cuts will use static FFmpeg dissolve (soft_fade - slight ghosting may appear on fast motion).\n"
        "  - FPS upscaling (--interp rife / film) falls back to FFmpeg minterpolate/dup.\n"
        "  - AI outpaint (--fit outpaint / ProPainterOutpaint) falls back to FFmpeg blur.\n"
        "  - AI upscale (--upscale seedvr2) falls back to CPU Lanczos + CAS (cpu_cas).",
        "Ограничения режима CPU (FFmpeg без ComfyUI):\n"
        "  - Нейросетевой морф и VFI-интерполяция на стыках (FILM / RIFE) недоступны.\n"
        "  - Разные планы и резкие скачки будут сведены статичным растворением FFmpeg (soft_fade - при быстром движении возможно лёгкое двоение контуров).\n"
        "  - Повышение FPS (--interp rife / film) заменяется на FFmpeg minterpolate/dup.\n"
        "  - Нейродорисовка краёв (--fit outpaint / ProPainterOutpaint) заменяется на размытые поля (blur).\n"
        "  - Нейроапскейл (--upscale seedvr2) заменяется на CPU Lanczos + CAS (cpu_cas).",
    ))
    if getattr(args, "seam_override", None):
        print(_msg(
            "  - Note: explicit morph/crossfade actions in --seam-override cannot run in CPU mode.",
            "  - Внимание: принудительные morph/crossfade в --seam-override невозможны без ComfyUI.",
        ))
    prompt = _msg(
        "Continue in CPU mode (FFmpeg), retry ComfyUI, or abort? [c = CPU / r = retry / Q = quit]: ",
        "Продолжить в режиме CPU (FFmpeg), повторить подключение к ComfyUI или завершить скрипт? [c = CPU / r = повтор / Q = завершить]: ",
    )
    while True:
        try:
            ans = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans in ("r", "retry", "п", "повтор", "к"):
            print(_msg(
                "Retrying ComfyUI connection...",
                "Повторное подключение к ComfyUI...",
            ))
            return "retry"
        if ans in ("c", "cpu", "1", "y", "yes", "д", "да", "с"):
            args._vfi_block_reason = str(reason)
            args.seam_vfi = "none"
            args.workflow = None
            if getattr(args, "interp", None) in ("rife", "film"):
                args.interp = "minterpolate"
            if getattr(args, "fit", None) == "outpaint":
                args.fit = "blur"
            if getattr(args, "upscale", None) == "seedvr2":
                args.upscale = "cpu_cas"
            print(_msg(
                "Switched to CPU mode (FFmpeg soft_fade / minterpolate / blur / cpu_cas).",
                "Переключено в режим CPU (FFmpeg soft_fade / minterpolate / blur / cpu_cas).",
            ))
            return "cpu"
        if ans in ("", "q", "quit", "exit", "й", "в", "выход"):
            raise SystemExit(_msg(
                "Aborted: start ComfyUI, pass the right --comfy-url (or COMFY_URL), or omit --seam-vfi for CPU mode.",
                "Работа завершена. Запустите ComfyUI, укажите нужный --comfy-url (или COMFY_URL), либо уберите --seam-vfi для режима CPU.",
            ))
        print(_msg(
            "Please enter c (CPU), r (retry ComfyUI), or Q (quit).",
            "Введите c (CPU), r (повтор ComfyUI) или Q (выход).",
        ))


def _workflow_upscale_node_type(workflow_path):
    """Определяет class_type ноды апскейла в переданном API-воркфлоу."""
    if not workflow_path or not os.path.exists(workflow_path):
        return None
    try:
        with open(workflow_path, encoding="utf-8") as f:
            wf = json.load(f)
    except Exception:
        return None
    for _nid, spec in (wf.items() if isinstance(wf, dict) else []):
        ct = spec.get("class_type") if isinstance(spec, dict) else None
        if ct in ("SeedVR2VideoUpscalerOffload", "SeedVR2VideoUpscaler"):
            return ct
    return None


def check_upscale_node(comfy_url, backend="seedvr2", workflow_path=None, timeout=30):
    """Проверяет наличие ноды SeedVR2VideoUpscalerOffload в ComfyUI."""

    wanted = _workflow_upscale_node_type(workflow_path)
    if wanted:
        try:
            info = comfy_get_json(comfy_url, "/object_info/" + urllib.parse.quote(wanted), timeout=timeout)
        except Exception as e:
            raise SystemExit(_msg(
                "Cannot connect to ComfyUI at %s (%s). Start ComfyUI or use --upscale cpu_cas." % (comfy_url, e),
                "Не удалось подключиться к ComfyUI по адресу %s (%s). Запустите ComfyUI или выберите --upscale cpu_cas." % (comfy_url, e),
            ))
        spec = info.get(wanted) if isinstance(info, dict) else None
        if not spec:
            if wanted == "SeedVR2VideoUpscalerOffload":
                raise SystemExit(_msg(
                    "Node 'SeedVR2VideoUpscalerOffload' not found in ComfyUI. Copy seedvr2_offload_node.py into ComfyUI/custom_nodes/ (requires ComfyUI-SeedVR2_VideoUpscaler).",
                    "В вашем ComfyUI нет ноды 'SeedVR2VideoUpscalerOffload'. Скопируйте seedvr2_offload_node.py в ComfyUI/custom_nodes/ (требуется ComfyUI-SeedVR2_VideoUpscaler).",
                ))
            raise SystemExit(_msg(
                "Node '%s' not found in ComfyUI." % wanted,
                "В вашем ComfyUI нет ноды '%s'." % wanted,
            ))
        return wanted, spec

    try:
        info_off = comfy_get_json(comfy_url, "/object_info/" + urllib.parse.quote("SeedVR2VideoUpscalerOffload"), timeout=timeout)
    except Exception as e:
        raise SystemExit(_msg(
            "Cannot connect to ComfyUI at %s (%s). Start ComfyUI or use --upscale cpu_cas." % (comfy_url, e),
            "Не удалось подключиться к ComfyUI по адресу %s (%s). Запустите ComfyUI или выберите --upscale cpu_cas." % (comfy_url, e),
        ))
    spec_off = info_off.get("SeedVR2VideoUpscalerOffload") if isinstance(info_off, dict) else None
    if spec_off:
        return "SeedVR2VideoUpscalerOffload", spec_off

    try:
        info_stock = comfy_get_json(comfy_url, "/object_info/" + urllib.parse.quote("SeedVR2VideoUpscaler"), timeout=timeout)
    except Exception as e:
        raise SystemExit(_msg(
            "Cannot connect to ComfyUI at %s (%s). Start ComfyUI or use --upscale cpu_cas." % (comfy_url, e),
            "Не удалось подключиться к ComfyUI по адресу %s (%s). Запустите ComfyUI или выберите --upscale cpu_cas." % (comfy_url, e),
        ))
    spec_stock = info_stock.get("SeedVR2VideoUpscaler") if isinstance(info_stock, dict) else None
    if spec_stock:
        print(_msg(
            "warning: SeedVR2VideoUpscalerOffload not installed -> stock SeedVR2VideoUpscaler may OOM on 8 GB VRAM. Copy seedvr2_offload_node.py to ComfyUI/custom_nodes/.",
            "внимание: нода SeedVR2VideoUpscalerOffload не установлена -> штатная SeedVR2VideoUpscaler может упасть по VRAM на 8 ГБ. Скопируйте seedvr2_offload_node.py в ComfyUI/custom_nodes/.",
        ))
        return "SeedVR2VideoUpscaler", spec_stock

    raise SystemExit(_msg(
        "Node 'SeedVR2VideoUpscalerOffload' not found in ComfyUI. Install ComfyUI-SeedVR2_VideoUpscaler + seedvr2_offload_node.py or use --upscale cpu_cas.",
        "В вашем ComfyUI нет ноды 'SeedVR2VideoUpscalerOffload'. Установите ComfyUI-SeedVR2_VideoUpscaler + seedvr2_offload_node.py или выберите --upscale cpu_cas.",
    ))


def ensure_comfy_ready_or_prompt_cpu(args, needs_upscale=True, has_seams=True, needs_interp=None):
    """Проверяет ComfyUI до старта сборки; при сбое предлагает CPU-режим или завершение."""
    skip_seam_comfy = bool(
        getattr(args, "mode", "auto") == "auto"
        and getattr(args, "no_auto_morph", False)
        and getattr(args, "seam_mode", "auto") == "auto"
        and not getattr(args, "seam_override", None)
    )
    seam_vfi = getattr(args, "seam_vfi", "none")
    need_seam = seam_vfi != "none" and has_seams and not skip_seam_comfy and getattr(args, "cmd", "join") != "upscale"
    interp_val = getattr(args, "interp", "dup")
    want_interp = (interp_val in ("rife", "film")) if needs_interp is None else (interp_val in ("rife", "film") and bool(needs_interp))
    need_interp = want_interp and getattr(args, "cmd", "join") != "upscale"
    need_outpaint = getattr(args, "fit", "pad") == "outpaint"
    upscale_val = getattr(args, "upscale", "cpu")
    need_upscale_comfy = bool(needs_upscale and upscale_val == "seedvr2")
    if not need_seam and not need_interp and not need_outpaint and not need_upscale_comfy:
        return
    while True:
        parts = []
        outpaint_node_label = "ProPainterOutpaint"
        upscale_node_label = None
        try:
            if need_seam:
                check_vfi_node(args.comfy_url, seam_vfi)
                parts.append(seam_vfi)
            if need_interp and (not need_seam or seam_vfi != interp_val):
                check_vfi_node(args.comfy_url, interp_val)
                if interp_val not in parts:
                    parts.append(interp_val)
            if need_outpaint:
                explicit_op = getattr(args, "_outpaint_workflow_explicit", False)
                outpaint_node_label, _ = check_outpaint_node(
                    args.comfy_url,
                    workflow_path=(getattr(args, "outpaint_workflow", None) if explicit_op else None),
                )
                if not explicit_op:
                    here_dir = os.path.dirname(os.path.abspath(__file__))
                    cand_wf = (
                        "propainter_outpaint_offload_api.json"
                        if outpaint_node_label == "ProPainterOutpaintOffload"
                        else "fit_outpaint_api.json"
                    )
                    cand_path = os.path.join(here_dir, cand_wf)
                    if os.path.exists(cand_path):
                        args.outpaint_workflow = cand_path
                parts.append(outpaint_node_label)
            if need_upscale_comfy:
                explicit_up = getattr(args, "_upscale_workflow_explicit", False)
                upscale_node_label, _ = check_upscale_node(
                    args.comfy_url,
                    backend=upscale_val,
                    workflow_path=(getattr(args, "upscale_workflow", None) if explicit_up else None),
                )
                if not explicit_up:
                    here_dir = os.path.dirname(os.path.abspath(__file__))
                    cand_wf = "seedvr2_upscale_offload_api.json"
                    cand_path = os.path.join(here_dir, cand_wf)
                    if os.path.exists(cand_path):
                        args.upscale_workflow = cand_path
                parts.append(upscale_node_label)
            label = " + ".join(parts) if parts else "ComfyUI"
            print_comfy_status(args.comfy_url, label, getattr(args, "comfy_input", None))
            return
        except SystemExit as exc:
            if prompt_comfy_cpu_fallback(args, exc) == "retry":
                continue
            return


def run_seam_interpolation(comfy_url, workflow_path, comfy_input, clip_a, clip_b, seam_frames,
                            workdir, timeout=1800, aud_a=None, aud_b=None, fps=None,
                            multiplier=None, keep_temp=False, cache_dir=None):
    """Просит ComfyUI сделать зону перехода для пары роликов. Возвращает путь к видео."""
    cache_name = None
    if cache_dir:
        key_payload = json.dumps({
            "v": 1,
            "wf": _sha256_file(workflow_path),
            "k": int(seam_frames),
            "fps": round(float(fps), 4) if fps else None,
            "mult": int(multiplier) if multiplier else None,
            "a": _hash_video_pixels(clip_a),
            "b": _hash_video_pixels(clip_b),
            "aa": _hash_audio_pcm(aud_a),
            "ab": _hash_audio_pcm(aud_b),
        }, sort_keys=True).encode("utf-8")
        cache_name = "seam_%s.mp4" % hashlib.sha256(key_payload).hexdigest()[:24]
        cached_out = os.path.join(workdir, "cached_%s_%s.mp4" % (
            os.path.splitext(os.path.basename(clip_a))[0], cache_name[:12]))
        if _cache_fetch(cache_dir, cache_name, cached_out):
            print(_msg("  cache hit (seam): %s" % cache_name,
                       "  кэш (стык): %s" % cache_name))
            return cached_out

    with open(workflow_path, encoding="utf-8") as f:
        wf = json.load(f)

    name_a = "seam_%s.mp4" % os.path.splitext(os.path.basename(clip_a))[0]
    name_b = "seam_%s.mp4" % os.path.splitext(os.path.basename(clip_b))[0]
    # В ComfyUI/input кладём ролики СО ЗВУКОМ (локально или через /upload/image).
    local_a = os.path.join(workdir, "stage_%s" % name_a)
    local_b = os.path.join(workdir, "stage_%s" % name_b)
    if aud_a and os.path.exists(aud_a):
        mux(clip_a, aud_a, local_a)
    else:
        shutil.copy2(clip_a, local_a)
    if aud_b and os.path.exists(aud_b):
        mux(clip_b, aud_b, local_b)
    else:
        shutil.copy2(clip_b, local_b)

    try:
        info_a = ffprobe(local_a)
        in_w = int(info_a.get("width") or 0)
        in_h = int(info_a.get("height") or 0)
    except Exception:
        in_w, in_h = 0, 0
    pixels = in_w * in_h

    has_rife = any(isinstance(sp_, dict) and sp_.get("class_type") == "RIFE VFI" for sp_ in wf.values())
    has_film = any(isinstance(sp_, dict) and sp_.get("class_type") == "FILM VFI" for sp_ in wf.values())

    # Формируем лесенку попыток для выживания на 8 ГБ GPU:
    #   1) штатный размер (при >=1.8 MP уже поджимаем clear_cache);
    #   2) после /free: RIFE -> fp16 + scale_factor=0.5, FILM -> повтор после очистки VRAM;
    #   3) если всё ещё OOM и сторона >1280 (напр. 1080x1920) -> 720x1280 + возврат к исходному размеру;
    #   4) если и это OOM и сторона >960 -> 540x960 + возврат к исходному размеру.
    attempts = [{"mode": "tight" if pixels >= 1800000 else "normal", "max_side": None, "free_first": False}]
    attempts.append({"mode": "oom_retry", "max_side": None, "free_first": True})
    if max(in_w, in_h) > 1280 and (has_film or has_rife):
        attempts.append({"mode": "oom_retry", "max_side": 1280, "free_first": True})
    if max(in_w, in_h) > 960 and (has_film or has_rife):
        attempts.append({"mode": "oom_retry", "max_side": 960, "free_first": True})

    staged_files = []
    try:
        last_oom_exc = None
        for att_idx, att in enumerate(attempts):
            if att["free_first"]:
                comfy_free_memory(comfy_url)
            cur_a, cur_b = local_a, local_b
            cur_name_a, cur_name_b = name_a, name_b
            scaled_back_to = None
            if att["max_side"] and in_w > 0 and in_h > 0:
                sw, sh = _scale_dims_to_max_side(in_w, in_h, att["max_side"])
                if (sw, sh) != (in_w, in_h):
                    scaled_a = os.path.join(workdir, "stage_low%d_%s" % (att["max_side"], name_a))
                    scaled_b = os.path.join(workdir, "stage_low%d_%s" % (att["max_side"], name_b))
                    for src_in, dst_out in ((local_a, scaled_a), (local_b, scaled_b)):
                        run([
                            "ffmpeg", "-y", "-v", "error", "-i", src_in,
                            "-vf", "scale=%d:%d:flags=lanczos" % (sw, sh),
                            "-map", "0:v:0", "-map", "0:a?",
                            "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                            "-c:a", "copy", dst_out,
                        ])
                    cur_a, cur_b = scaled_a, scaled_b
                    cur_name_a = "low%d_%s" % (att["max_side"], name_a)
                    cur_name_b = "low%d_%s" % (att["max_side"], name_b)
                    scaled_back_to = (in_w, in_h)
                    print(_msg(
                        "  seam VRAM recovery: retrying at %dx%d (will restore %dx%d)..." % (sw, sh, in_w, in_h),
                        "  восстановление при нехватке VRAM: повторяю стык в %dx%d (с возвратом к %dx%d)..." % (sw, sh, in_w, in_h),
                    ), flush=True)

            remote_a, path_a = comfy_stage_input(cur_a, cur_name_a, comfy_input=comfy_input, comfy_url=comfy_url)
            if path_a and path_a not in staged_files:
                staged_files.append(path_a)
            remote_b, path_b = comfy_stage_input(cur_b, cur_name_b, comfy_input=comfy_input, comfy_url=comfy_url)
            if path_b and path_b not in staged_files:
                staged_files.append(path_b)

            prompt = copy.deepcopy(wf)
            loaders = [nid for nid, s in prompt.items() if s.get("class_type") == "VHS_LoadVideo"]
            loaders.sort(key=lambda x: int(x))
            prompt[loaders[0]]["inputs"]["video"] = remote_a
            prompt[loaders[1]]["inputs"]["video"] = remote_b
            if fps:
                for nid in loaders:
                    prompt[nid]["inputs"]["force_rate"] = fps

            for nid, spec in prompt.items():
                if spec.get("class_type") == "TransitionMask+":
                    src_ref = spec["inputs"].get("frames")
                    if isinstance(src_ref, list) and len(src_ref) == 2:
                        k_node = prompt.get(str(src_ref[0]))
                        if k_node and k_node.get("class_type", "").startswith("SimpleMathInt"):
                            k_node["inputs"]["value"] = seam_frames

            if multiplier:
                if not set_vfi_multiplier(prompt, multiplier):
                    raise RuntimeError(_msg(
                        "failed to set VFI multiplier in workflow",
                        "не удалось задать множитель интерполятора в воркфлоу",
                    ))
            if att["mode"] in ("tight", "oom_retry"):
                _patch_vfi_low_vram(prompt, mode=att["mode"])

            try:
                out_name, out_subfolder, out_type = comfy_submit_and_wait(
                    prompt, comfy_url, timeout=timeout, label="seam",
                )
            except Exception as exc:
                if is_cuda_oom_error(exc) and att_idx + 1 < len(attempts):
                    last_oom_exc = exc
                    print(_msg(
                        "  seam VRAM OOM on attempt %d -> freeing ComfyUI VRAM and retrying with lighter profile..." % (att_idx + 1),
                        "  нехватка VRAM на стыке (попытка %d) -> очищаю VRAM ComfyUI и повторяю в облегчённом режиме..." % (att_idx + 1),
                    ), flush=True)
                    continue
                raise

            q = "/view?filename=%s&subfolder=%s&type=%s" % (
                urllib.parse.quote(out_name), urllib.parse.quote(out_subfolder), urllib.parse.quote(out_type))
            try:
                blob = comfy_get_bytes(comfy_url, q)
            except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
                raise ComfyUIError(
                    _msg(
                        "ComfyUI unreachable while downloading [seam] result %s (%s)" % (out_name, exc),
                        "ComfyUI недоступен при скачивании результата [seam] %s (%s)" % (out_name, exc),
                    ),
                    reason="server_down",
                    stage="seam",
                    detail=str(exc),
                ) from exc
            out = os.path.join(workdir, "seam_%s.mp4" % os.path.splitext(out_name)[0])
            if scaled_back_to:
                raw_low = os.path.join(workdir, "seam_raw_low%d_%s.mp4" % (att["max_side"], os.path.splitext(out_name)[0]))
                with open(raw_low, "wb") as f:
                    f.write(blob)
                rw, rh = scaled_back_to
                run([
                    "ffmpeg", "-y", "-v", "error", "-i", raw_low,
                    "-vf", "scale=%d:%d:flags=lanczos,unsharp=3:3:0.35" % (rw, rh),
                    "-map", "0:v:0", "-map", "0:a?",
                    "-c:v", "libx264", "-crf", "15", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-c:a", "copy", out,
                ])
            else:
                with open(out, "wb") as f:
                    f.write(blob)
            if cache_name:
                _cache_store(cache_dir, cache_name, out)
            return out
        if last_oom_exc is not None:
            raise last_oom_exc
    finally:
        if not keep_temp:
            for sp in staged_files:
                try:
                    if os.path.exists(sp):
                        os.remove(sp)
                except OSError:
                    pass


def comfy_run_workflow(base_workflow, comfy_url, workdir, patch, timeout=3600, tag="rife", label=None):
    """Отправляет API-воркфлоу в ComfyUI и забирает результат (путь к локальному файлу).

    patch - что подменить в промпте:
      video          имя файла в папке ComfyUI/input;
      force_rate     частота кадров, которую считать у загруженного ролика;
      multiplier     множитель RIFE (M);
      frame_rate     fps на выходе VHS_VideoCombine;
      filename_prefix префикс имени результата."""
    prompt = copy.deepcopy(base_workflow)
    for nid, spec in prompt.items():
        ct = spec.get("class_type")
        ins = spec.setdefault("inputs", {})
        if ct == "VHS_LoadVideo":
            if "video" in patch:
                ins["video"] = patch["video"]
                ins["frame_load_cap"] = 0
                ins["skip_first_frames"] = 0
            if "force_rate" in patch:
                ins["force_rate"] = patch["force_rate"]
        elif ct in ("RIFE VFI", "FILM VFI"):
            if "multiplier" in patch:
                ins["multiplier"] = patch["multiplier"]
        elif ct == "VHS_VideoCombine":
            if "frame_rate" in patch:
                ins["frame_rate"] = patch["frame_rate"]
            if "filename_prefix" in patch:
                ins["filename_prefix"] = patch["filename_prefix"]

    stage_label = label or tag
    out_name, out_subfolder, out_type = comfy_submit_and_wait(
        prompt, comfy_url, timeout=timeout, label=stage_label,
    )
    q = "/view?filename=%s&subfolder=%s&type=%s" % (
        urllib.parse.quote(out_name), urllib.parse.quote(out_subfolder), urllib.parse.quote(out_type))
    try:
        blob = comfy_get_bytes(comfy_url, q)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        raise ComfyUIError(
            _msg(
                "ComfyUI unreachable while downloading [%s] result %s (%s)" % (stage_label, out_name, exc),
                "ComfyUI недоступен при скачивании результата [%s] %s (%s)" % (stage_label, out_name, exc),
            ),
            reason="server_down",
            stage=stage_label,
            detail=str(exc),
        ) from exc
    out = os.path.join(workdir, "%s_%s.mp4" % (tag, os.path.splitext(out_name)[0]))
    with open(out, "wb") as f:
        f.write(blob)
    return out


def run_rife_interpolation(comfy_url, workflow_path, comfy_input, src, src_fps, multiplier,
                           chunk_frames, workdir, timeout=3600, keep_temp=False,
                           backend="rife", cache_dir=None):
    """Интерполирует кадры ролика через RIFE или FILM в ComfyUI, по чанкам.

    Ролик режется на куски по chunk_frames кадров (с перекрытием в 1 кадр), каждый кусок
    считается отдельным промптом - так RAM держится в узких рамках (VFI на всём клипе
    ест память линейно от числа кадров, как в воркфлоу v2).
    Контракт VFI: из n кадров при multiplier M выходит (n-1)*M + 1 кадров,
    исходный кадр i стоит на позиции i*M.
    Возвращает путь к файлу с интерполированными кадрами (fps = multiplier * src_fps)."""
    cache_name = None
    if cache_dir:
        key_payload = json.dumps({
            "v": 1,
            "backend": backend,
            "wf": _sha256_file(workflow_path),
            "src": _sha256_file(src),
            "src_fps": round(float(src_fps), 4),
            "mult": int(multiplier),
            "chunk": int(chunk_frames),
        }, sort_keys=True).encode("utf-8")
        cache_name = "fps_%s_%s.mp4" % (backend, hashlib.sha256(key_payload).hexdigest()[:24])
        cached_out = os.path.join(workdir, "cached_%s" % cache_name)
        if _cache_fetch(cache_dir, cache_name, cached_out):
            print(_msg("  cache hit (%s fps): %s" % (backend, cache_name),
                       "  кэш (%s fps): %s" % (backend, cache_name)))
            return cached_out

    n = count_frames(src)
    if n < 2:
        raise RuntimeError("мало кадров для интерполяции: %s" % src)
    with open(workflow_path, encoding="utf-8") as f:
        base_wf = json.load(f)
    out_fps = multiplier * src_fps
    try:
        src_info = ffprobe(src)
        in_w = int(src_info.get("width") or 0)
        in_h = int(src_info.get("height") or 0)
    except Exception:
        in_w, in_h = 0, 0
    low_vram_rife = False
    film_max_side = None
    if in_w * in_h >= 1800000:
        _patch_vfi_low_vram(base_wf, mode="tight")

    parts = []
    s = 0
    staged_chunks = []
    try:
      while True:
        e = min(s + chunk_frames - 1, n - 1)          # последний кадр чанка, включительно
        length = e - s + 1
        chunk_file = os.path.join(workdir, "chunk_%05d.mp4" % s)
        trim_video(src, chunk_file, s, length, src_fps)
        cur_chunk = chunk_file
        cur_name = "%s_chunk_%05d_%05d.mp4" % (backend, s, e)
        scaled_restore = None
        if film_max_side and in_w > 0 and in_h > 0:
            sw, sh = _scale_dims_to_max_side(in_w, in_h, film_max_side)
            if (sw, sh) != (in_w, in_h):
                low_chunk = os.path.join(workdir, "chunk_low%d_%05d.mp4" % (film_max_side, s))
                run([
                    "ffmpeg", "-y", "-v", "error", "-i", chunk_file,
                    "-vf", "scale=%d:%d:flags=lanczos" % (sw, sh),
                    "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    low_chunk,
                ])
                cur_chunk = low_chunk
                cur_name = "%s_chunk_low%d_%05d_%05d.mp4" % (backend, film_max_side, s, e)
                scaled_restore = (in_w, in_h)

        remote_name, staged_p = comfy_stage_input(cur_chunk, cur_name, comfy_input=comfy_input, comfy_url=comfy_url)
        if staged_p:
            staged_chunks.append(staged_p)
        try:
            res = comfy_run_workflow(base_wf, comfy_url, workdir,
                                     {"video": remote_name, "force_rate": src_fps,
                                      "multiplier": multiplier, "frame_rate": out_fps,
                                      "filename_prefix": "%s_fps" % backend},
                                     timeout=timeout, tag="%s_chunk" % backend,
                                     label="%s fps %d..%d/%d" % (backend, s, e, n - 1))
        except Exception as exc:
            if is_cuda_oom_error(exc):
                comfy_free_memory(comfy_url)
                if chunk_frames > 4:
                    chunk_frames = max(4, chunk_frames // 2)
                    print(_msg(
                        "  %s VRAM OOM -> freeing VRAM and shrinking chunk_frames=%d, retrying..." % (backend, chunk_frames),
                        "  нехватка VRAM в %s -> очищаю VRAM, уменьшаю чанк до %d кадров и повторяю..." % (backend, chunk_frames),
                    ), flush=True)
                    continue
                if backend == "rife" and not low_vram_rife:
                    low_vram_rife = True
                    _patch_vfi_low_vram(base_wf, mode="oom_retry")
                    print(_msg(
                        "  RIFE VRAM OOM -> switching to float16 + scale_factor=0.5, retrying...",
                        "  нехватка VRAM в RIFE -> включаю float16 + scale_factor=0.5 и повторяю...",
                    ), flush=True)
                    continue
                if backend == "film" and max(in_w, in_h) > 1280 and film_max_side is None:
                    film_max_side = 1280
                    print(_msg(
                        "  FILM VRAM OOM -> retrying FPS chunk at max side 1280 and restoring %dx%d..." % (in_w, in_h),
                        "  нехватка VRAM в FILM -> повторяю чанк FPS при макс. стороне 1280 с возвратом к %dx%d..." % (in_w, in_h),
                    ), flush=True)
                    continue
                if backend == "film" and max(in_w, in_h) > 960 and film_max_side != 960:
                    film_max_side = 960
                    print(_msg(
                        "  FILM VRAM OOM -> retrying FPS chunk at max side 960 and restoring %dx%d..." % (in_w, in_h),
                        "  нехватка VRAM в FILM -> повторяю чанк FPS при макс. стороне 960 с возвратом к %dx%d..." % (in_w, in_h),
                    ), flush=True)
                    continue
            raise
        if scaled_restore:
            rw, rh = scaled_restore
            res_hi = os.path.join(workdir, "chunk_hi_%05d.mp4" % s)
            run([
                "ffmpeg", "-y", "-v", "error", "-i", res,
                "-vf", "scale=%d:%d:flags=lanczos,unsharp=3:3:0.35" % (rw, rh),
                "-c:v", "libx264", "-crf", "15", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                res_hi,
            ])
            res = res_hi
        got = count_frames(res)
        want = (length - 1) * multiplier + 1
        if got != want:
            raise RuntimeError("ComfyUI вернул %d кадров вместо %d (чанк %d..%d)"
                               % (got, want, s, e))
        # последний чанк отдаёт все кадры, остальные - без хвоста (его отдаст следующий чанк)
        keep = want if e >= n - 1 else (length - 1) * multiplier
        part = os.path.join(workdir, "chunk_out_%05d.mp4" % s)
        trim_video(res, part, 0, keep, out_fps)
        parts.append(part)
        if e >= n - 1:
            break
        s = e          # следующий чанк начинается с последнего кадра этого - перекрытие 1 кадр
    finally:
        if not keep_temp:
            for sp in staged_chunks:
                try:
                    if os.path.exists(sp):
                        os.remove(sp)
                except OSError:
                    pass
    joined = os.path.join(workdir, "%s_interp_raw.mp4" % backend)
    concat_files(parts, joined, "video")
    # VFI отдаёт (n-1)*M+1 кадров, поэтому последний кадр живёт на (M-1)/(M*fps) короче.
    # Доставляем этот хвост копией последнего кадра, чтобы таймлайн не сдвинулся.
    tail = (multiplier - 1) / (multiplier * src_fps)
    out = os.path.join(workdir, "%s_interp_%s.mp4" % (backend, os.path.splitext(os.path.basename(src))[0]))
    run(["ffmpeg", "-y", "-v", "error", "-i", joined,
         "-vf", "tpad=stop_mode=clone:stop_duration=%.6f" % tail,
         "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", out])
    if cache_name:
        _cache_store(cache_dir, cache_name, out)
    return out


def run_propainter_outpaint(comfy_url, workflow_path, comfy_input, src,
                            target_w, target_h, src_w, src_h, src_fps, workdir,
                            src_range=None, timeout=None, keep_temp=False, cache_dir=None):
    """Расширяет несовпадающий по пропорциям клип до target_w x target_h через ProPainterOutpaint в ComfyUI."""
    st = _clip_fit_stats(src_w, src_h, target_w, target_h)
    in_w, in_h = int(st["in_w"]), int(st["in_h"])
    w_scale = max(1.0, round(target_w / float(in_w), 4))
    h_scale = max(1.0, round(target_h / float(in_h), 4))

    cache_name = None
    if cache_dir:
        key_payload = json.dumps({
            "v": 1,
            "wf": _sha256_file(workflow_path),
            "src": _sha256_file(src),
            "src_range": list(src_range) if src_range else None,
            "in_w": in_w, "in_h": in_h,
            "tw": int(target_w), "th": int(target_h),
            "fps": round(float(src_fps), 4),
        }, sort_keys=True).encode("utf-8")
        cache_name = "outpaint_%s.mp4" % hashlib.sha256(key_payload).hexdigest()[:24]
        cached_out = os.path.join(workdir, "cached_%s" % cache_name)
        if _cache_fetch(cache_dir, cache_name, cached_out):
            print(_msg("  cache hit (outpaint): %s" % cache_name,
                       "  кэш (outpaint): %s" % cache_name))
            return cached_out

    with open(workflow_path, encoding="utf-8") as f:
        base_wf = json.load(f)
    prompt = copy.deepcopy(base_wf)

    prep = src
    if src_range:
        prep = os.path.join(workdir, "outpaint_trim_%s.mp4" % uuid.uuid4().hex[:8])
        trim_video(src, prep, src_range[0], src_range[1] - src_range[0], src_fps)

    remote_name = "outpaint_in_%s_%s.mp4" % (
        os.path.splitext(os.path.basename(src))[0][:18], uuid.uuid4().hex[:8]
    )
    staged_path = None
    try:
        rname, staged_path = comfy_stage_input(prep, remote_name, comfy_input=comfy_input, comfy_url=comfy_url)
        for _nid, spec in prompt.items():
            ct = spec.get("class_type")
            ins = spec.setdefault("inputs", {})
            if ct == "VHS_LoadVideo":
                ins["video"] = rname
                ins["force_rate"] = src_fps
                ins["frame_load_cap"] = 0
                ins["skip_first_frames"] = 0
            elif ct in ("ProPainterOutpaint", "ProPainterOutpaintOffload"):
                if "width" in ins or "height" in ins:
                    ins["width"] = in_w
                    ins["height"] = in_h
                if "width_scale" in ins:
                    ins["width_scale"] = w_scale
                elif "scale_w" in ins:
                    ins["scale_w"] = w_scale
                if "height_scale" in ins:
                    ins["height_scale"] = h_scale
                elif "scale_h" in ins:
                    ins["scale_h"] = h_scale
            elif ct == "VHS_VideoCombine":
                ins["frame_rate"] = src_fps
                ins["filename_prefix"] = "propainter_outpaint"

        eff_timeout = timeout if timeout is not None else max(3600, count_frames(prep) * 15)
        raw_out = comfy_run_workflow(prompt, comfy_url, workdir, {}, timeout=eff_timeout, tag="outpaint", label="outpaint (%s)" % os.path.basename(src))
    finally:
        if not keep_temp and staged_path:
            try:
                if os.path.exists(staged_path):
                    os.remove(staged_path)
            except OSError:
                pass

    # ProPainter может выровнять выход кратно 8 — подгоняем точно под target_w x target_h
    out_info = ffprobe(raw_out)
    final_out = raw_out
    if (out_info.get("width"), out_info.get("height")) != (target_w, target_h):
        final_out = os.path.join(workdir, "outpaint_exact_%s.mp4" % uuid.uuid4().hex[:8])
        run([
            "ffmpeg", "-y", "-v", "error", "-i", raw_out,
            "-vf", "scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,setsar=1"
            % (target_w, target_h, target_w, target_h),
            "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", final_out,
        ])
    if cache_name:
        _cache_store(cache_dir, cache_name, final_out)
    return final_out


def _estimate_clip_edge_score(src, src_range=None):
    """Оценивает локальную резкость клипа по сэмплам кадров (средний градиент 0..255)."""
    try:
        vf = []
        if src_range:
            vf.append("select=between(n\\,%d\\,%d),setpts=N/FRAME_RATE/TB" % (src_range[0], src_range[1] - 1))
        vf.append("scale=160:160:flags=bilinear,format=gray")
        cmd = [
            "ffmpeg", "-v", "error", "-i", src,
            "-vf", ",".join(vf),
            "-frames:v", "3", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    w, h = 160, 160
    frame_bytes = w * h
    if len(raw) < frame_bytes:
        return None
    n_f = min(3, len(raw) // frame_bytes)
    total = 0.0
    cnt = 0
    for fi in range(n_f):
        off = fi * frame_bytes
        for y in range(2, h - 1, 2):
            row = off + y * w
            prev_row = off + (y - 1) * w
            for x in range(2, w - 1, 2):
                c = raw[row + x]
                total += abs(c - raw[row + x - 1]) + abs(c - raw[prev_row + x])
                cnt += 1
    return (total / float(cnt)) if cnt > 0 else None


def compute_auto_rcas(src_w, src_h, target_w, target_h, backend="seedvr2", edge_score=None):
    """Авто-подбор силы RCAS (sharpen_strength) от коэффициента апскейла, движка и резкости исходника."""
    if backend == "cpu":
        return 0.0
    sx = float(target_w) / float(max(1, src_w))
    sy = float(target_h) / float(max(1, src_h))
    scale = max(sx, sy, 1.0)
    if backend == "seedvr2":
        if scale <= 1.2:
            base = 0.15
        elif scale <= 1.6:
            base = 0.20
        else:
            base = 0.25
    else:  # cpu_cas
        if scale <= 1.2:
            base = 0.18
        elif scale <= 1.6:
            base = 0.26
        else:
            base = 0.34
    if edge_score is not None:
        if edge_score < 6.0:
            base += 0.05
        elif edge_score > 14.0:
            base -= 0.05
    return round(max(0.08, min(0.45, base)), 2)


def resolve_rcas_strength(rcas_arg, src, src_w, src_h, target_w, target_h, backend="seedvr2", src_range=None):
    """Возвращает числовую силу RCAS/CAS из --rcas auto|<float>."""
    if backend == "cpu":
        return 0.0
    if rcas_arg is None or str(rcas_arg).strip().lower() == "auto":
        score = _estimate_clip_edge_score(src, src_range=src_range)
        return compute_auto_rcas(src_w, src_h, target_w, target_h, backend=backend, edge_score=score)
    try:
        val = float(str(rcas_arg).replace(",", "."))
    except ValueError:
        raise SystemExit(_msg(
            "Invalid --rcas value: %r (expected 'auto' or float 0.0..2.0)" % (rcas_arg,),
            "Некорректное значение --rcas: %r (ожидается 'auto' или число 0.0..2.0)" % (rcas_arg,),
        ))
    return round(max(0.0, min(2.0, val)), 3)


def _standard_upscale_tiers(src_w, src_h):
    """Возвращает стандартные целевые разрешения [(w, h, label), ...] для ориентации ролика."""
    sw = max(16, int(src_w or 720))
    sh = max(16, int(src_h or 1280))
    src_ar = sw / float(sh)
    if sh > sw:
        # Вертикальные стандарты: 9:16 и ближе к 3:4 / 4:5 (если клип шире)
        pools = {
            720: [(720, 1280, "720p"), (720, 960, "720p 3:4")],
            1080: [(1080, 1920, "1080p"), (1080, 1440, "1080p 3:4"), (1080, 1350, "1080p 4:5")],
            1440: [(1440, 2560, "1440p 2K"), (1440, 1920, "1440p 3:4")],
            2160: [(2160, 3840, "2160p 4K"), (2160, 2880, "2160p 3:4")],
        }
    elif sw > sh:
        pools = {
            720: [(1280, 720, "720p"), (960, 720, "720p 4:3")],
            1080: [(1920, 1080, "1080p"), (1440, 1080, "1080p 4:3")],
            1440: [(2560, 1440, "1440p 2K"), (1920, 1440, "1440p 4:3")],
            2160: [(3840, 2160, "2160p 4K"), (2880, 2160, "2160p 4:3")],
        }
    else:
        pools = {
            720: [(720, 720, "720p 1:1")],
            1080: [(1080, 1080, "1080p 1:1")],
            1440: [(1440, 1440, "1440p 1:1")],
            2160: [(2160, 2160, "2160p 1:1")],
        }
    out = {}
    for tier, cands in pools.items():
        best = min(cands, key=lambda c: abs((c[0] / float(c[1])) - src_ar))
        out[tier] = best
    return out


def _default_upscale_size(src_w, src_h):
    """Ближайшее стандартное целевое разрешение для команды upscale (напр. 720x1310 -> 1080x1920)."""
    sw = max(16, int(src_w or 720))
    sh = max(16, int(src_h or 1280))
    min_d = min(sw, sh)
    tiers = _standard_upscale_tiers(sw, sh)
    if min_d < 640:
        tier = 720
    elif min_d < 1080:
        tier = 1080
    elif min_d < 1440:
        tier = 1440
    else:
        tier = 2160
    tw, th, _ = tiers[tier]
    return tw, th


def run_upscale_clip(comfy_url, backend, workflow_path, comfy_input, src,
                     target_w, target_h, src_w, src_h, src_fps, workdir,
                     fit="pad", crop_anchor="center", rcas_strength=0.20,
                     src_range=None, timeout=None, keep_temp=False, cache_dir=None):
    """Апскейлит клип до target_w x target_h (или пропорционально перед pad/blur/outpaint)."""
    st = _clip_fit_stats(src_w, src_h, target_w, target_h)
    aspect_mode = fit if fit in ("stretch", "crop") else "native"
    if aspect_mode in ("stretch", "crop") and st["pad_gap"] >= 2:
        pre_scale = min(src_w / float(target_w), src_h / float(target_h), 1.0)
        pre_w = max(16, int(round(target_w * pre_scale / 2.0)) * 2)
        pre_h = max(16, int(round(target_h * pre_scale / 2.0)) * 2)
        up_tw, up_th = int(target_w), int(target_h)
    elif fit in ("pad", "blur", "outpaint"):
        scale_up = min(target_w / float(max(1, src_w)), target_h / float(max(1, src_h)))
        if backend not in ("cpu", "cpu_cas") and scale_up < 1.0:
            scale_up = 1.0
        up_tw = max(16, int(round(src_w * scale_up / 2.0)) * 2)
        up_th = max(16, int(round(src_h * scale_up / 2.0)) * 2)
        pre_w, pre_h = int(src_w), int(src_h)
    else:
        pre_w, pre_h = int(src_w), int(src_h)
        up_tw, up_th = int(target_w), int(target_h)

    wf_hash = _sha256_file(workflow_path) if (workflow_path and os.path.exists(workflow_path)) else None
    cache_name = None
    if cache_dir:
        key_payload = json.dumps({
            "v": 1,
            "backend": backend,
            "wf": wf_hash,
            "src": _sha256_file(src),
            "src_range": list(src_range) if src_range else None,
            "fit": fit,
            "anchor": crop_anchor,
            "tw": up_tw,
            "th": up_th,
            "fps": round(float(src_fps), 4),
            "rcas": round(float(rcas_strength), 3),
        }, sort_keys=True).encode("utf-8")
        cache_name = "upscale_%s_%s.mp4" % (backend, hashlib.sha256(key_payload).hexdigest()[:24])
        cached_out = os.path.join(workdir, "cached_%s" % cache_name)
        if _cache_fetch(cache_dir, cache_name, cached_out):
            print(_msg("  cache hit (%s upscale): %s" % (backend, cache_name),
                       "  кэш (%s upscale): %s" % (backend, cache_name)))
            return cached_out, up_tw, up_th

    prep = src
    if src_range or (aspect_mode in ("stretch", "crop") and (pre_w, pre_h) != (src_w, src_h)):
        prep = os.path.join(workdir, "upscale_prep_%s.mp4" % uuid.uuid4().hex[:8])
        parts = []
        if src_range:
            parts.append("select=between(n\\,%d\\,%d),setpts=N/FRAME_RATE/TB" % (src_range[0], src_range[1] - 1))
        if aspect_mode in ("stretch", "crop"):
            parts.append(_fit_vf_expr(pre_w, pre_h, fit=aspect_mode, crop_anchor=crop_anchor))
        parts.append("fps=%s" % src_fps)
        run(["ffmpeg", "-y", "-v", "error", "-i", src, "-an", "-vf", ",".join(parts),
             "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", prep])

    if backend in ("cpu", "cpu_cas"):
        out_cpu = os.path.join(workdir, "upscale_%s_%s.mp4" % (backend, uuid.uuid4().hex[:8]))
        vf_parts = ["scale=%d:%d:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1" % (up_tw, up_th)]
        if backend == "cpu_cas" and float(rcas_strength) > 1e-4:
            vf_parts.append("cas=strength=%.3f" % max(0.0, min(1.0, float(rcas_strength))))
        run(["ffmpeg", "-y", "-v", "error", "-i", prep, "-an", "-vf", ",".join(vf_parts),
             "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out_cpu])
        if cache_name:
            _cache_store(cache_dir, cache_name, out_cpu)
        return out_cpu, up_tw, up_th

    if not workflow_path or not os.path.exists(workflow_path):
        raise SystemExit(_msg(
            "Upscale workflow not found: %s" % workflow_path,
            "Не найден воркфлоу апскейла: %s" % workflow_path,
        ))

    comfy_src = prep

    with open(workflow_path, encoding="utf-8") as f:
        base_wf = json.load(f)
    prompt = copy.deepcopy(base_wf)

    remote_name = "upscale_in_%s_%s.mp4" % (
        os.path.splitext(os.path.basename(src))[0][:18], uuid.uuid4().hex[:8]
    )
    staged_path = None
    try:
        rname, staged_path = comfy_stage_input(comfy_src, remote_name, comfy_input=comfy_input, comfy_url=comfy_url)
        for _nid, spec in prompt.items():
            ct = spec.get("class_type")
            ins = spec.setdefault("inputs", {})
            if ct == "VHS_LoadVideo":
                ins["video"] = rname
                ins["force_rate"] = src_fps
                ins["frame_load_cap"] = 0
                ins["skip_first_frames"] = 0
            elif ct in ("SeedVR2VideoUpscaler", "SeedVR2VideoUpscalerOffload"):
                ins["resolution"] = min(up_tw, up_th)
                ins["max_resolution"] = max(up_tw, up_th)
                if "sharpen_strength" in ins or ct == "SeedVR2VideoUpscalerOffload":
                    ins["sharpen_strength"] = float(rcas_strength)
            elif ct == "VHS_VideoCombine":
                ins["frame_rate"] = src_fps
                ins["filename_prefix"] = "seedvr2_upscale"

        eff_timeout = timeout if timeout is not None else max(3600, count_frames(comfy_src) * 18)
        raw_out = comfy_run_workflow(
            prompt, comfy_url, workdir, {},
            timeout=eff_timeout, tag="upscale",
            label="%s (%s, rcas=%.2f)" % (backend, os.path.basename(src), float(rcas_strength)),
        )
    finally:
        if not keep_temp and staged_path:
            try:
                if os.path.exists(staged_path):
                    os.remove(staged_path)
            except OSError:
                pass

    out_info = ffprobe(raw_out)
    final_out = raw_out
    if (out_info.get("width"), out_info.get("height")) != (up_tw, up_th):
        final_out = os.path.join(workdir, "upscale_exact_%s.mp4" % uuid.uuid4().hex[:8])
        run([
            "ffmpeg", "-y", "-v", "error", "-i", raw_out,
            "-vf", "scale=%d:%d:flags=lanczos+accurate_rnd+full_chroma_int,setsar=1" % (up_tw, up_th),
            "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", final_out,
        ])
    if cache_name:
        _cache_store(cache_dir, cache_name, final_out)
    return final_out, up_tw, up_th


def pad_tail(src, dst, src_fps):
    """Добавляет копию последнего кадра в конец ролика.

    Нужно перед minterpolate: он теряет последний кадр исходника вместе с его
    хвостом, а последний кадр ролика в цепочке "first and last image" - это кадр
    стыка, он должен остаться на месте."""
    run(["ffmpeg", "-y", "-v", "error", "-i", src,
         "-vf", "tpad=stop_mode=clone:stop_duration=%.6f" % (1.0 / src_fps),
         "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", dst])
    return dst


def keep_last_frame(norm, src, tmp, idx, width, height, fps, fit="pad", crop_anchor="center"):
    """При понижении fps фильтр ffmpeg может выбросить последний кадр ролика,
    а в цепочке "first and last image" последний кадр - это и есть кадр стыка.

    Проверяем, совпал ли последний кадр нормализованного ролика с последним кадром
    исходника, и если нет - ставим исходный кадр на место."""
    nf = count_frames(norm)
    if nf < 2:
        return norm
    try:
        ns = count_frames(src)
        a = frame_raw(src, ns - 1, width, height, scale_to=(width, height))
        b = frame_raw(norm, nf - 1, width, height)
        if compare_frames(a, b)["mae"] < 1.0:
            return norm
    except Exception:
        return norm
    last = os.path.join(tmp, "lastframe_%02d.mp4" % idx)
    run(["ffmpeg", "-y", "-v", "error", "-i", src,
         "-vf", "select=eq(n\\,%d),%s"
         % (count_frames(src) - 1, _fit_vf_expr(width, height, fit=fit, crop_anchor=crop_anchor)),
         "-frames:v", "1", "-r", "%.6f" % fps,
         "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", last])
    head = os.path.join(tmp, "head_%02d.mp4" % idx)
    trim_video(norm, head, 0, nf - 1, fps)
    out_path = os.path.join(tmp, "normfix_%02d.mp4" % idx)
    concat_files([head, last], out_path, "video")
    return out_path


def ensure_frames(path, expected, fps):
    """Доводит ролик до точного числа кадров.

    Некоторые фильтры (например minterpolate) отдают на 1-3 кадра меньше нужного:
    последний кадр тогда не "доживает" свою длительность и стык съезжает.
    Нехватка добивается копией последнего кадра, избыток - обрезается."""
    got = count_frames(path)
    if got == expected:
        return path
    out_path = os.path.splitext(path)[0] + "_exact.mp4"
    if got > expected:
        trim_video(path, out_path, 0, expected, fps)
        return out_path
    tail = (expected - got) / float(fps)
    run(["ffmpeg", "-y", "-v", "error", "-i", path,
         "-vf", "tpad=stop_mode=clone:stop_duration=%.6f" % tail,
         "-frames:v", str(expected), "-r", "%.6f" % fps,
         "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", out_path])
    return out_path


def pick_fps(infos, args):
    """Целевая частота кадров: --fps важнее всего, иначе по --fps-pick."""
    if args.fps:
        return float(args.fps)
    vals = [i.get("fps") or 0.0 for i in infos]
    vals = [v for v in vals if v > 0]
    if not vals:
        return 30.0
    if args.fps_pick == "lowest":
        return min(vals)
    if args.fps_pick == "highest":
        return max(vals)
    return infos[0].get("fps") or vals[0]


def _parse_wh_text(raw):
    m = re.match(r"^\s*(\d+)\s*[xXхХ×*:\s]\s*(\d+)\s*$", raw or "")
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2))
    if w < 16 or h < 16:
        return None
    ew = max(16, (w // 2) * 2)
    eh = max(16, (h // 2) * 2)
    return (ew, eh, (ew != w or eh != h))


def _format_fps_token(fps):
    if abs(fps - round(fps)) < 1e-3:
        return "%d" % int(round(fps))
    return ("%.3f" % fps).rstrip("0").rstrip(".")


def _input_with_prefill(prompt_text, prefill_text=""):
    """Запрашивает ввод; в живом TTY с readline подставляет значение для редактирования."""
    if prefill_text and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            import readline
            def _hook():
                readline.insert_text(prefill_text)
                readline.redisplay()
            readline.set_startup_hook(_hook)
            try:
                return input(prompt_text)
            finally:
                readline.set_startup_hook()
        except Exception:
            pass
    return input(prompt_text)


def _prompt_fit_menu(src_w, src_h, width, height, args, here, lang="en", def_key=None):
    """Интерактивный выбор способа вписывания/обрезки fit (1..7)."""
    st = _clip_fit_stats(src_w, src_h, width, height)
    max_gap = st["pad_gap"]
    max_loss = st["crop_loss_pct"]
    max_cut = st["crop_cut"]
    max_stretch = st.get("stretch_pct", 0.0)
    if def_key is None:
        if max_stretch <= 5.0:
            def_key = "stretch"
        elif max_loss <= 8.0:
            def_key = "center"
        else:
            def_key = "blur"
    print(_tr(
        lang,
        "Aspect ratios differ (pad bars up to %d px, crop ~%.1f%% / %d px, stretch ~%.1f%%) -> choose fit into %dx%d:"
        % (max_gap, max_loss, max_cut, max_stretch, width, height),
        "Пропорции различаются (полосы до %d px, обрезка ~%.1f%% / %d px, растяжение ~%.1f%%) -> выберите способ вписывания (fit) в %dx%d:"
        % (max_gap, max_loss, max_cut, max_stretch, width, height),
    ))
    print(_tr(
        lang,
        "  1) center             - crop symmetrically around center (no black bars)%s"
        % (" [default]" if def_key == "center" else ""),
        "  1) center             - обрезать симметрично по центру (без чёрных полос)%s"
        % (" [по умолч.]" if def_key == "center" else ""),
    ))
    print(_tr(
        lang,
        "  2) top                - anchor top/left, crop bottom/right (keep heads/top)",
        "  2) top                - прижать к верху/левому краю, подрезать снизу/справа",
    ))
    print(_tr(
        lang,
        "  3) bottom             - anchor bottom/right, crop top/left (trim top)",
        "  3) bottom             - прижать к низу/правому краю, подрезать сверху/слева",
    ))
    print(_tr(
        lang,
        "  4) blur               - blurred zoom background (no crop, no black bars)%s"
        % (" [default]" if def_key == "blur" else ""),
        "  4) blur               - размытый фон по краям (без обрезки и чёрных полос)%s"
        % (" [по умолч.]" if def_key == "blur" else ""),
    ))
    print(_tr(
        lang,
        "  5) ProPainterOutpaint - AI outpaint missing edges via ComfyUI (no crop, no bars)",
        "  5) ProPainterOutpaint - нейросетью дорисовать края через ComfyUI (без обрезки и полос)",
    ))
    print(_tr(
        lang,
        "  6) none               - keep full frame with black pad bars",
        "  6) none               - оставить весь кадр с чёрными полосами (pad)",
    ))
    print(_tr(
        lang,
        "  7) stretch            - stretch frame on CPU to %dx%d (distortion ~%.1f%%, no crop/bars)%s"
        % (width, height, max_stretch, " [default]" if def_key == "stretch" else ""),
        "  7) stretch            - растянуть кадр на CPU до %dx%d (искажение ~%.1f%%, без обрезки/полос)%s"
        % (width, height, max_stretch, " [по умолч.]" if def_key == "stretch" else ""),
    ))
    while True:
        try:
            fit_raw = input(_tr(
                lang,
                "Fit choice [1..7 or name, Enter=%s]: " % def_key,
                "Способ вписывания [1..7 или имя, Enter=%s]: " % def_key,
            )).strip().lower()
        except EOFError:
            fit_raw = def_key
            break_eof = True
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        else:
            break_eof = False
        if fit_raw == "":
            fit_raw = def_key
        if fit_raw in ("1", "center"):
            args.fit = "crop"
            args.crop_anchor = "center"
            return break_eof
        if fit_raw in ("2", "top"):
            args.fit = "crop"
            args.crop_anchor = "top"
            return break_eof
        if fit_raw in ("3", "bottom"):
            args.fit = "crop"
            args.crop_anchor = "bottom"
            return break_eof
        if fit_raw in ("4", "blur"):
            args.fit = "blur"
            args.crop_anchor = "center"
            return break_eof
        if fit_raw in ("5", "propainteroutpaint", "propainter", "outpaint"):
            args.fit = "outpaint"
            args.crop_anchor = "center"
            if not getattr(args, "outpaint_workflow", None):
                off_wf = os.path.join(here, "propainter_outpaint_offload_api.json")
                args.outpaint_workflow = off_wf if os.path.exists(off_wf) else os.path.join(here, "fit_outpaint_api.json")
            return break_eof
        if fit_raw in ("6", "none", "pad"):
            args.fit = "pad"
            args.crop_anchor = "center"
            return break_eof
        if fit_raw in ("7", "stretch"):
            args.fit = "stretch"
            args.crop_anchor = "center"
            return break_eof
        print(_tr(
            lang,
            "  Enter 1..7 or center / top / bottom / blur / outpaint / pad / stretch.",
            "  Введите 1..7 или center / top / bottom / blur / outpaint / pad / stretch.",
        ))


def _maybe_print_clip_overview(infos, args, lang="en"):
    """Выводит пронумерованный список входных роликов и их параметров перед началом диалога."""
    if not infos or len(infos) < 2 or getattr(args, "_clip_overview_printed", False):
        return
    args._clip_overview_printed = True
    idx_w = max(2, len(str(len(infos))))
    print("")
    print(_tr(
        lang,
        "Input clips (%d):" % len(infos),
        "Входные ролики (%d):" % len(infos),
    ))
    for idx, inf in enumerate(infos, 1):
        name = inf.get("name") or os.path.basename(inf.get("path") or "") or ("clip_%d" % idx)
        rw = int(inf.get("width") or 0)
        rh = int(inf.get("height") or 0)
        rfps = float(inf.get("fps") or 0.0)
        rdur = float(inf.get("duration") or 0.0)
        if rdur <= 0 and rfps > 0 and inf.get("frames"):
            rdur = float(inf["frames"]) / rfps
        if inf.get("has_video", True) and rw > 0 and rh > 0:
            print("  %*d) %s  (%dx%d, %.1ffps, %.1fs)" % (idx_w, idx, name, rw, rh, rfps, rdur))
        else:
            acodec = inf.get("audio_codec") or "audio"
            print("  %*d) %s  (%s, %.1fs)" % (idx_w, idx, name, acodec, rdur))


def _prompt_fps_down_menu(max_fps, fps, args, lang="en"):
    """Интерактивный выбор метода понижения FPS (optical / blend / drop)."""
    def_dn = getattr(args, "fps_down", "drop") or "drop"
    if def_dn not in ("optical", "blend", "drop"):
        def_dn = "drop"
    print(_tr(
        lang,
        "Target %s fps is lower than %s fps -> choose FPS downsampling method:"
        % (_format_fps_token(fps), _format_fps_token(max_fps)),
        "Целевой %s fps ниже %s fps -> выберите способ понижения FPS:"
        % (_format_fps_token(fps), _format_fps_token(max_fps)),
    ))
    print(_tr(
        lang,
        "  1) optical - motion-compensated optical flow (minterpolate bidir, slow)",
        "  1) optical - оптический по векторам движения (minterpolate bidir, медленно)",
    ))
    print(_tr(
        lang,
        "  2) blend   - blended frame-rate downsampling (framerate interp, smooth & fast)",
        "  2) blend   - смешанный (плавное смешение кадров framerate, быстрее)",
    ))
    print(_tr(
        lang,
        "  3) drop    - fast frame drop (no blending, default)",
        "  3) drop    - быстрый сброс лишних кадров (без смешивания, по умолч.)",
    ))
    while True:
        try:
            draw = input(_tr(lang, "FPS downsampling [1..3, Enter=%s]: " % def_dn,
                             "Понижение FPS [1..3, Enter=%s]: " % def_dn)).strip().lower()
        except EOFError:
            return True
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if draw == "":
            args.fps_down = def_dn
            return False
        if draw in ("1", "optical", "minterpolate"):
            args.fps_down = "optical"
            return False
        if draw in ("2", "blend", "framerate"):
            args.fps_down = "blend"
            return False
        if draw in ("3", "drop", "dup"):
            args.fps_down = "drop"
            return False
        print(_tr(lang, "  Enter 1 (optical), 2 (blend), or 3 (drop).",
                  "  Введите 1 (optical), 2 (blend) или 3 (drop)."))


def _prompt_fps_interp_menu(src_fps, fps, args, here, lang="en"):
    """Интерактивный выбор метода интерполяции FPS (dup / minterpolate / rife / film)."""
    print(_tr(
        lang,
        "Target %s fps exceeds %s fps -> choose FPS upsampling method:"
        % (_format_fps_token(fps), _format_fps_token(src_fps)),
        "Целевой %s fps выше %s fps -> выберите способ повышения FPS:"
        % (_format_fps_token(fps), _format_fps_token(src_fps)),
    ))
    print(_tr(
        lang,
        "  1) dup          - fast frame duplication (default)",
        "  1) dup          - дублирование кадров, быстро (по умолчанию)",
    ))
    print(_tr(
        lang,
        "  2) minterpolate - smooth CPU motion interpolation (slower)",
        "  2) minterpolate - плавная интерполяция на CPU (медленнее)",
    ))
    print(_tr(
        lang,
        "  3) rife         - neural RIFE interpolation via ComfyUI (fast)",
        "  3) rife         - нейросеть RIFE через ComfyUI (быстрее)",
    ))
    print(_tr(
        lang,
        "  4) film         - neural Google FILM interpolation via ComfyUI (slower, high quality)",
        "  4) film         - нейросеть Google FILM через ComfyUI (медленнее, выше качество)",
    ))
    while True:
        try:
            iraw = input(_tr(lang, "FPS interpolation [1..4, Enter=dup]: ",
                             "Интерполяция FPS [1..4, Enter=dup]: ")).strip().lower()
        except EOFError:
            return True
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if iraw in ("", "1", "dup"):
            args.interp = "dup"
            return False
        if iraw in ("2", "minterpolate", "cpu"):
            args.interp = "minterpolate"
            return False
        if iraw in ("3", "rife"):
            args.interp = "rife"
            if not getattr(args, "fps_workflow", None):
                args.fps_workflow = os.path.join(here, "rife_fps_api.json")
            return False
        if iraw in ("4", "film"):
            args.interp = "film"
            if not getattr(args, "fps_workflow", None):
                args.fps_workflow = os.path.join(here, "film_fps_api.json")
            return False
        print(_tr(lang, "  Enter 1 (dup), 2 (minterpolate), 3 (rife), or 4 (film).",
                  "  Введите 1 (dup), 2 (minterpolate), 3 (rife) или 4 (film)."))


def prompt_single_clip_dialog(info, args, here, lang="en"):
    """Интерактивный диалог обработки одного ролика, если CLI-параметры не заданы."""
    src_w = int(info.get("width") or 1280)
    src_h = int(info.get("height") or 720)
    src_fps = float(info.get("fps") or 24.0)
    fps_tok = _format_fps_token(src_fps)
    frames_n = int(info.get("frames") or 0)
    dur_s = float(info.get("duration") or 0.0)
    name = info.get("name") or os.path.basename(info.get("path") or "video")

    width, height, fps = src_w, src_h, src_fps
    args._single_smooth = False
    eof_hit = False

    print("")
    print(_tr(
        lang,
        "Single input clip: %s (%dx%d, %s fps, %d frames, %.2f s) -> choose processing:"
        % (name, src_w, src_h, fps_tok, frames_n, dur_s),
        "Один входной ролик: %s (%dx%d, %s fps, %d кадров, %.2f с) -> выберите обработку:"
        % (name, src_w, src_h, fps_tok, frames_n, dur_s),
    ))

    # 1. smooth: [N/y]
    while True:
        try:
            sm_raw = input(_tr(
                lang,
                "smooth (repair internal jumps/cuts) [N/y]: ",
                "smooth (сгладить внутренние скачки) [N/y]: ",
            )).strip().lower()
        except EOFError:
            print(_tr(lang, "  (EOF: using default settings for single clip)",
                      "  (EOF: оставляем исходные параметры ролика)"))
            eof_hit = True
            break
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if sm_raw in ("", "n", "no", "н", "нет", "0"):
            args._single_smooth = False
            break
        if sm_raw in ("y", "yes", "д", "да", "1"):
            args._single_smooth = True
            break
        print(_tr(lang, "  Enter y or n (Enter=N).", "  Введите y или n (Enter=N)."))

    if args._single_smooth and not eof_hit:
        print(_tr(
            lang,
            "Choose smooth mode:",
            "Выберите режим smooth:",
        ))
        print(_tr(
            lang,
            "  1) auto  - smart CPU smoothing on jumps (no ComfyUI required) [default]",
            "  1) auto  - умное сглаживание на CPU (без ComfyUI) [по умолч.]",
        ))
        print(_tr(
            lang,
            "  2) morph - AI morph bridge without trimming via ComfyUI (FILM)",
            "  2) morph - ИИ морф-мост без обрезки через ComfyUI (FILM)",
        ))
        print(_tr(
            lang,
            "  3) rife  - AI RIFE interpolation across jumps via ComfyUI (faster)",
            "  3) rife  - нейросеть RIFE на скачках через ComfyUI (быстрее)",
        ))
        print(_tr(
            lang,
            "  4) film  - AI Google FILM interpolation across jumps via ComfyUI (higher quality)",
            "  4) film  - нейросеть Google FILM на скачках через ComfyUI (выше качество)",
        ))
        while True:
            try:
                sm_mode_raw = input(_tr(
                    lang,
                    "Smooth mode [1..4 or name, Enter=auto]: ",
                    "Режим smooth [1..4 или имя, Enter=auto]: ",
                )).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if sm_mode_raw in ("", "1", "auto"):
                args.mode = "auto"
                args.seam_mode = "auto"
                args.seam_vfi = "none"
                args.workflow = None
                args.user_workflow = None
                break
            if sm_mode_raw in ("2", "morph"):
                args.mode = "auto"
                args.seam_mode = "morph"
                args.seam_vfi = "film"
                args.workflow = os.path.join(here, SEAM_WORKFLOWS[("morph", "film")])
                args.user_workflow = None
                break
            if sm_mode_raw in ("3", "rife", "ripe"):
                args.mode = "auto"
                args.seam_mode = "auto"
                args.seam_vfi = "rife"
                args.workflow = os.path.join(here, SEAM_WORKFLOWS[("morph", "rife")])
                args.user_workflow = None
                break
            if sm_mode_raw in ("4", "film"):
                args.mode = "auto"
                args.seam_mode = "auto"
                args.seam_vfi = "film"
                args.workflow = os.path.join(here, SEAM_WORKFLOWS[("morph", "film")])
                args.user_workflow = None
                break
            print(_tr(
                lang,
                "  Enter 1..4 or auto / morph / rife / film.",
                "  Введите 1..4 или auto / morph / rife / film.",
            ))

    # 2. fps: <src_fps>
    if not eof_hit:
        fps_prompt = _tr(
            lang,
            "fps (Enter=keep %s, or edit/enter new FPS e.g. 48): " % fps_tok,
            "fps (Enter=оставить %s, или сотрите и введите число, напр. 48): " % fps_tok,
        )
        while True:
            try:
                f_raw = _input_with_prefill(fps_prompt, fps_tok).strip()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if f_raw == "":
                fps = src_fps
                break
            try:
                f_val = float(f_raw.replace(",", "."))
            except ValueError:
                f_val = -1.0
            if 1.0 <= f_val <= 240.0:
                fps = src_fps if abs(f_val - src_fps) < 0.01 else float(f_val)
                break
            print(_tr(
                lang,
                "  Invalid FPS. Enter a number 1..240 or press Enter to keep %s." % fps_tok,
                "  Неверный FPS. Введите число 1..240 или нажмите Enter (%s)." % fps_tok,
            ))
        if not eof_hit and fps > src_fps + 0.01 and not getattr(args, "_interp_explicit", False):
            eof_hit = _prompt_fps_interp_menu(src_fps, fps, args, here, lang=lang)
        elif not eof_hit and fps < src_fps - 0.01 and not getattr(args, "_fps_down_explicit", False):
            eof_hit = _prompt_fps_down_menu(src_fps, fps, args, lang=lang)

    # 3. size: <src_w>x<src_h>
    if not eof_hit:
        size_def = "%dx%d" % (src_w, src_h)
        size_prompt = _tr(
            lang,
            "size (Enter=keep %s, or edit/enter WxH e.g. 1080x1920): " % size_def,
            "size (Enter=оставить %s, или сотрите и введите WxH, напр. 1080x1920): " % size_def,
        )
        while True:
            try:
                s_raw = _input_with_prefill(size_prompt, size_def).strip()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if s_raw == "":
                width, height = src_w, src_h
                break
            parsed = _parse_wh_text(s_raw)
            if parsed:
                width, height, rounded = parsed
                if rounded:
                    print(_tr(
                        lang,
                        "  Adjusted to even dimensions: %dx%d" % (width, height),
                        "  Округлено до чётных размеров: %dx%d" % (width, height),
                    ))
                break
            print(_tr(
                lang,
                "  Invalid size. Enter WxH (at least 16x16), e.g. 1080x1920, or press Enter.",
                "  Неверный размер. Введите WxH (минимум 16x16), напр. 1080x1920, или нажмите Enter.",
            ))

    if not eof_hit and (width, height) != (src_w, src_h):
        st = _clip_fit_stats(src_w, src_h, width, height)
        aspect_differs = (st["pad_gap"] >= 2)
        is_upscale = (width > src_w or height > src_h)
        if is_upscale:
            max_up_scale = max(width / float(max(1, src_w)), height / float(max(1, src_h)))
            def_up = "seedvr2" if max_up_scale >= 1.25 else "cpu_cas"
            print("")
            print(_tr(
                lang,
                "Resolution increased %dx%d -> %dx%d (up to %.2fx) -> choose upscale method:"
                % (src_w, src_h, width, height, max_up_scale),
                "Увеличение разрешения %dx%d -> %dx%d (до %.2fx) -> выберите способ расширения:"
                % (src_w, src_h, width, height, max_up_scale),
            ))
            print(_tr(
                lang,
                "  1) cpu     - Lanczos scaling on CPU (fast, no GPU)",
                "  1) cpu     - масштабирование Lanczos на CPU (быстро, без GPU)",
            ))
            print(_tr(
                lang,
                "  2) cpu_cas - Lanczos on CPU + adaptive CAS sharpen (fast, no GPU)%s"
                % (" [default]" if def_up == "cpu_cas" else ""),
                "  2) cpu_cas - Lanczos на CPU + резкость CAS (быстро, без GPU)%s"
                % (" [по умолч.]" if def_up == "cpu_cas" else ""),
            ))
            print(_tr(
                lang,
                "  3) seedvr2 - AI SeedVR2 (3B fp8 offload) + built-in RCAS via ComfyUI%s"
                % (" [default]" if def_up == "seedvr2" else ""),
                "  3) seedvr2 - нейросеть SeedVR2 (3B fp8 offload) + встроенный RCAS в ComfyUI%s"
                % (" [по умолч.]" if def_up == "seedvr2" else ""),
            ))
            while True:
                try:
                    up_raw = input(_tr(
                        lang,
                        "Upscale choice [1..3 or name, Enter=%s]: " % def_up,
                        "Способ расширения [1..3 или имя, Enter=%s]: " % def_up,
                    )).strip().lower()
                except EOFError:
                    eof_hit = True
                    break
                except KeyboardInterrupt:
                    raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
                if up_raw == "":
                    up_raw = def_up
                if up_raw in ("1", "cpu"):
                    args.upscale = "cpu"
                    break
                if up_raw in ("2", "cpu_cas", "cas"):
                    args.upscale = "cpu_cas"
                    break
                if up_raw in ("3", "seedvr2", "gpu"):
                    args.upscale = "seedvr2"
                    if not getattr(args, "upscale_workflow", None):
                        args.upscale_workflow = os.path.join(here, "seedvr2_upscale_offload_api.json")
                    break
                print(_tr(
                    lang,
                    "  Enter 1..3 or cpu / cpu_cas / seedvr2.",
                    "  Введите 1..3 или cpu / cpu_cas / seedvr2.",
                ))
            if not eof_hit and aspect_differs:
                eof_hit = _prompt_fit_menu(src_w, src_h, width, height, args, here, lang=lang)
        else:
            args.upscale = "cpu"
            if aspect_differs:
                print("")
                eof_hit = _prompt_fit_menu(src_w, src_h, width, height, args, here, lang=lang)
            else:
                print(_tr(
                    lang,
                    "  -> downscaling %dx%d -> %dx%d (same aspect ratio, CPU Lanczos)."
                    % (src_w, src_h, width, height),
                    "  -> уменьшение %dx%d -> %dx%d (пропорции совпадают, Lanczos на CPU)."
                    % (src_w, src_h, width, height),
                ))

    if not eof_hit:
        replay = []
        if args._single_smooth:
            replay.append("smooth")
            if getattr(args, "seam_mode", "auto") == "morph":
                replay.extend(["--seam-mode", "morph", "--seam-vfi", getattr(args, "seam_vfi", "film")])
            elif getattr(args, "seam_vfi", "none") != "none":
                replay.extend(["--seam-vfi", args.seam_vfi])
        if (width, height) != (src_w, src_h):
            replay.extend(["--width", str(width), "--height", str(height)])
            if _clip_fit_stats(src_w, src_h, width, height)["pad_gap"] >= 2:
                replay.extend(["--fit", args.fit])
                if args.fit == "crop":
                    replay.extend(["--crop-anchor", getattr(args, "crop_anchor", "center")])
            if getattr(args, "upscale", "cpu") != "cpu":
                replay.extend(["--upscale", args.upscale])
        if abs(fps - src_fps) > 0.01:
            replay.extend(["--fps", _format_fps_token(fps)])
            if fps > src_fps + 0.01:
                replay.extend(["--interp", args.interp])
            elif fps < src_fps - 0.01 and getattr(args, "fps_down", "drop") != "drop":
                replay.extend(["--fps-down", args.fps_down])
        if replay:
            print(_tr(
                lang,
                "Selected single-clip pipeline: %s" % " ".join(replay),
                "Выбрано для ролика: %s" % " ".join(replay),
            ))
    return width, height, fps


def prompt_target_format(infos, args, here, lang="en", force_dialog=False, force_auto=False):
    """Интерактивный выбор разрешения, fit (pad/crop), FPS и --interp при --dialog или отличиях роликов."""
    ref_w0 = int(infos[0].get("width") or 1280)
    ref_h0 = int(infos[0].get("height") or 720)
    if getattr(args, "width", None) or getattr(args, "height", None):
        def_w, def_h = _upscale_target_for_clip(ref_w0, ref_h0, args)
    else:
        def_w, def_h = ref_w0, ref_h0
    def_fps = float(pick_fps(infos, args))

    if force_auto:
        return def_w, def_h, def_fps

    interactive_mode = (
        getattr(args, "mode", "auto") == "manual"
        or bool(getattr(args, "manual", False))
        or bool(getattr(args, "interactive", False))
    )
    if len(infos) == 1 and not force_dialog:
        return def_w, def_h, def_fps
    if not interactive_mode and not force_dialog and getattr(args, "overwrite", False):
        return def_w, def_h, def_fps

    ordered_sizes = []
    size_counts = {}
    for inf in infos:
        w0 = int(inf.get("width") or 0)
        h0 = int(inf.get("height") or 0)
        if w0 > 0 and h0 > 0:
            sz = (w0, h0)
            if sz not in size_counts:
                ordered_sizes.append(sz)
                size_counts[sz] = 0
            size_counts[sz] += 1

    ordered_fps = []
    fps_counts = {}
    for inf in infos:
        f0 = float(inf.get("fps") or 0.0)
        if f0 > 0:
            key = round(f0, 3)
            if key not in fps_counts:
                ordered_fps.append(key)
                fps_counts[key] = 0
            fps_counts[key] += 1

    audio_only = bool(getattr(args, "audio_only", False))
    need_res_prompt = (
        not audio_only
        and (force_dialog or len(ordered_sizes) > 1)
        and args.width is None
        and args.height is None
    )
    need_fps_prompt = (
        (len(ordered_fps) > 1 or (force_dialog and not audio_only))
        and bool(ordered_fps)
        and args.fps is None
        and not getattr(args, "_fps_pick_explicit", False)
    )
    pre_stats = [_clip_fit_stats(rw, rh, def_w, def_h) for (rw, rh) in ordered_sizes]
    pre_aspect_diff = (max((st["pad_gap"] for st in pre_stats), default=0) >= 2)
    pre_downscale_any = any(rw > def_w or rh > def_h for (rw, rh) in ordered_sizes)
    pre_upscale_any = any(rw < def_w or rh < def_h for (rw, rh) in ordered_sizes)
    need_explicit_fit = (
        not audio_only
        and (pre_aspect_diff or pre_downscale_any)
        and not getattr(args, "_fit_explicit", False)
        and not getattr(args, "_crop_anchor_explicit", False)
        and (force_dialog or len(ordered_sizes) > 1 or getattr(args, "_width_explicit", False) or getattr(args, "_height_explicit", False))
    )
    need_explicit_up = (
        not audio_only
        and pre_upscale_any
        and force_dialog
        and not getattr(args, "_upscale_explicit", False)
    )
    need_explicit_interp = (
        not audio_only
        and force_dialog
        and ordered_fps
        and def_fps > min(ordered_fps) + 0.01
        and not getattr(args, "_interp_explicit", False)
    )
    need_explicit_down = (
        not audio_only
        and (force_dialog or len(ordered_fps) > 1 or getattr(args, "_fps_explicit", False))
        and ordered_fps
        and def_fps < max(ordered_fps) - 0.01
        and not getattr(args, "_fps_down_explicit", False)
    )
    if not (need_res_prompt or need_fps_prompt or need_explicit_fit or need_explicit_up or need_explicit_interp or need_explicit_down):
        return def_w, def_h, def_fps

    _maybe_print_clip_overview(infos, args, lang=lang)

    width, height, fps = def_w, def_h, def_fps
    eof_hit = False
    prompted_any = False
    aspect_differs = False
    downscale_any = False

    if need_res_prompt:
        print("")
        if len(ordered_sizes) > 1:
            print(_tr(
                lang,
                "Clip resolutions differ -> choose target output resolution:",
                "Разрешения роликов различаются -> выберите итоговое разрешение:",
            ))
        else:
            print(_tr(
                lang,
                "Target output resolution (all clips %dx%d):" % (def_w, def_h),
                "Итоговое разрешение (все ролики %dx%d):" % (def_w, def_h),
            ))
        max_area_sz = max(ordered_sizes, key=lambda s: s[0] * s[1])
        most_sz = max(ordered_sizes, key=lambda s: size_counts[s]) if len(ordered_sizes) > 1 else None
        for idx, (rw, rh) in enumerate(ordered_sizes, 1):
            tags = []
            if (rw, rh) == (def_w, def_h):
                tags.append(_tr(lang, "clip 1, default", "ролик 1, по умолч."))
            if most_sz and (rw, rh) == most_sz and size_counts[(rw, rh)] > min(size_counts.values()):
                tags.append(_tr(lang, "most clips", "большинство"))
            if (rw, rh) == max_area_sz and (rw, rh) != (def_w, def_h):
                tags.append(_tr(lang, "max", "макс."))
            cnt = size_counts[(rw, rh)]
            tags.append(_tr(lang, "%d clip(s)" % cnt, "%d рол." % cnt))
            print("  %d) %dx%d  (%s)" % (idx, rw, rh, ", ".join(tags)))
        print(_tr(
            lang,
            "Options: [Enter]=default (%dx%d) | 1..%d=choose from list | WxH=custom size (e.g. 1920x1080)"
            % (def_w, def_h, len(ordered_sizes)),
            "Варианты: [Enter]=по умолч. (%dx%d) | 1..%d=из списка | WxH=свой размер (напр. 1920x1080)"
            % (def_w, def_h, len(ordered_sizes)),
        ))
        while True:
            try:
                raw = input(_tr(lang, "Target resolution: ", "Итоговое разрешение: ")).strip()
            except EOFError:
                print(_tr(
                    lang,
                    "  (EOF: using default resolution %dx%d)" % (def_w, def_h),
                    "  (EOF: оставляем разрешение по умолчанию %dx%d)" % (def_w, def_h),
                ))
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))

            prompted_any = True
            if raw == "":
                width, height = def_w, def_h
                break
            low = raw.lower()
            if low in ("c", "с", "custom"):
                try:
                    c_raw = input(_tr(lang, "  Enter WxH (e.g. 1920x1080): ", "  Введите WxH (напр. 1920x1080): ")).strip()
                except EOFError:
                    print(_tr(
                        lang,
                        "  (EOF: using default resolution %dx%d)" % (def_w, def_h),
                        "  (EOF: оставляем разрешение по умолчанию %dx%d)" % (def_w, def_h),
                    ))
                    eof_hit = True
                    break
                except KeyboardInterrupt:
                    raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
                parsed = _parse_wh_text(c_raw)
                if parsed:
                    width, height, rounded = parsed
                    if rounded:
                        print(_tr(lang, "  Adjusted to even dimensions: %dx%d" % (width, height),
                                  "  Округлено до чётных размеров: %dx%d" % (width, height)))
                    break
                print(_tr(lang, "  Enter WxH (at least 16x16), e.g. 1920x1080.",
                          "  Введите WxH (минимум 16x16), напр. 1920x1080."))
                continue
            parsed = _parse_wh_text(raw)
            if parsed:
                width, height, rounded = parsed
                if rounded:
                    print(_tr(lang, "  Adjusted to even dimensions: %dx%d" % (width, height),
                              "  Округлено до чётных размеров: %dx%d" % (width, height)))
                break
            try:
                num = int(raw)
            except ValueError:
                num = -1
            if 1 <= num <= len(ordered_sizes):
                width, height = ordered_sizes[num - 1]
                break
            print(_tr(
                lang,
                "  Invalid choice. Enter 1..%d, WxH, or press Enter." % len(ordered_sizes),
                "  Неверный ввод. Введите 1..%d, WxH или нажмите Enter." % len(ordered_sizes),
            ))

    stats_list = [_clip_fit_stats(rw, rh, width, height) for (rw, rh) in ordered_sizes]
    max_gap = max((st["pad_gap"] for st in stats_list), default=0)
    max_loss = max((st["crop_loss_pct"] for st in stats_list), default=0.0)
    max_cut = max((st["crop_cut"] for st in stats_list), default=0)
    max_stretch = max((st.get("stretch_pct", 0.0) for st in stats_list), default=0.0)
    aspect_differs = (max_gap >= 2)
    downscale_any = any(rw > width or rh > height for (rw, rh) in ordered_sizes)
    upscale_candidates = [(rw, rh) for (rw, rh) in ordered_sizes if rw < width or rh < height]
    upscale_chosen_in_fit = False
    allow_fit_prompts = (not audio_only) and (need_res_prompt or force_dialog or downscale_any)
    allow_up_prompts = (not audio_only) and (need_res_prompt or force_dialog)

    def _apply_fit_token(tok):
        t = tok.strip().lower()
        if t in ("1", "center"):
            args.fit = "crop"
            args.crop_anchor = "center"
            return True
        if t in ("2", "top"):
            args.fit = "crop"
            args.crop_anchor = "top"
            return True
        if t in ("3", "bottom"):
            args.fit = "crop"
            args.crop_anchor = "bottom"
            return True
        if t in ("4", "blur"):
            args.fit = "blur"
            args.crop_anchor = "center"
            return True
        if t in ("5", "propainteroutpaint", "propainter", "outpaint"):
            args.fit = "outpaint"
            args.crop_anchor = "center"
            if not getattr(args, "outpaint_workflow", None):
                off_wf = os.path.join(here, "propainter_outpaint_offload_api.json")
                args.outpaint_workflow = off_wf if os.path.exists(off_wf) else os.path.join(here, "fit_outpaint_api.json")
            return True
        if t in ("6", "none", "pad"):
            args.fit = "pad"
            args.crop_anchor = "center"
            return True
        if t in ("7", "stretch"):
            args.fit = "stretch"
            args.crop_anchor = "center"
            return True
        return False

    def _apply_upscale_token(tok, allow_short_nums=True):
        t = tok.strip().lower()
        if t in (("1", "8", "cpu") if allow_short_nums else ("8", "cpu")):
            args.upscale = "cpu"
            return True
        if t in (("2", "9", "cpu_cas", "cas") if allow_short_nums else ("9", "cpu_cas", "cas")):
            args.upscale = "cpu_cas"
            return True
        if t in (("3", "10", "seedvr2", "gpu") if allow_short_nums else ("10", "seedvr2", "gpu")):
            args.upscale = "seedvr2"
            if not getattr(args, "upscale_workflow", None):
                args.upscale_workflow = os.path.join(here, "seedvr2_upscale_offload_api.json")
            return True
        return False

    if (
        allow_fit_prompts
        and (aspect_differs or downscale_any)
        and not eof_hit
        and not getattr(args, "_fit_explicit", False)
        and not getattr(args, "_crop_anchor_explicit", False)
    ):
        def_is_stretch = (max_stretch <= 5.0)
        def_is_crop = (not def_is_stretch) and (max_loss <= 8.0)
        def_is_blur = (not def_is_stretch) and (not def_is_crop)
        def_key = "stretch" if def_is_stretch else ("center" if def_is_crop else "blur")
        show_up_section = (not getattr(args, "_upscale_explicit", False))
        if aspect_differs:
            print(_tr(
                lang,
                "Aspect ratios differ (pad bars up to %d px, crop ~%.1f%% / %d px, stretch ~%.1f%%) -> fit into %dx%d:"
                % (max_gap, max_loss, max_cut, max_stretch, width, height),
                "Пропорции различаются (полосы до %d px, обрезка ~%.1f%% / %d px, растяжение ~%.1f%%) -> как вписать в %dx%d:"
                % (max_gap, max_loss, max_cut, max_stretch, width, height),
            ))
        else:
            print(_tr(
                lang,
                "Target %dx%d is smaller than input clip(s) -> choose downscale/fit method:" % (width, height),
                "Целевой размер %dx%d меньше входных роликов -> выберите способ уменьшения / вписывания (fit):" % (width, height),
            ))
        if show_up_section:
            print(_tr(lang, "  [fit - aspect & resize handling]", "  [fit - пропорции / уменьшение / обрезка]"))
        print(_tr(
            lang,
            "  1) center             - crop symmetrically around center (no black bars)%s"
            % (" [default]" if def_is_crop else ""),
            "  1) center             - обрезать симметрично по центру (без чёрных полос)%s"
            % (" [по умолч.]" if def_is_crop else ""),
        ))
        print(_tr(
            lang,
            "  2) top                - anchor top/left, crop bottom/right (keep heads/top)",
            "  2) top                - прижать к верху/левому краю, подрезать снизу/справа",
        ))
        print(_tr(
            lang,
            "  3) bottom             - anchor bottom/right, crop top/left (trim top)",
            "  3) bottom             - прижать к низу/правому краю, подрезать сверху/слева",
        ))
        print(_tr(
            lang,
            "  4) blur               - blurred zoom background (no crop, no black bars)%s"
            % (" [default]" if def_is_blur else ""),
            "  4) blur               - размытый фон по краям (без обрезки и чёрных полос)%s"
            % (" [по умолч.]" if def_is_blur else ""),
        ))
        print(_tr(
            lang,
            "  5) ProPainterOutpaint - AI outpaint missing edges via ComfyUI (no crop, no bars)",
            "  5) ProPainterOutpaint - нейросетью дорисовать края через ComfyUI (без обрезки и полос)",
        ))
        print(_tr(
            lang,
            "  6) none               - keep full frame with black pad bars",
            "  6) none               - оставить весь кадр с чёрными полосами (pad)",
        ))
        print(_tr(
            lang,
            "  7) stretch            - stretch/scale frame on CPU to %dx%d (distortion ~%.1f%%, no crop/bars)%s"
            % (width, height, max_stretch, " [default]" if def_is_stretch else ""),
            "  7) stretch            - растянуть/уменьшить кадр на CPU до %dx%d (искажение ~%.1f%%, без обрезки/полос)%s"
            % (width, height, max_stretch, " [по умолч.]" if def_is_stretch else ""),
        ))
        if show_up_section:
            if upscale_candidates:
                max_up_s = max(
                    max(width / float(max(1, rw)), height / float(max(1, rh)))
                    for (rw, rh) in upscale_candidates
                )
                def_up_hint = "seedvr2" if max_up_s >= 1.25 else "cpu_cas"
                up_hdr = _tr(
                    lang,
                    "  [upscale - clips smaller than %dx%d (up to %.2fx)]" % (width, height, max_up_s),
                    "  [upscale - ролики меньше %dx%d (до %.2fx)]" % (width, height, max_up_s),
                )
            else:
                def_up_hint = "cpu"
                up_hdr = _tr(
                    lang,
                    "  [upscale / sharpen - all clips >= %dx%d (optional CAS on resize)]" % (width, height),
                    "  [upscale / резкость - все ролики >= %dx%d (опционально CAS при ресайзе)]" % (width, height),
                )
            print(up_hdr)
            print(_tr(
                lang,
                "  8) cpu                - Lanczos scaling on CPU (fast, no GPU)%s"
                % (" [default]" if def_up_hint == "cpu" else ""),
                "  8) cpu                - Lanczos на CPU (быстро, без GPU)%s"
                % (" [по умолч.]" if def_up_hint == "cpu" else ""),
            ))
            print(_tr(
                lang,
                "  9) cpu_cas            - Lanczos on CPU + adaptive CAS sharpen (no GPU)%s"
                % (" [default]" if def_up_hint == "cpu_cas" else ""),
                "  9) cpu_cas            - Lanczos на CPU + адаптивная резкость CAS (без GPU)%s"
                % (" [по умолч.]" if def_up_hint == "cpu_cas" else ""),
            ))
            print(_tr(
                lang,
                " 10) seedvr2            - AI SeedVR2 (3B fp8 offload) + built-in RCAS via ComfyUI%s"
                % (" [default]" if def_up_hint == "seedvr2" else ""),
                " 10) seedvr2            - нейросеть SeedVR2 (3B fp8 offload) + встроенный RCAS в ComfyUI%s"
                % (" [по умолч.]" if def_up_hint == "seedvr2" else ""),
            ))
            print(_tr(
                lang,
                "  Tip: enter 1..7 (fit), 8..10 (keep fit=%s + upscale), or combo like 7+10 / 7+seedvr2." % def_key,
                "  Подсказка: введите 1..7 (fit), 8..10 (fit=%s + upscale), или пару 7+10 / 7+seedvr2." % def_key,
            ))
        while True:
            try:
                fit_raw = input(_tr(
                    lang,
                    "Fit choice [1..10 or combo, Enter=%s]: " % def_key,
                    "Режим вписывания [1..10 или пара, Enter=%s]: " % def_key,
                )).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            prompted_any = True
            if fit_raw == "":
                fit_raw = def_key
            parts = [pt for pt in re.split(r"[\s+,/]+", fit_raw) if pt]
            if len(parts) == 1:
                if _apply_fit_token(parts[0]):
                    break
                if show_up_section and _apply_upscale_token(parts[0], allow_short_nums=False):
                    _apply_fit_token(def_key)
                    upscale_chosen_in_fit = True
                    print(_tr(
                        lang,
                        "  -> fit=%s, upscale=%s" % (args.fit, args.upscale),
                        "  -> fit=%s, upscale=%s" % (args.fit, args.upscale),
                    ))
                    break
            elif len(parts) == 2 and show_up_section:
                if _apply_fit_token(parts[0]) and _apply_upscale_token(parts[1], allow_short_nums=True):
                    upscale_chosen_in_fit = True
                    break
                if _apply_upscale_token(parts[0], allow_short_nums=False) and _apply_fit_token(parts[1]):
                    upscale_chosen_in_fit = True
                    break
            print(_tr(
                lang,
                "  Enter 1..7 (fit), 8..10 (upscale), or combo like 7+10 / stretch+seedvr2.",
                "  Введите 1..7 (fit), 8..10 (upscale) или пару вроде 7+10 / stretch+seedvr2.",
            ))

    if (
        allow_up_prompts
        and upscale_candidates
        and not eof_hit
        and not upscale_chosen_in_fit
        and not getattr(args, "_upscale_explicit", False)
    ):
        max_up_scale = max(
            max(width / float(max(1, rw)), height / float(max(1, rh)))
            for (rw, rh) in upscale_candidates
        )
        def_up = "seedvr2" if max_up_scale >= 1.25 else "cpu_cas"
        min_cw = min(rw for (rw, _rh) in upscale_candidates)
        min_ch = min(rh for (_rw, rh) in upscale_candidates)
        print("")
        print(_tr(
            lang,
            "Some clips are smaller than %dx%d (from %dx%d, up to %.2fx) -> choose upscale method:"
            % (width, height, min_cw, min_ch, max_up_scale),
            "Часть роликов меньше %dx%d (от %dx%d, до %.2fx) -> выберите способ апскейла:"
            % (width, height, min_cw, min_ch, max_up_scale),
        ))
        print(_tr(
            lang,
            "  1) cpu      - Lanczos scaling on CPU (fast, no GPU)",
            "  1) cpu      - масштабирование Lanczos на CPU (быстро, без GPU)",
        ))
        print(_tr(
            lang,
            "  2) cpu_cas  - Lanczos on CPU + adaptive CAS sharpen (fast, no GPU)%s"
            % (" [default]" if def_up == "cpu_cas" else ""),
            "  2) cpu_cas  - Lanczos на CPU + резкость CAS (быстро, без GPU)%s"
            % (" [по умолч.]" if def_up == "cpu_cas" else ""),
        ))
        print(_tr(
            lang,
            "  3) seedvr2  - AI SeedVR2 (3B fp8 offload) + built-in RCAS via ComfyUI%s"
            % (" [default]" if def_up == "seedvr2" else ""),
            "  3) seedvr2  - нейросеть SeedVR2 (3B fp8 offload) + встроенный RCAS в ComfyUI%s"
            % (" [по умолч.]" if def_up == "seedvr2" else ""),
        ))
        while True:
            try:
                up_raw = input(_tr(
                    lang,
                    "Upscale choice [1..3 or name, Enter=%s]: " % def_up,
                    "Способ апскейла [1..3 или имя, Enter=%s]: " % def_up,
                )).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            prompted_any = True
            if up_raw == "":
                up_raw = def_up
            if up_raw in ("1", "cpu"):
                args.upscale = "cpu"
                break
            if up_raw in ("2", "cpu_cas", "cas"):
                args.upscale = "cpu_cas"
                break
            if up_raw in ("3", "seedvr2", "gpu"):
                args.upscale = "seedvr2"
                if not getattr(args, "upscale_workflow", None):
                    args.upscale_workflow = os.path.join(here, "seedvr2_upscale_offload_api.json")
                break
            print(_tr(
                lang,
                "  Enter 1..3 or cpu / cpu_cas / seedvr2.",
                "  Введите 1..3 или cpu / cpu_cas / seedvr2.",
            ))
    if need_fps_prompt and not eof_hit:
        print("")
        if len(ordered_fps) > 1:
            print(_tr(
                lang,
                "Clip FPS values differ -> choose target output FPS:",
                "Частота кадров (FPS) роликов различается -> выберите итоговый FPS:",
            ))
        else:
            print(_tr(
                lang,
                "Target output FPS (all clips %s fps):" % _format_fps_token(def_fps),
                "Итоговый FPS (все ролики %s fps):" % _format_fps_token(def_fps),
            ))
        min_f = min(ordered_fps)
        max_f = max(ordered_fps)
        for idx, fv in enumerate(ordered_fps, 1):
            tags = []
            if abs(fv - def_fps) < 0.002:
                tags.append(_tr(lang, "clip 1, default", "ролик 1, по умолч."))
            if abs(fv - min_f) < 0.002 and abs(min_f - max_f) > 0.002:
                tags.append(_tr(lang, "lowest", "мин."))
            elif abs(fv - max_f) < 0.002 and abs(min_f - max_f) > 0.002:
                tags.append(_tr(lang, "highest", "макс."))
            cnt = fps_counts[fv]
            tags.append(_tr(lang, "%d clip(s)" % cnt, "%d рол." % cnt))
            print("  %d) %s fps  (%s)" % (idx, _format_fps_token(fv), ", ".join(tags)))
        print(_tr(
            lang,
            "Options: [Enter]=default (%s fps) | 1..%d=choose from list | number=custom FPS (e.g. 24 or 30)"
            % (_format_fps_token(def_fps), len(ordered_fps)),
            "Варианты: [Enter]=по умолч. (%s fps) | 1..%d=из списка | число=свой FPS (напр. 24 или 30)"
            % (_format_fps_token(def_fps), len(ordered_fps)),
        ))
        while True:
            try:
                raw = input(_tr(lang, "Target FPS: ", "Итоговый FPS: ")).strip()
            except EOFError:
                print(_tr(
                    lang,
                    "  (EOF: using default FPS %s)" % _format_fps_token(def_fps),
                    "  (EOF: оставляем FPS по умолчанию %s)" % _format_fps_token(def_fps),
                ))
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))

            prompted_any = True
            if raw == "":
                fps = def_fps
                break
            if raw.isdigit() and 1 <= int(raw) <= len(ordered_fps):
                fps = float(ordered_fps[int(raw) - 1])
                break
            try:
                val = float(raw.replace(",", "."))
            except ValueError:
                val = -1.0
            if 1.0 <= val <= 240.0:
                fps = float(val)
                break
            print(_tr(
                lang,
                "  Invalid input. Enter 1..%d, a positive FPS (1..240), or press Enter." % len(ordered_fps),
                "  Неверный ввод. Введите 1..%d, число FPS (1..240) или нажмите Enter." % len(ordered_fps),
            ))

    min_f_for_interp = min(ordered_fps) if ordered_fps else def_fps
    if not audio_only and (need_fps_prompt or need_explicit_interp) and not eof_hit and not getattr(args, "_interp_explicit", False) and fps > min_f_for_interp + 0.01:
        min_f = min_f_for_interp
        print(_tr(
            lang,
            "Target %s fps exceeds %s fps -> choose FPS upsampling method:"
            % (_format_fps_token(fps), _format_fps_token(min_f)),
            "Целевой %s fps выше %s fps -> выберите способ повышения FPS:"
            % (_format_fps_token(fps), _format_fps_token(min_f)),
        ))
        print(_tr(
            lang,
            "  1) dup          - fast frame duplication (default)",
            "  1) dup          - дублирование кадров, быстро (по умолчанию)",
        ))
        print(_tr(
            lang,
            "  2) minterpolate - smooth CPU motion interpolation (slower)",
            "  2) minterpolate - плавная интерполяция на CPU (медленнее)",
        ))
        print(_tr(
            lang,
            "  3) rife         - neural RIFE interpolation via ComfyUI (fast)",
            "  3) rife         - нейросеть RIFE через ComfyUI (быстрее)",
        ))
        print(_tr(
            lang,
            "  4) film         - neural Google FILM interpolation via ComfyUI (slower, high quality)",
            "  4) film         - нейросеть Google FILM через ComfyUI (медленнее, выше качество)",
        ))
        while True:
            try:
                iraw = input(_tr(lang, "FPS interpolation [1..4, Enter=dup]: ",
                                 "Интерполяция FPS [1..4, Enter=dup]: ")).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            prompted_any = True
            if iraw in ("", "1", "dup"):
                args.interp = "dup"
                break
            if iraw in ("2", "minterpolate", "cpu"):
                args.interp = "minterpolate"
                break
            if iraw in ("3", "rife"):
                args.interp = "rife"
                if not getattr(args, "fps_workflow", None):
                    args.fps_workflow = os.path.join(here, "rife_fps_api.json")
                break
            if iraw in ("4", "film"):
                args.interp = "film"
                if not getattr(args, "fps_workflow", None):
                    args.fps_workflow = os.path.join(here, "film_fps_api.json")
                break
            print(_tr(lang, "  Enter 1 (dup), 2 (minterpolate), 3 (rife), or 4 (film).",
                      "  Введите 1 (dup), 2 (minterpolate), 3 (rife) или 4 (film)."))

    max_f_for_down = max(ordered_fps) if ordered_fps else def_fps
    if not audio_only and (need_fps_prompt or need_explicit_down) and not eof_hit and not getattr(args, "_fps_down_explicit", False) and fps < max_f_for_down - 0.01:
        eof_hit = _prompt_fps_down_menu(max_f_for_down, fps, args, lang=lang)
        if not eof_hit:
            prompted_any = True

    if prompted_any and not eof_hit:
        replay = []
        if need_res_prompt or aspect_differs or downscale_any:
            replay.extend(["--width", str(width), "--height", str(height)])
            if aspect_differs or downscale_any:
                replay.extend(["--fit", args.fit])
                if args.fit == "crop":
                    replay.extend(["--crop-anchor", getattr(args, "crop_anchor", "center")])
            if getattr(args, "upscale", "cpu") != "cpu":
                replay.extend(["--upscale", args.upscale])
        if need_fps_prompt or need_explicit_down or need_explicit_interp:
            replay.extend(["--fps", _format_fps_token(fps)])
            if not audio_only:
                if ordered_fps and fps > min(ordered_fps) + 0.01:
                    replay.extend(["--interp", args.interp])
                if ordered_fps and fps < max(ordered_fps) - 0.01:
                    replay.extend(["--fps-down", getattr(args, "fps_down", "drop") or "drop"])
        if audio_only and not _is_audio_output_path(getattr(args, "out", None)):
            replay.append("--audio-only")
        if replay:
            print(_tr(
                lang,
                "Replay format choices without prompt: %s" % " ".join(replay),
                "Повторить выбор формата без вопроса: %s" % " ".join(replay),
            ))

    return width, height, fps


def _prompt_output_path_or_dir(default_val, lang="en", is_dir=False):
    """Спрашивает путь к выходному файлу/папке в --dialog (Enter -> оставить default / автопапку join_video_<N>)."""
    label = (
        _tr(lang,
            "Output directory [Enter=%s]: " % (default_val or "auto join_video_<N>"),
            "Папка вывода [Enter=%s]: " % (default_val or "автопапка join_video_<N>"))
        if is_dir else
        _tr(lang,
            "Output file path [Enter=%s]: " % (default_val or "auto join_video_<N>"),
            "Путь к итоговому файлу [Enter=%s]: " % (default_val or "автопапка join_video_<N>"))
    )
    try:
        raw = input(label).strip()
    except EOFError:
        return default_val, True
    except KeyboardInterrupt:
        raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
    if not raw:
        return default_val, False
    return raw, False


def prompt_smooth_dialog(args, here, lang="en"):
    """Удобный диалог настройки режима smooth (auto / morph / rife / film + при необходимости manual)."""
    print("")
    print(_tr(lang, "=== Smooth settings ===", "=== Настройки smooth (сглаживание скачков) ==="))
    print(_tr(lang, "  1) auto  - automatic per-jump smoothing (default)",
              "  1) auto  - автоматическое сглаживание скачков (по умолчанию)"))
    print(_tr(lang, "  2) morph - FILM morph bridge across jumps (ComfyUI)",
              "  2) morph - морф-мост FILM на каждом скачке (ComfyUI)"))
    print(_tr(lang, "  3) rife  - RIFE VFI smoothing across jumps (ComfyUI)",
              "  3) rife  - сглаживание через RIFE (ComfyUI)"))
    print(_tr(lang, "  4) film  - FILM VFI smoothing across jumps (ComfyUI)",
              "  4) film  - сглаживание через FILM (ComfyUI)"))
    def_choice = "auto"
    if getattr(args, "seam_mode", "auto") == "morph" and getattr(args, "seam_vfi", "none") == "film":
        def_choice = "morph"
    elif getattr(args, "seam_vfi", "none") in ("rife", "film"):
        def_choice = args.seam_vfi
    eof_hit = False
    while True:
        try:
            raw = input(_tr(
                lang,
                "Smooth strategy [1..4 or auto/morph/rife/film, Enter=%s]: " % def_choice,
                "Способ smooth [1..4 или auto/morph/rife/film, Enter=%s]: " % def_choice,
            )).strip().lower()
        except EOFError:
            eof_hit = True
            break
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if raw == "":
            raw = def_choice
        if raw in ("1", "auto"):
            args.seam_mode = "auto"
            args.seam_vfi = "none"
            args.workflow = None
            args.user_workflow = None
            break
        if raw in ("2", "morph"):
            args.seam_mode = "morph"
            args.seam_vfi = "film"
            args.workflow = os.path.join(here, SEAM_WORKFLOWS[("morph", "film")])
            args.user_workflow = None
            break
        if raw in ("3", "rife", "ripe"):
            args.seam_mode = "auto"
            args.seam_vfi = "rife"
            args.workflow = os.path.join(here, SEAM_WORKFLOWS[("morph", "rife")])
            args.user_workflow = None
            break
        if raw in ("4", "film"):
            args.seam_mode = "auto"
            args.seam_vfi = "film"
            args.workflow = os.path.join(here, SEAM_WORKFLOWS[("morph", "film")])
            args.user_workflow = None
            break
        print(_tr(lang, "  Enter 1..4 or auto / morph / rife / film.",
                  "  Введите 1..4 или auto / morph / rife / film."))

    if not eof_hit and not getattr(args, "_mode_explicit", False):
        try:
            rev = input(_tr(
                lang,
                "Review each detected jump manually? [y/N]: ",
                "Выбирать режим для каждого скачка вручную (manual)? [y/N]: ",
            )).strip().lower()
        except EOFError:
            rev = ""
            eof_hit = True
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if rev in ("y", "yes", "д", "да"):
            args.mode = "manual"
    return not eof_hit


def prompt_upscale_dialog(infos, args, here, lang="en"):
    """Удобный диалог настройки режима upscale (разрешение, способ расширения и/или обрезки fit)."""
    ref_w = int(infos[0].get("width") or 720)
    ref_h = int(infos[0].get("height") or 1280)
    if getattr(args, "width", None) or getattr(args, "height", None):
        width, height = _upscale_target_for_clip(ref_w, ref_h, args)
    else:
        width, height = _default_upscale_size(ref_w, ref_h)

    need_wh = not (getattr(args, "_width_explicit", False) and getattr(args, "_height_explicit", False))
    pre_smaller = any((i.get("width") or 0) < width or (i.get("height") or 0) < height for i in infos)
    pre_stats = [_clip_fit_stats(int(i.get("width") or ref_w), int(i.get("height") or ref_h), width, height) for i in infos]
    pre_aspect_diff = any(st["pad_gap"] >= 2 for st in pre_stats)
    pre_downscale = any((int(i.get("width") or 0) > width or int(i.get("height") or 0) > height) for i in infos)
    pre_need_up = pre_smaller and not getattr(args, "_upscale_explicit", False)
    pre_need_fit = (pre_aspect_diff or pre_downscale) and not getattr(args, "_fit_explicit", False) and not getattr(args, "_crop_anchor_explicit", False)
    if not (need_wh or pre_need_up or pre_need_fit):
        args.width = width
        args.height = height
        return width, height

    _maybe_print_clip_overview(infos, args, lang=lang)
    print("")
    if len(infos) == 1:
        print(_tr(
            lang,
            "=== Upscale / Resize settings (%s: %dx%d) ===" % (infos[0]["name"], ref_w, ref_h),
            "=== Настройки upscale / размера (%s: %dx%d) ===" % (infos[0]["name"], ref_w, ref_h),
        ))
    else:
        sizes_txt = ", ".join("%dx%d" % s for s in sorted(set((i.get("width"), i.get("height")) for i in infos)))
        print(_tr(
            lang,
            "=== Upscale / Resize batch (%d clips: %s) ===" % (len(infos), sizes_txt),
            "=== Настройки upscale / размера для папки (%d рол.: %s) ===" % (len(infos), sizes_txt),
        ))

    eof_hit = False
    if need_wh:
        min_ref = max(1, min(ref_w, ref_h))
        tiers = _standard_upscale_tiers(ref_w, ref_h)
        s_def = float(min(width, height)) / float(min_ref)
        cand_prop = (max(16, int(round(ref_w * s_def / 2.0)) * 2), max(16, int(round(ref_h * s_def / 2.0)) * 2))
        cand_2x = (max(16, int(round(ref_w * 2.0 / 2.0)) * 2), max(16, int(round(ref_h * 2.0 / 2.0)) * 2))
        def_lbl = _tr(lang, "default, nearest standard", "по умолч., ближайший стандарт")
        raw_cands = [((width, height), def_lbl)]
        if cand_prop != (width, height):
            raw_cands.append((cand_prop, _tr(lang, "proportional", "пропорционально")))
        for tier_key in (1080, 1440, 2160):
            tw_t, th_t, t_lbl = tiers[tier_key]
            if (tw_t, th_t) != (width, height) and (tw_t >= ref_w or th_t >= ref_h):
                raw_cands.append(((tw_t, th_t), t_lbl))
        raw_cands.append((cand_2x, "2x"))
        cands = []
        seen_wh = set()
        for wh, lbl in raw_cands:
            if wh not in seen_wh:
                seen_wh.add(wh)
                cands.append((wh, lbl))
        for idx_c, (wh, lbl) in enumerate(cands, 1):
            print("  %d) %dx%d (%s)" % (idx_c, wh[0], wh[1], lbl))
        max_opt = len(cands)
        while True:
            try:
                raw = _input_with_prefill(
                    _tr(lang, "Target WxH [1..%d or WxH, Enter=%dx%d]: " % (max_opt, width, height),
                        "Целевой WxH [1..%d или WxH, Enter=%dx%d]: " % (max_opt, width, height)),
                    "%dx%d" % (width, height),
                ).strip()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if raw == "":
                break
            if raw.isdigit() and 1 <= int(raw) <= max_opt:
                width, height = cands[int(raw) - 1][0]
                break
            parsed = _parse_wh_text(raw)
            if parsed:
                width, height, _ = parsed
                break
            print(_tr(lang, "  Enter 1..%d or WxH (e.g. 1080x1920)." % max_opt,
                      "  Введите 1..%d или WxH (напр. 1080x1920)." % max_opt))

    has_smaller_src = any((i.get("width") or 0) < width or (i.get("height") or 0) < height for i in infos)
    if not eof_hit and has_smaller_src and not getattr(args, "_upscale_explicit", False):
        print(_tr(lang, "Choose upscale method:", "Выберите способ увеличения:"))
        print(_tr(lang, "  1) seedvr2  - AI SeedVR2 (default)", "  1) seedvr2  - нейросеть SeedVR2 (по умолч.)"))
        print(_tr(lang, "  2) cpu_cas  - CPU Lanczos + CAS sharpen", "  2) cpu_cas  - CPU Lanczos + резкость CAS"))
        print(_tr(lang, "  3) cpu      - CPU Lanczos", "  3) cpu      - CPU Lanczos"))
        while True:
            try:
                uraw = input(_tr(lang, "Upscale method [1..3, Enter=seedvr2]: ",
                                 "Способ апскейла [1..3, Enter=seedvr2]: ")).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if uraw in ("", "1", "seedvr2", "gpu"):
                args.upscale = "seedvr2"
                break
            if uraw in ("2", "cpu_cas", "cas"):
                args.upscale = "cpu_cas"
                break
            if uraw in ("3", "cpu"):
                args.upscale = "cpu"
                break
            print(_tr(lang, "  Enter 1..3 or seedvr2 / cpu_cas / cpu.",
                      "  Введите 1..3 или seedvr2 / cpu_cas / cpu."))

    stats_list = [_clip_fit_stats(int(i.get("width") or ref_w), int(i.get("height") or ref_h), width, height) for i in infos]
    aspect_diff = any(st["pad_gap"] >= 2 for st in stats_list)
    downscale_any = any((int(i.get("width") or 0) > width or int(i.get("height") or 0) > height) for i in infos)
    if (
        not eof_hit
        and (aspect_diff or downscale_any)
        and not getattr(args, "_fit_explicit", False)
        and not getattr(args, "_crop_anchor_explicit", False)
    ):
        if aspect_diff:
            print(_tr(lang, "Target aspect/size fit:", "Способ вписывания / обрезки (fit):"))
        else:
            print(_tr(
                lang,
                "Target aspect/size fit (%dx%d < input):" % (width, height),
                "Способ уменьшения / вписывания (fit) в %dx%d:" % (width, height),
            ))
        print(_tr(lang, "  1) crop center", "  1) обрезка центр (crop center)"))
        print(_tr(lang, "  2) crop top", "  2) обрезка верх (crop top)"))
        print(_tr(lang, "  3) crop bottom", "  3) обрезка низ (crop bottom)"))
        print(_tr(lang, "  4) pad (bars)", "  4) поля (pad)"))
        print(_tr(lang, "  5) blur", "  5) размытие (blur)"))
        print(_tr(lang, "  6) stretch", "  6) растяжение (stretch)"))
        allow_outpaint = has_smaller_src and aspect_diff
        if allow_outpaint:
            print(_tr(lang, "  7) outpaint (ProPainter AI)", "  7) outpaint (дорисовка краёв ИИ)"))
        max_fit_num = 7 if allow_outpaint else 6
        while True:
            try:
                fraw = input(_tr(lang, "Fit [1..%d, Enter=%s]: " % (max_fit_num, args.fit),
                                 "Способ fit [1..%d, Enter=%s]: " % (max_fit_num, args.fit))).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if fraw == "":
                break
            if fraw in ("1", "center", "crop"):
                args.fit = "crop"; args.crop_anchor = "center"; break
            if fraw in ("2", "top"):
                args.fit = "crop"; args.crop_anchor = "top"; break
            if fraw in ("3", "bottom"):
                args.fit = "crop"; args.crop_anchor = "bottom"; break
            if fraw in ("4", "pad"):
                args.fit = "pad"; break
            if fraw in ("5", "blur"):
                args.fit = "blur"; break
            if fraw in ("6", "stretch"):
                args.fit = "stretch"; break
            if fraw in ("7", "outpaint") and allow_outpaint:
                args.fit = "outpaint"; break
            print(_tr(lang, "  Invalid fit choice.", "  Некорректный выбор fit."))

    args.width = width
    args.height = height
    return width, height

def prompt_fps_dialog(infos, args, here, lang="en"):
    """Удобный диалог настройки режима fps (целевой FPS и метод интерполяции)."""
    src_fps = float(infos[0].get("fps") or 24.0)
    min_src_fps = min(float(i.get("fps") or src_fps) for i in infos)
    max_src_fps = max(float(i.get("fps") or src_fps) for i in infos)
    def_fps = float(args.fps) if getattr(args, "fps", None) else (48.0 if abs(min_src_fps - 24.0) < 1.0 else max(30.0, round(min_src_fps * 2.0, 2)))
    def_tok = _format_fps_token(def_fps)
    fps = float(args.fps) if getattr(args, "fps", None) else def_fps

    need_fps_val = not getattr(args, "_fps_explicit", False)
    need_fps_interp = (fps > min_src_fps + 0.01) and not getattr(args, "_interp_explicit", False)
    need_fps_down = (fps < max_src_fps - 0.01) and not getattr(args, "_fps_down_explicit", False)
    if not need_fps_val and not need_fps_interp and not need_fps_down:
        args.fps = fps
        return fps

    _maybe_print_clip_overview(infos, args, lang=lang)
    print("")
    if len(infos) == 1:
        print(_tr(
            lang,
            "=== FPS settings (%s: %s fps, %d frames) ===" % (infos[0]["name"], _format_fps_token(src_fps), infos[0].get("frames") or 0),
            "=== Настройки FPS (%s: %s fps, %d кадров) ===" % (infos[0]["name"], _format_fps_token(src_fps), infos[0].get("frames") or 0),
        ))
    else:
        fps_list = ", ".join(_format_fps_token(f) for f in sorted(set(round(float(i.get("fps") or 0), 3) for i in infos if i.get("fps"))))
        print(_tr(
            lang,
            "=== FPS batch settings (%d clips: %s fps) ===" % (len(infos), fps_list),
            "=== Настройки FPS для папки (%d рол.: %s fps) ===" % (len(infos), fps_list),
        ))

    eof_hit = False
    if not getattr(args, "_fps_explicit", False):
        while True:
            try:
                raw = _input_with_prefill(
                    _tr(lang,
                        "Target FPS [Enter=%s, e.g. 48 or 60]: " % def_tok,
                        "Целевой FPS [Enter=%s, напр. 48 или 60]: " % def_tok),
                    def_tok,
                ).strip()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if raw == "":
                fps = def_fps
                break
            try:
                val = float(raw.replace(",", "."))
            except ValueError:
                val = -1.0
            if 1.0 <= val <= 240.0:
                fps = val
                break
            print(_tr(lang, "  Enter FPS 1..240.", "  Введите число FPS от 1 до 240."))

    if not eof_hit and fps > min_src_fps + 0.01 and not getattr(args, "_interp_explicit", False):
        print(_tr(lang, "FPS upsampling method:", "Способ увеличения FPS:"))
        print(_tr(lang, "  1) rife         - neural RIFE via ComfyUI (default)", "  1) rife         - нейросеть RIFE (ComfyUI, по умолч.)"))
        print(_tr(lang, "  2) film         - neural Google FILM via ComfyUI", "  2) film         - нейросеть FILM (ComfyUI)"))
        print(_tr(lang, "  3) minterpolate - smooth CPU motion interpolation", "  3) minterpolate - плавная интерполяция CPU"))
        print(_tr(lang, "  4) dup          - fast frame duplication (CPU)", "  4) dup          - быстрое дублирование кадров (CPU)"))
        def_i = getattr(args, "interp", "rife") or "rife"
        while True:
            try:
                iraw = input(_tr(lang,
                                 "FPS interpolation [1..4, Enter=%s]: " % def_i,
                                 "Интерполяция FPS [1..4, Enter=%s]: " % def_i)).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if iraw == "":
                args.interp = def_i
                break
            if iraw in ("1", "rife"):
                args.interp = "rife"; break
            if iraw in ("2", "film"):
                args.interp = "film"; break
            if iraw in ("3", "minterpolate", "cpu"):
                args.interp = "minterpolate"; break
            if iraw in ("4", "dup"):
                args.interp = "dup"; break
            print(_tr(lang, "  Enter 1..4.", "  Введите 1..4."))

    if not eof_hit and fps < max_src_fps - 0.01 and not getattr(args, "_fps_down_explicit", False):
        eof_hit = _prompt_fps_down_menu(max_src_fps, fps, args, lang=lang)

    args.fps = fps
    return fps


def prompt_join_seam_dialog(args, here, lang="en"):
    """Удобный диалог настроек видео-склейки (auto / manual / xfade / VFI) для join --dialog."""
    print("")
    print(_tr(lang, "=== Join: Video Seam settings ===", "=== Склейка (join): Настройки видео-стыков ==="))
    print(_tr(lang, "  1) auto        - smart per-seam join (CPU fades, duplicate trim)",
              "  1) auto        - умный разбор стыков (CPU, удаление дублей)"))
    print(_tr(lang, "  2) auto + morph - smart join with FILM morph bridges (ComfyUI)",
              "  2) auto + morph - умная склейка с морф-мостами FILM (ComfyUI)"))
    print(_tr(lang, "  3) auto + rife - smart join with RIFE transitions (ComfyUI)",
              "  3) auto + rife - умная склейка с RIFE-переходами (ComfyUI)"))
    print(_tr(lang, "  4) manual      - customize EVERY seam individually (video + audio)",
              "  4) manual      - ручная настройка КАЖДОГО стыка отдельно (видео + звук)"))
    print(_tr(lang, "  5) xfade       - uniform crossfade across all seams",
              "  5) xfade       - одинаковый кросс-фейд на всех стыках"))
    eof_hit = False
    while True:
        try:
            raw = input(_tr(lang, "Video seam mode [1..5, Enter=auto]: ",
                             "Режим видео-стыков [1..5, Enter=auto]: ")).strip().lower()
        except EOFError:
            eof_hit = True
            break
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if raw in ("", "1", "auto"):
            args.mode = "auto"
            break
        if raw in ("2", "morph"):
            args.mode = "auto"
            args.seam_mode = "morph"
            args.seam_vfi = "film"
            args.workflow = os.path.join(here, SEAM_WORKFLOWS[("morph", "film")])
            args._seam_vfi_explicit = True
            break
        if raw in ("3", "rife"):
            args.mode = "auto"
            args.seam_mode = "auto"
            args.seam_vfi = "rife"
            args.workflow = os.path.join(here, SEAM_WORKFLOWS[("morph", "rife")])
            args._seam_vfi_explicit = True
            break
        if raw in ("4", "manual"):
            args.mode = "manual"
            args.manual = True
            break
        if raw in ("5", "xfade"):
            args.mode = "xfade"
            try:
                xraw = input(_tr(lang, "  xfade length in ms [Enter=%d]: " % args.xfade_ms,
                                 "  Длина xfade в мс [Enter=%d]: " % args.xfade_ms)).strip()
                if xraw:
                    args.xfade_ms = max(20, int(xraw))
            except (EOFError, ValueError):
                pass
            break
        print(_tr(lang, "  Enter 1..5.", "  Введите 1..5."))

    if not eof_hit and getattr(args, "mode", "auto") == "auto":
        cur_len = getattr(args, "seam_length", "medium") or "medium"
        print(_tr(lang, "Seam transition length (non-linear scaling):",
                  "Длительность переходов стыка (нелинейный масштаб):"))
        print(_tr(lang, "  1) short   - compact fast joins", "  1) short   - короткие быстрые переходы"))
        print(_tr(lang, "  2) medium  - smart adaptive default", "  2) medium  - сбалансированный авто-расчёт (по умолч.)"))
        print(_tr(lang, "  3) long    - smooth extended bridges", "  3) long    - плавные удлинённые переходы"))
        print(_tr(lang, "  4) extra   - slow dramatic morph / fade bridges", "  4) extra   - широкие кинематографичные мосты"))
        len_map = {"1": "short", "2": "medium", "3": "long", "4": "extra"}
        while True:
            try:
                lraw = input(_tr(
                    lang,
                    "Transition length [1..4 or short/medium/long/extra, Enter=%s]: " % cur_len,
                    "Длительность склейки [1..4 или short/medium/long/extra, Enter=%s]: " % cur_len,
                )).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if lraw == "":
                args.seam_length = cur_len
                break
            if lraw in len_map:
                args.seam_length = len_map[lraw]
                break
            if lraw in ("short", "medium", "long", "extra"):
                args.seam_length = lraw
                break
            print(_tr(lang, "  Enter 1..4 or short / medium / long / extra.",
                      "  Введите 1..4 или short / medium / long / extra."))
    return not eof_hit


def prompt_join_audio_dialog(args, lang="en", has_morph=False):
    """Отдельный раздел Audio в диалоге join: режим звука, произвольная длина (мс) и форма кривой фейда."""
    print("")
    print(_tr(lang, "=== Join: Audio settings ===", "=== Склейка (join): Раздел Audio ==="))
    cur_mode = getattr(args, "audio_mode", "auto") or "auto"
    if getattr(args, "no_audio_crossfade", False):
        cur_mode = "cut"
    print(_tr(lang, "  1) auto      - smart adaptive audio (exact overlap / declick / morph bridge)",
              "  1) auto      - адаптивный звук (точное перекрытие / declick / морф-мост)"))
    print(_tr(lang, "  2) crossfade - overlapping audio crossfade with A/V tempo compensation",
              "  2) crossfade - нахлёстный кросс-фейд с компенсацией длины (без рассинхрона)"))
    print(_tr(lang, "  3) dip       - symmetric fade-out + fade-in dip at each seam",
              "  3) dip       - симметричный провал громкости на стыке"))
    print(_tr(lang, "  4) cut       - hard cut (silence on morph bridges)",
              "  4) cut       - жёсткий стык (тишина на морф-мостах)"))
    eof_hit = False
    while True:
        try:
            raw = input(_tr(lang, "Audio splice type [1..4, Enter=%s]: " % cur_mode,
                             "Тип склейки звука [1..4, Enter=%s]: " % cur_mode)).strip().lower()
        except EOFError:
            eof_hit = True
            break
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if raw == "":
            raw = cur_mode
        if raw in ("1", "auto"):
            args.audio_mode = "auto"
            args.no_audio_crossfade = False
            break
        if raw in ("2", "crossfade", "xfade"):
            args.audio_mode = "crossfade"
            args.no_audio_crossfade = False
            break
        if raw in ("3", "dip"):
            args.audio_mode = "dip"
            args.no_audio_crossfade = False
            break
        if raw in ("4", "cut", "none", "off"):
            args.audio_mode = "cut"
            args.no_audio_crossfade = True
            break
        print(_tr(lang, "  Enter 1..4 or auto / crossfade / dip / cut.",
                  "  Введите 1..4 или auto / crossfade / dip / cut."))

    if not eof_hit and args.audio_mode in ("crossfade", "dip"):
        def_ms = getattr(args, "audio_fade_ms", None)
        if def_ms is None:
            def_ms = 120 if args.audio_mode == "crossfade" else (getattr(args, "dip_ms", 60) or 60)
        while True:
            try:
                ms_raw = input(_tr(
                    lang,
                    "Audio fade/overlap length in ms (arbitrary, Enter=%d ms): " % def_ms,
                    "Длина аудио-фейда / кросс-фейда в мс (произвольная, Enter=%d мс): " % def_ms,
                )).strip()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if ms_raw == "":
                args.audio_fade_ms = int(def_ms)
                break
            try:
                val = int(round(float(ms_raw.lower().replace("ms", "").strip())))
                if val >= 0:
                    args.audio_fade_ms = val
                    break
            except ValueError:
                pass
            print(_tr(lang, "  Enter non-negative milliseconds (e.g. 150).",
                      "  Введите неотрицательное число мс (напр. 150)."))

        if not eof_hit and (args.audio_fade_ms or 0) > 0:
            cur_curve = getattr(args, "audio_curve", "qsin") or "qsin"
            print(_tr(lang, "Audio fade curve shape:", "Форма кривой фейда:"))
            print(_tr(lang, "  1) qsin (smooth S-curve, default)  2) tri (linear)  3) hsin  4) exp  5) log",
                      "  1) qsin (плавная S-кривая, по умолч.)  2) tri (линейная)  3) hsin  4) exp  5) log"))
            curve_map = {"1": "qsin", "2": "tri", "3": "hsin", "4": "exp", "5": "log"}
            while True:
                try:
                    craw = input(_tr(lang, "Fade curve [1..5 or name, Enter=%s]: " % cur_curve,
                                     "Кривая фейда [1..5 или имя, Enter=%s]: " % cur_curve)).strip().lower()
                except EOFError:
                    eof_hit = True
                    break
                except KeyboardInterrupt:
                    raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
                if craw == "":
                    args.audio_curve = cur_curve
                    break
                if craw in curve_map:
                    args.audio_curve = curve_map[craw]
                    break
                if craw in AUDIO_CURVES:
                    args.audio_curve = craw
                    break
                print(_tr(lang, "  Enter 1..5 or qsin / tri / hsin / exp / log.",
                          "  Введите 1..5 или qsin / tri / hsin / exp / log."))

    if not eof_hit and (has_morph or getattr(args, "seam_vfi", "none") != "none"):
        cur_ma = getattr(args, "morph_audio", "auto") or "auto"
        try:
            mraw = input(_tr(
                lang,
                "Morph bridge audio style [auto/stretch/ambient, Enter=%s]: " % cur_ma,
                "Озвучка морф-моста [auto/stretch/ambient, Enter=%s]: " % cur_ma,
            )).strip().lower()
        except EOFError:
            eof_hit = True
            mraw = ""
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if mraw in ("auto", "stretch", "ambient"):
            args.morph_audio = mraw

    if not eof_hit and args.audio_mode != "cut":
        cur_sil = getattr(args, "audio_silence", "off") or "off"
        print(_tr(
            lang,
            "Bridge/pull edge audio silence at seams (without cutting video frames):",
            "Аудио-подтяжка (сглаживание звуковых пустот на стыках без обрезки видео):",
        ))
        print(_tr(lang, "  1) off    - keep original clip edge pauses (default)",
                  "  1) off    - оставить исходные паузы краёв (по умолч.)"))
        print(_tr(lang, "  2) bridge - pull active sound across silent edge gaps (zero video trim)",
                  "  2) bridge - подтянуть звук через тихие края роликов (видео не режется)"))
        while True:
            try:
                sraw = input(_tr(
                    lang,
                    "Edge silence bridge [1..2 or off/bridge, Enter=%s]: " % cur_sil,
                    "Аудио-подтяжка [1..2 или off/bridge, Enter=%s]: " % cur_sil,
                )).strip().lower()
            except EOFError:
                eof_hit = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if sraw == "":
                args.audio_silence = cur_sil
                break
            if sraw in ("1", "off", "no", "none"):
                args.audio_silence = "off"
                break
            if sraw in ("2", "bridge", "pull", "trim", "on", "yes"):
                args.audio_silence = "bridge"
                break
            print(_tr(lang, "  Enter 1 (off) or 2 (bridge).", "  Введите 1 (off) или 2 (bridge)."))

    replay_a = ["--audio-mode", args.audio_mode]
    if getattr(args, "audio_fade_ms", None) is not None and args.audio_mode in ("crossfade", "dip"):
        replay_a.extend(["--audio-fade-ms", str(args.audio_fade_ms)])
    if getattr(args, "audio_curve", "qsin") != "qsin" and args.audio_mode in ("crossfade", "dip"):
        replay_a.extend(["--audio-curve", args.audio_curve])
    if getattr(args, "morph_audio", "auto") != "auto":
        replay_a.extend(["--morph-audio", args.morph_audio])
    if getattr(args, "audio_silence", "off") != "off":
        replay_a.extend(["--audio-silence", args.audio_silence])
    print(_tr(lang, "Audio config: %s" % " ".join(replay_a), "Параметры Audio: %s" % " ".join(replay_a)))
    return not eof_hit


# --------------------------------------------------------------------------- сборка
SMALL_W, SMALL_H = 160, 284
_FRAME_CACHE = {}


def _small_dims(target_size=None):
    if not target_size or not target_size[0] or not target_size[1]:
        return SMALL_W, SMALL_H
    tw, th = int(target_size[0]), int(target_size[1])
    if tw >= th:
        sw = 284
        sh = max(32, int(round(sw * float(th) / float(tw) / 2.0)) * 2)
    else:
        sh = 284
        sw = max(32, int(round(sh * float(tw) / float(th) / 2.0)) * 2)
    return sw, sh


def extract_small(path, start, count, target_size=None, fit="pad", crop_anchor="center"):
    """count кадров начиная с start, RGB24 уменьшенного размера - одним проходом ffmpeg."""
    sw, sh = _small_dims(target_size)
    if count <= 0:
        return np.zeros((0, sh, sw, 3), dtype=np.uint8) if np is not None else b""
    key = (path, start, count, sw, sh, (fit, crop_anchor) if target_size else "raw")
    if key in _FRAME_CACHE:
        return _FRAME_CACHE[key]
    parts = ["select=between(n\\,%d\\,%d)" % (start, start + count - 1)]
    if target_size and target_size[0] and target_size[1]:
        parts.append(_fit_vf_expr(sw, sh, fit=fit, crop_anchor=crop_anchor))
    else:
        parts.append("scale=%d:%d" % (sw, sh))
    vf = ",".join(parts)
    data = decode_frames(path, vf=vf, pix_fmt="rgb24", extra=["-frames:v", str(count)])
    need = sw * sh * 3
    n = len(data) // need
    if np is None:
        out = data[:n * need]
    else:
        out = np.frombuffer(data[:n * need], dtype=np.uint8).reshape(n, sh, sw, 3)
    _FRAME_CACHE[key] = out
    return out


# --------------------------------------------------------------------------- метрики стыка
# Пороги классификации стыка. Калиброваны на реальных роликах (см. README,
# раздел "Умный режим auto"). Метрики считаются по уменьшенным кадрам
# 160x284 с компенсацией сдвига камеры:
#   SSIM* - сходство по яркости и структуре. На плоских участках SSIM ~= 1
#           независимо от цвета, поэтому как основной признак он не годится;
#   ZNCC* - корреляция структур после вычитания среднего: устойчива к общей
#           яркости, но различает "тот же план" и "другая сцена";
#   dL    - изменение средней яркости (ночь -> день даёт большой скачок).
AUTO_ZNCC_SAME = 0.55        # ZNCC* >= порога: граничные кадры - один и тот же план
AUTO_ZNCC_SAME_HARD = 0.80   # >= порога: кадры почти совпадают - кандидат на резкий стык
AUTO_SSIM_SAME_HARD = 0.72   # минимальный SSIM* для резкого стыка (ниже - сглаживание/мини-морф)
AUTO_JUMP_RATIO = 3.0        # отношение скачка на стыке (MAE) к внутриклиповому шагу
AUTO_SSIM_DROP = 0.15        # падение SSIM* относительно внутриклиповой нормы (intra_ssim - SSIM*)
AUTO_SHIFT_JUMP = 1.0        # сдвиг камеры (px на уменьшенном кадре) при заметном скачке -> микро-рывок
AUTO_LUMA_JUMP = 25.0        # скачок средней яркости, при котором нужна длинная склейка
AUTO_MAX_SHIFT = 5           # компенсация сдвига камеры, пикселей уменьшенного кадра


def _uniform_filter(a, k):
    """Среднее по окну k x k (k нечётное); крайние пиксели дублируются."""
    r = k // 2
    h, w = a.shape
    pad = np.pad(a, ((r, r), (0, 0)), mode="edge")
    cs = np.cumsum(pad, axis=0)
    cs = np.concatenate([np.zeros((1, w), dtype=cs.dtype), cs], axis=0)
    out = (cs[k:] - cs[:-k]) / float(k)
    pad = np.pad(out, ((0, 0), (r, r)), mode="edge")
    cs = np.cumsum(pad, axis=1)
    cs = np.concatenate([np.zeros((h, 1), dtype=cs.dtype), cs], axis=1)
    return (cs[:, k:] - cs[:, :-k]) / float(k)


def ssim_score(a, b, k=7):
    """SSIM двух серых кадров (float 0..255) - mean по локальным окнам 7x7."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = _uniform_filter(a, k)
    mu2 = _uniform_filter(b, k)
    mu1s = mu1 * mu1
    mu2s = mu2 * mu2
    mu12 = mu1 * mu2
    s1 = _uniform_filter(a * a, k) - mu1s
    s2 = _uniform_filter(b * b, k) - mu2s
    s12 = _uniform_filter(a * b, k) - mu12
    num = (2.0 * mu12 + c1) * (2.0 * s12 + c2)
    den = (mu1s + mu2s + c1) * (s1 + s2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _zncc(a, b):
    """Корреляция структур кадров после вычитания среднего (ZNCC)."""
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if den <= 0:
        return 0.0
    return float((a * b).sum() / den)


def _shift_grid(h, w, max_shift=AUTO_MAX_SHIFT):
    """Сетка сдвигов: (dx, dy, срез A, срез B). Компенсирует наезд камеры."""
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            if dy >= 0:
                ar0, ar1, br0, br1 = 0, h - dy, dy, h
            else:
                ar0, ar1, br0, br1 = -dy, h, 0, h + dy
            if dx >= 0:
                ac0, ac1, bc0, bc1 = 0, w - dx, dx, w
            else:
                ac0, ac1, bc0, bc1 = -dx, w, 0, w + dx
            if (ar1 - ar0) < 16 or (ac1 - ac0) < 16:
                continue
            yield dx, dy, (slice(ar0, ar1), slice(ac0, ac1)), (slice(br0, br1), slice(bc0, bc1))


def seam_metrics(path_a, index_a, path_b, index_b, target_size=None, fit="pad", crop_anchor="center"):
    """Метрики граничных кадров стыка + сравнение с внутриклиповым движением.

    Возвращает SSIM*, ZNCC* (оба - лучшие по сетке сдвигов), сдвиг, изменение
    средней яркости, а также внутриклиповую норму (intra_mae, intra_ssim),
    jump_ratio = seam_mae / max(intra_mae, 0.5) и ssim_drop = intra_ssim - SSIM*.
    """
    out = {"ssim": None, "zncc": None, "dluma": None,
           "shift_dx": 0, "shift_dy": 0, "zncc_shift_dx": 0, "zncc_shift_dy": 0,
           "intra_mae": None, "intra_ssim": None,
           "jump_ratio": None, "ssim_drop": None}
    if np is None or index_a < 0 or index_b < 0:
        return out
    sa = max(0, index_a - 3)
    ca = index_a - sa + 1
    try:
        A = extract_small(path_a, sa, ca, target_size=target_size, fit=fit, crop_anchor=crop_anchor)
        B = extract_small(path_b, index_b, 4, target_size=target_size, fit=fit, crop_anchor=crop_anchor)
    except Exception:
        return out
    if len(A) == 0 or len(B) == 0:
        return out
    a_gray = [f.astype(np.float32).mean(axis=2) for f in A]
    b_gray = [f.astype(np.float32).mean(axis=2) for f in B]
    a = a_gray[-1]
    b = b_gray[0]
    best_ssim = (-2.0, 0, 0)
    best_zncc = (-2.0, 0, 0)
    for dx, dy, ra, rb in _shift_grid(a.shape[0], a.shape[1]):
        s = ssim_score(a[ra], b[rb])
        if s > best_ssim[0]:
            best_ssim = (s, dx, dy)
        z = _zncc(a[ra], b[rb])
        if z > best_zncc[0]:
            best_zncc = (z, dx, dy)
    out["ssim"] = float(round(best_ssim[0], 4))
    out["shift_dx"] = int(best_ssim[1])
    out["shift_dy"] = int(best_ssim[2])
    out["zncc"] = float(round(best_zncc[0], 4))
    out["zncc_shift_dx"] = int(best_zncc[1])
    out["zncc_shift_dy"] = int(best_zncc[2])
    out["dluma"] = float(round(abs(float(a.mean()) - float(b.mean())), 2))

    # Естественный межкадровый шаг на хвосте A и голове B (чтобы отличать
    # плавное продолжение от реального скачка/ступеньки на стыке)
    intra_maes = []
    intra_ssims = []
    for seq in (a_gray, b_gray):
        for k in range(len(seq) - 1):
            intra_maes.append(float(np.abs(seq[k] - seq[k + 1]).mean()))
            intra_ssims.append(ssim_score(seq[k], seq[k + 1]))
    if intra_maes:
        seam_mae = float(np.abs(a - b).mean())
        intra_mae = float(np.median(intra_maes))
        intra_ssim = float(np.median(intra_ssims))
        out["intra_mae"] = float(round(intra_mae, 3))
        out["intra_ssim"] = float(round(intra_ssim, 4))
        out["jump_ratio"] = float(round(seam_mae / max(intra_mae, 0.5), 2))
        out["ssim_drop"] = float(round(intra_ssim - best_ssim[0], 4))
    return out


def classify_seam(seam, metrics):
    """Класс стыка.

    duplicate  - общий кадр (PSNR >= --match-db): склейка кадр в кадр;
    same_plan  - два кадра одного плана (два дубля одного кадра): интерполятор
                 здесь даёт двойные контуры или стойку, нужен резкий стык
                 или статичное растворение;
    different  - разные планы: нужен настоящий переход (морф).

    Признак - ZNCC* (корреляция структур): у "одного плана" она 0.8-0.95,
    у разных сцен - около нуля или ниже.
    """
    if seam.get("matched"):
        return "duplicate"
    zncc = metrics.get("zncc")
    if zncc is None:
        # нет numpy - метрики недоступны, ведём себя как раньше: растворение
        return "same_plan"
    if zncc >= AUTO_ZNCC_SAME:
        return "same_plan"
    return "different"


def seam_search(path_a, a_start, a_count, path_b, b_start, b_count, match_db,
                target_size=None, fit="pad", crop_anchor="center"):
    """Ищет общий кадр в хвосте A и голове B.

    Базовая пара - последний кадр A и первый кадр B (как раньше). С окном поиска
    дополнительно проверяются все пары (хвост A) x (голова B): если лучшая пара
    не граничная, ролики "разъехались" по времени, общий кадр лежит со сдвигом -
    тогда склейка идёт по найденной точке, а лишние кадры по краям обрезаются.

    Возвращает: psnr_db, mae, matched, a_index, b_index, shifted, pairs."""
    base_a = max(a_start + a_count - 1, 0)
    base_b = b_start
    res = {"psnr_db": None, "mae": None, "matched": False,
           "a_index": base_a, "b_index": base_b,
           "shifted": False, "pairs": 0}
    if a_count <= 0 or b_count <= 0:
        return res
    if np is None:
        # без numpy сравниваем хотя бы граничную пару на байтах
        raw_a = extract_small(path_a, base_a, 1, target_size=target_size, fit=fit, crop_anchor=crop_anchor)
        raw_b = extract_small(path_b, base_b, 1, target_size=target_size, fit=fit, crop_anchor=crop_anchor)
        if raw_a and raw_b:
            cmp_res = compare_frames(raw_a, raw_b)
            ps = 99.0 if cmp_res["psnr_db"] is None else float(cmp_res["psnr_db"])
            res.update({
                "psnr_db": round(ps, 2),
                "mae": cmp_res["mae"],
                "matched": bool(ps >= match_db),
                "pairs": 1,
            })
        return res
    A = extract_small(path_a, a_start, a_count, target_size=target_size, fit=fit, crop_anchor=crop_anchor)
    B = extract_small(path_b, b_start, b_count, target_size=target_size, fit=fit, crop_anchor=crop_anchor)
    if len(A) == 0 or len(B) == 0:
        return res
    Af = A.reshape(len(A), -1).astype(np.float32)
    Bf = B.reshape(len(B), -1).astype(np.float32)

    def _psnr(i, j):
        d = Af[i] - Bf[j]
        mse = float((d * d).mean())
        return 99.0 if mse <= 0.0 else 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-9))

    # базовая пара: последний кадр A и первый кадр B
    base_i = len(Af) - 1
    base_j = 0
    base_ps = _psnr(base_i, base_j)
    if base_ps >= match_db:
        # граница уже совпадает - искать сдвиг не нужно, иначе можно срезать лишнее
        best_ps, best_i, best_j = base_ps, base_i, base_j
    else:
        best_ps, best_i, best_j = -1.0, base_i, base_j
        for i in range(len(Af)):
            d = Af[i][None, :] - Bf
            mse = (d * d).mean(axis=1)
            ps = np.where(mse <= 0.0, 99.0, 10.0 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-9)))
            j = int(np.argmax(ps))
            if float(ps[j]) > best_ps:
                best_ps, best_i, best_j = float(ps[j]), i, j
    a_index = a_start + best_i
    b_index = b_start + best_j
    matched = bool(best_ps >= match_db)
    # Если совпадения >= match_db нет, метрики psnr_db/mae должны соответствовать
    # реальной граничной паре (base_a, base_b), иначе в отчёт попадала пара со сдвигом
    use_i = best_i if matched else base_i
    use_j = best_j if matched else base_j
    use_ps = best_ps if matched else base_ps
    mae = float(np.abs(Af[use_i] - Bf[use_j]).mean())
    # приводим к обычным python-типам: numpy.bool_ и numpy.float64 в JSON не годятся
    res.update({"psnr_db": float(round(float(use_ps), 2)),
                "mae": float(round(float(mae), 4)),
                "matched": matched, "pairs": len(A) * len(B),
                "a_index": a_index if matched else (a_start + base_i),
                "b_index": b_index if matched else (b_start + base_j),
                "shifted": bool(matched and (a_index != a_start + base_i
                                             or b_index != b_start + base_j))})
    if not matched and best_ps > base_ps + 0.5:
        res["best_window_psnr_db"] = float(round(float(best_ps), 2))
        res["best_window_pair"] = [int(a_index), int(b_index)]
    return res



SEAM_ACTIONS = ("cut", "fade", "morph", "crossfade", "exact")


def morph_block_reason(args, here):
    """Почему морф недоступен (None - если доступен)."""
    if getattr(args, "_vfi_block_reason", None):
        return args._vfi_block_reason
    backend = getattr(args, "seam_vfi", "none")
    if backend == "none":
        return _msg("ComfyUI is disabled (--seam-vfi none)", "ComfyUI не задан (--seam-vfi none)")
    if getattr(args, "no_auto_morph", False):
        return _msg("morph disabled (--no-auto-morph)", "морф запрещён (--no-auto-morph)")
    if not getattr(args, "audio_only", False):
        comfy_input = getattr(args, "comfy_input", None)
        if comfy_input:
            if not os.path.isdir(comfy_input):
                return _msg("--comfy-input directory not found: %s" % comfy_input,
                            "папка --comfy-input не найдена: %s" % comfy_input)
        elif not getattr(args, "comfy_url", None):
            return _msg("--comfy-url is not set", "не задан --comfy-url")
    wf = getattr(args, "user_workflow", None) or os.path.join(here, SEAM_WORKFLOWS[("morph", backend)])
    if not os.path.exists(wf):
        return _msg("morph workflow not found", "нет воркфлоу морфа")
    return None


def vfi_crossfade_block_reason(args, here):
    """Почему VFI-кроссфейд через ComfyUI недоступен (None - если доступен)."""
    if getattr(args, "_vfi_block_reason", None):
        return args._vfi_block_reason
    backend = getattr(args, "seam_vfi", "none")
    if backend == "none":
        return _msg("ComfyUI is disabled (--seam-vfi none)", "ComfyUI не задан (--seam-vfi none)")
    if not getattr(args, "audio_only", False):
        comfy_input = getattr(args, "comfy_input", None)
        if comfy_input:
            if not os.path.isdir(comfy_input):
                return _msg("--comfy-input directory not found: %s" % comfy_input,
                            "папка --comfy-input не найдена: %s" % comfy_input)
        elif not getattr(args, "comfy_url", None):
            return _msg("--comfy-url is not set", "не задан --comfy-url")
    wf = getattr(args, "user_workflow", None) or os.path.join(here, SEAM_WORKFLOWS[("crossfade", backend)])
    if not os.path.exists(wf):
        return _msg("seam VFI crossfade workflow not found", "нет воркфлоу интерполяции стыка")
    return None


def parse_seam_override_details(text, fps=24.0):
    """Расширенный разбор --seam-override с поддержкой fps-независимых единиц и пресетов.

    Понимает:
      - новый формат: 1:fade@400ms, 1:morph@M12, 1:crossfade@K24, 1:cut, 1:exact
      - имена пресетов: 1:fade_medium, 1:morph_short, 1:crossfade_long
      - старый формат (в кадрах): 1:fade:10, 1:morph:16, 1:crossfade:24
    Возвращает {idx: (action, value, meta_dict)}.
    """
    out = {}
    if not text:
        return out
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise SystemExit("не разобран --seam-override: %s" % part)
        idx_s, rest = part.split(":", 1)
        try:
            idx = int(idx_s.strip())
        except ValueError:
            raise SystemExit("не разобран --seam-override: %s" % part)
        if idx < 1:
            raise SystemExit("номер стыка в --seam-override начинается с 1: %s" % part)
        rest = rest.strip()
        rest_low = rest.lower()
        # 1. Прямое имя пресета (например, 1:fade_medium, 1:morph_short)
        if rest_low in sp.SEAM_PRESETS:
            act, val, meta = sp.preset_to_choice(rest_low, fps)
            out[idx] = (act, val, meta)
            continue

        # 2. Разбор action[@val] или action[:val]
        raw_val = None
        if "@" in rest_low:
            act_s, raw_val = rest_low.split("@", 1)
        elif ":" in rest_low:
            act_s, raw_val = rest_low.split(":", 1)
        else:
            act_s = rest_low
        action = act_s.strip()
        if action not in SEAM_ACTIONS:
            raise SystemExit("неизвестное действие в --seam-override: %s (допустимо: %s или пресет)"
                             % (action, ", ".join(SEAM_ACTIONS)))

        value = None
        meta = {}
        if raw_val is not None and raw_val.strip():
            rv = raw_val.strip()
            if rv in sp.SEAM_PRESETS and sp.SEAM_PRESETS[rv]["family"] == action:
                _, value, meta = sp.preset_to_choice(rv, fps)
            elif action == "fade" and rv.endswith("ms"):
                try:
                    ms = float(rv[:-2].strip())
                except ValueError:
                    raise SystemExit("не разобран --seam-override: %s" % part)
                if ms <= 0:
                    raise SystemExit("--seam-override: для fade длительность в мс должна быть > 0: %s" % part)
                value = sp.ms_to_frames(ms, fps)
                meta["fade_ms"] = int(round(ms))
            elif action == "morph" and rv.startswith("m") and len(rv) > 1:
                try:
                    value = int(rv[1:])
                except ValueError:
                    raise SystemExit("не разобран --seam-override: %s" % part)
                if value < 2:
                    raise SystemExit("--seam-override: для morph множитель должен быть >= 2: %s" % part)
            elif action == "crossfade" and rv.startswith("k") and len(rv) > 1:
                try:
                    value = int(rv[1:])
                except ValueError:
                    raise SystemExit("не разобран --seam-override: %s" % part)
                if value < 2:
                    raise SystemExit("--seam-override: для crossfade зона должна быть >= 2: %s" % part)
            else:
                try:
                    value = int(rv)
                except ValueError:
                    raise SystemExit("не разобран --seam-override: %s" % part)
                if action == "morph" and value < 2:
                    raise SystemExit("--seam-override: для morph множитель должен быть >= 2: %s" % part)
                if action == "crossfade" and value < 2:
                    raise SystemExit("--seam-override: для crossfade зона должна быть >= 2: %s" % part)
                if action == "fade" and value < 1:
                    raise SystemExit("--seam-override: для fade зона должна быть >= 1: %s" % part)
        out[idx] = (action, value, meta)
    return out


def parse_seam_overrides(text, fps=24.0):
    """Разбор --seam-override: "1:cut,2:morph:16" -> {1: ("cut", None), 2: ("morph", 16)}."""
    details = parse_seam_override_details(text, fps=fps)
    return {idx: (act, val) for idx, (act, val, _) in details.items()}


def _apply_seam_choice(s, action, value, args, fps, here, label="ручная правка",
                       preset_meta=None, preset_source="manual"):
    """Применяет выбранное действие (cut/exact/fade/crossfade/morph) к записи стыка."""
    fade = max(1, int(round(args.fade_ms / 1000.0 * fps)))
    backend = getattr(args, "seam_vfi", "none")
    user_wf = getattr(args, "user_workflow", None)
    morph_wf = user_wf or (os.path.join(here, SEAM_WORKFLOWS[("morph", backend)])
                           if backend != "none" else None)
    cf_wf = user_wf or (os.path.join(here, SEAM_WORKFLOWS[("crossfade", backend)])
                        if backend != "none" else None)
    morph_mult = getattr(args, "seam_multiplier", None)
    if morph_wf and os.path.exists(morph_wf) and morph_mult is None:
        morph_mult = workflow_vfi_multiplier(morph_wf)
    morph_mult = morph_mult or 12

    s.pop("workflow", None)
    s.pop("multiplier", None)
    s.pop("fade_ms", None)
    s.pop("preset_explicit_match", None)
    meta = dict(preset_meta or {})
    if action == "cut":
        s["action"], s["zone"] = "hard_cut", 0
        s["reason"] = "%s: резкий стык" % label
    elif action == "exact":
        s["action"], s["zone"] = "drop_duplicate", 0
        s["reason"] = "%s: склейка кадр в кадр" % label
    elif action == "fade":
        s["action"] = "soft_fade"
        s["zone"] = max(1, int(value)) if value else fade
        fms = meta.get("fade_ms") or sp.frames_to_ms(s["zone"], fps)
        s["fade_ms"] = int(fms)
        s["reason"] = "%s: растворение %d мс (%d кадров)" % (label, fms, s["zone"])
    elif action == "crossfade":
        why = vfi_crossfade_block_reason(args, here)
        if why:
            raise SystemExit("crossfade на стыке %d невозможен: %s" % (s["index"] + 1, why))
        z = max(2, int(value)) if value else max(2, int(getattr(args, "rife_k", 24)))
        s["action"], s["zone"] = "vfi_morph", z
        s["workflow"] = cf_wf
        s["reason"] = "%s: VFI-растворение (зона K=%d кадров)" % (label, z)
    elif action == "morph":
        why = morph_block_reason(args, here)
        if why:
            raise SystemExit("морф на стыке %d невозможен: %s" % (s["index"] + 1, why))
        mult = int(value) if value else morph_mult
        if mult < 2:
            raise SystemExit("множитель морфа должен быть >= 2 (вставка моста Z = M-1)")
        z_bridge = mult - 1
        s["action"], s["zone"] = "morph", z_bridge
        s["workflow"], s["multiplier"] = morph_wf, mult
        s["reason"] = "%s: морф-мост (+%d кадров, M=%d)" % (label, z_bridge, mult)
    if meta.get("preset"):
        s["preset"] = meta["preset"]
        s["preset_explicit_match"] = True
    else:
        s["preset"] = sp.nearest_preset_for_seam(s, fps)
    s["preset_source"] = preset_source
    return s


def plan_seams(seams, args, fps, here):
    """Решает по КАЖДОМУ стыку отдельно, что делать.

    Заполняет у каждого стыка action, zone, workflow, multiplier, reason.
    Правила:
      duplicate (общий кадр)      -> склейка кадр в кадр, зона 0;
      same_plan  (один план)      -> резкий стык (если ZNCC* >= 0.80 и SSIM* >= 0.50)
                                   или короткое растворение;
                                   интерполятор не зовём - он размажет кадр;
      different (разные планы)    -> морф-мост через ComfyUI (+Z = M-1 кадров,
                                   исходные кадры A и B не вырезаются);
                                   если ComfyUI не настроен - длинное растворение.
    """
    seam_length = getattr(args, "seam_length", "medium") or "medium"
    if seam_length not in ("short", "medium", "long", "extra"):
        seam_length = "medium"
    # Нелинейные коэффициенты: для одного плана (same_plan) рост сдержан, чтобы не смазать кадр;
    # для разных сцен (different) рост круче (short < medium < long < extra).
    _same_morph_caps = {
        "short": {"small": 3, "medium": 4, "large": 4},
        "medium": {"small": 3, "medium": 5, "large": 6},
        "long": {"small": 4, "medium": 7, "large": 9},
        "extra": {"small": 5, "medium": 9, "large": 12},
    }[seam_length]
    _same_zone_scale = {"short": 0.65, "medium": 1.0, "long": 1.38, "extra": 1.80}[seam_length]
    _diff_morph_scale = {"short": 0.50, "medium": 1.0, "long": 1.67, "extra": 2.67}[seam_length]
    _diff_vfi_scale = {"short": 0.55, "medium": 1.0, "long": 1.55, "extra": 2.25}[seam_length]
    _diff_fade_scale = {"short": 0.60, "medium": 1.0, "long": 1.60, "extra": 2.40}[seam_length]

    fade = max(1, int(round(args.fade_ms / 1000.0 * fps)))
    long_fade = max(fade + 2, int(round(fade * 1.5)))
    long_fade_same = max(2, int(round(long_fade * _same_zone_scale))) if seam_length != "medium" else long_fade
    long_fade_diff = max(2, int(round(long_fade * _diff_fade_scale))) if seam_length != "medium" else long_fade
    backend = getattr(args, "seam_vfi", "none")
    tool = getattr(args, "seam_mode", "auto")
    auto_cut = getattr(args, "auto_cut", "auto")
    user_wf = getattr(args, "user_workflow", None)
    morph_wf = None
    if backend != "none":
        morph_wf = user_wf or os.path.join(here, SEAM_WORKFLOWS[("morph", backend)])
    morph_mult = getattr(args, "seam_multiplier", None)
    if morph_wf and os.path.exists(morph_wf) and morph_mult is None:
        morph_mult = workflow_vfi_multiplier(morph_wf)
    morph_mult = morph_mult or 12
    if morph_mult < 2:
        raise SystemExit("в режиме auto множитель морфа должен быть >= 2 (мост Z = M-1), "
                         "задайте --seam-multiplier")
    comfy_in = getattr(args, "comfy_input", None)
    if comfy_in:
        comfy_ready = os.path.isdir(comfy_in) and not getattr(args, "_vfi_block_reason", None)
    else:
        comfy_ready = bool(getattr(args, "comfy_url", None)) and not getattr(args, "_vfi_block_reason", None)
    no_morph = bool(getattr(args, "no_auto_morph", False))

    def _why_morph_off():
        return morph_block_reason(args, here) or _msg("morph unavailable", "морф недоступен")

    for s in seams:
        s.setdefault("class", "different")
        s.setdefault("ssim", None)
        s.pop("workflow", None)
        s.pop("multiplier", None)
        cls = s["class"]
        ssim = s.get("ssim")
        ssim_txt = ("%.3f" % ssim) if ssim is not None else "н/д"
        zncc = s.get("zncc")
        zncc_txt = ("%+.3f" % zncc) if zncc is not None else "н/д"
        if cls == "duplicate":
            s["action"] = "drop_duplicate"
            s["zone"] = 0
            s["reason"] = ("общий кадр (PSNR %s дБ) - склейка кадр в кадр"
                           % s.get("psnr_db"))
        elif cls == "same_plan":
            dluma = s.get("dluma")
            jump_ratio = s.get("jump_ratio")
            ssim_drop = s.get("ssim_drop")
            shift_dx = s.get("shift_dx") or 0
            shift_dy = s.get("shift_dy") or 0
            shift_mag = math.hypot(shift_dx, shift_dy)
            if dluma is not None and dluma >= AUTO_LUMA_JUMP:
                # тот же план, но скачок яркости (ночь -> день): классическое
                # растворение, причём подлиннее - им переход и прячут
                if auto_cut == "hard":
                    s["action"], s["zone"] = "hard_cut", 0
                    s["reason"] = ("тот же план (ZNCC* %s), скачок яркости %.0f - "
                                   "принудительно резкий стык (--auto-cut hard)"
                                   % (zncc_txt, dluma))
                else:
                    s["action"] = "soft_fade"
                    s["zone"] = long_fade_same
                    s["reason"] = ("тот же план (ZNCC* %s), но скачок яркости %.0f - "
                                   "растворение %d кадров"
                                   % (zncc_txt, dluma, long_fade_same))
            else:
                jump_level = None
                if ((ssim is not None and ssim < 0.55)
                        or (ssim_drop is not None and ssim_drop >= 0.35)
                        or (jump_ratio is not None and jump_ratio >= 6.0)
                        or shift_mag >= 2.5):
                    jump_level = "large"
                elif ((ssim is not None and ssim < AUTO_SSIM_SAME_HARD)
                      or (ssim_drop is not None and ssim_drop >= AUTO_SSIM_DROP)
                      or (jump_ratio is not None and jump_ratio >= AUTO_JUMP_RATIO)
                      or zncc is None
                      or zncc < AUTO_ZNCC_SAME_HARD):
                    jump_level = "medium"
                elif shift_mag >= AUTO_SHIFT_JUMP and jump_ratio is not None and jump_ratio >= 2.0:
                    jump_level = "small"
                forced = False
                if auto_cut == "hard":
                    jump_level = None          # принудительно резкий стык
                    forced = True
                elif auto_cut == "fade" and jump_level is None:
                    jump_level = "medium"      # никогда не резкий стык
                    forced = True

                if jump_level is None:
                    # кадры совпадают и по структуре (ZNCC*), и по шагу движения - резкий стык
                    s["action"] = "hard_cut"
                    s["zone"] = 0
                    if forced:
                        s["reason"] = ("принудительно резкий стык (--auto-cut hard): "
                                       "ZNCC* %s, SSIM* %s" % (zncc_txt, ssim_txt))
                    else:
                        s["reason"] = ("кадры совпадают (ZNCC* %s, SSIM* %s, dL %.1f) - резкий стык"
                                       % (zncc_txt, ssim_txt, dluma or 0.0))
                else:
                    jump_info = []
                    if jump_ratio is not None:
                        jump_info.append("x%.1f" % jump_ratio)
                    if ssim_drop is not None and ssim_drop >= AUTO_SSIM_DROP:
                        jump_info.append("dSSIM %.2f" % ssim_drop)
                    if shift_mag >= AUTO_SHIFT_JUMP:
                        jump_info.append("сдвиг (%+d,%+d)" % (shift_dx, shift_dy))
                    info_txt = (", ".join(jump_info)) if jump_info else ("SSIM* %s" % ssim_txt)

                    cf_wf = user_wf or (os.path.join(here, SEAM_WORKFLOWS[("crossfade", backend)])
                                        if backend != "none" else None)
                    if (tool in ("auto", "morph") and morph_wf and os.path.exists(morph_wf)
                            and comfy_ready and not no_morph):
                        cap = _same_morph_caps[jump_level]
                        scaled_m = morph_mult if seam_length == "medium" else max(2, int(round(morph_mult * _same_zone_scale)))
                        mult = max(2, min(scaled_m if morph_mult < cap else cap, cap))
                        zone = mult - 1
                        s["action"] = "morph"
                        s["zone"] = zone
                        s["workflow"] = morph_wf
                        s["multiplier"] = mult
                        s["reason"] = ("тот же план, но скачок (%s, SSIM* %s) - "
                                       "адаптивный мини-морф %d кадров (M=%d)"
                                       % (info_txt, ssim_txt, zone, mult))
                    elif (tool == "crossfade" and cf_wf and os.path.exists(cf_wf)
                            and comfy_ready and not no_morph):
                        base_cap_z = {"small": 4, "medium": 8, "large": 12}[jump_level]
                        cap_z = max(2, int(round(base_cap_z * _same_zone_scale))) if seam_length != "medium" else base_cap_z
                        base_rk = int(getattr(args, "rife_k", 24))
                        scaled_rk = base_rk if seam_length == "medium" else max(2, int(round(base_rk * _same_zone_scale)))
                        zone = max(2, min(scaled_rk, cap_z))
                        s["action"] = "vfi_morph"
                        s["zone"] = zone
                        s["workflow"] = cf_wf
                        s["reason"] = ("тот же план, но скачок (%s, SSIM* %s) - "
                                       "сглаживание с интерполяцией %d кадров"
                                       % (info_txt, ssim_txt, zone))
                    else:
                        fade_len = {
                            "small": max(3, min(fade, 4)),
                            "medium": max(4, min(fade, 8)),
                            "large": fade,
                        }[jump_level]
                        if seam_length != "medium":
                            fade_len = max(2, int(round(fade_len * _same_zone_scale)))
                        s["action"] = "soft_fade"
                        s["zone"] = fade_len
                        s["reason"] = ("тот же план, но скачок (%s, SSIM* %s) - "
                                       "сглаживающее растворение %d кадров"
                                       % (info_txt, ssim_txt, fade_len))
                    if forced and auto_cut == "fade":
                        s["reason"] = (s.get("reason") or "") + " (--auto-cut fade)"
        else:
            wf = None
            mult = None
            zone = 0
            eff_diff_mult = morph_mult if seam_length == "medium" else max(3, int(round(morph_mult * _diff_morph_scale)))
            eff_diff_rk = max(2, int(getattr(args, "rife_k", 24)))
            if seam_length != "medium":
                eff_diff_rk = max(3, int(round(eff_diff_rk * _diff_vfi_scale)))
            if tool == "morph":
                if morph_wf and os.path.exists(morph_wf) and comfy_ready and not no_morph:
                    wf, mult = morph_wf, eff_diff_mult
                    zone = mult - 1
            elif tool == "crossfade":
                cf_wf = user_wf or (os.path.join(here, SEAM_WORKFLOWS[("crossfade", backend)])
                                    if backend != "none" else None)
                if cf_wf and os.path.exists(cf_wf) and comfy_ready and not no_morph:
                    wf = cf_wf
                    zone = eff_diff_rk
            else:                                   # tool == "auto"
                if morph_wf and os.path.exists(morph_wf) and comfy_ready and not no_morph:
                    wf, mult = morph_wf, eff_diff_mult
                    zone = mult - 1
            if wf:
                s["action"] = "morph" if tool != "crossfade" else "vfi_morph"
                s["zone"] = zone
                s["workflow"] = wf
                if mult:
                    s["multiplier"] = mult
                s["reason"] = ("разные планы (ZNCC* %s) - %s (%d кадров)"
                               % (zncc_txt, "морф-мост без обрезки" if s["action"] == "morph"
                                  else "растворение с интерполяцией", zone))
            else:
                s["action"] = "soft_fade"
                s["zone"] = long_fade_diff
                s["reason"] = ("разные планы (ZNCC* %s) - %s, поэтому статичное растворение "
                               "%d кадров" % (zncc_txt, _why_morph_off(), long_fade_diff))

    for s in seams:
        if s.get("action") == "soft_fade" and "fade_ms" not in s:
            s["fade_ms"] = sp.frames_to_ms(max(1, int(s.get("zone") or 1)), fps)
        s["preset"] = sp.nearest_preset_for_seam(s, fps)
        s["preset_source"] = "auto"

    # Глобальный пресет по умолчанию (--seam-preset), если задан
    seam_preset = getattr(args, "seam_preset", None)
    if seam_preset:
        act_p, val_p, meta_p = sp.preset_to_choice(seam_preset, fps)
        for s in seams:
            _apply_seam_choice(
                s, act_p, val_p, args, fps, here,
                label="пресет %s" % seam_preset, preset_meta=meta_p, preset_source="preset",
            )

    # ручные правки (--seam-override) - поверх решения планировщика
    for idx, (action, value, meta) in parse_seam_override_details(
            getattr(args, "seam_override", None), fps=fps).items():
        if idx > len(seams):
            raise SystemExit("--seam-override: стыков в цепочке %d, а указан стык %d"
                             % (len(seams), idx))
        _apply_seam_choice(
            seams[idx - 1], action, value, args, fps, here,
            label="ручная правка", preset_meta=meta, preset_source="manual",
        )
    return seams


def enforce_zone_budget(seams, keep):
    """Следит, чтобы соседние зоны переходов не съели ролик целиком и не перекрылись."""
    n = len(keep)
    for i in range(n):
        avail = max(keep[i][1] - keep[i][0], 0)
        left = seams[i - 1]["zone"] if (i > 0 and seams[i - 1].get("action") != "morph") else 0
        right = seams[i]["zone"] if (i < n - 1 and seams[i].get("action") != "morph") else 0
        max_sum = max(avail - 1, 0)
        if left + right <= max_sum:
            continue
        # Сначала ужимаем soft_fade; если впритык - сокращаем пропорционально
        excess = (left + right) - max_sum
        if i > 0 and seams[i - 1]["zone"] and seams[i - 1]["action"] == "soft_fade" and excess > 0:
            cut_l = min(seams[i - 1]["zone"] - 1, excess)
            if cut_l > 0:
                seams[i - 1]["zone"] -= cut_l
                excess -= cut_l
        if i < n - 1 and seams[i]["zone"] and seams[i]["action"] == "soft_fade" and excess > 0:
            cut_r = min(seams[i]["zone"] - 1, excess)
            if cut_r > 0:
                seams[i]["zone"] -= cut_r
                excess -= cut_r
        if excess > 0:
            for idx in (i - 1, i):
                if 0 <= idx < len(seams) and seams[idx]["zone"] and seams[idx].get("action") != "morph" and excess > 0:
                    if seams[idx]["action"] == "vfi_morph":
                        seams[idx]["action"] = "soft_fade"
                        seams[idx].pop("workflow", None)
                        seams[idx].pop("multiplier", None)
                    take = min(seams[idx]["zone"], excess)
                    seams[idx]["zone"] -= take
                    excess -= take
                    if seams[idx]["zone"] == 0:
                        seams[idx]["action"] = "hard_cut"
                    seams[idx]["reason"] = ((seams[idx].get("reason") or "") +
                                            "; зона урезана по длине ролика")
    return seams


def _override_token(s, fps=24.0):
    act = s.get("action")
    idx = s["index"] + 1
    if act == "hard_cut":
        return "%d:cut" % idx
    if act == "drop_duplicate":
        return "%d:exact" % idx
    if act == "soft_fade":
        fms = s.get("fade_ms") or sp.frames_to_ms(max(1, int(s.get("zone") or 1)), fps)
        return "%d:fade@%dms" % (idx, int(fms))
    if act == "vfi_morph":
        return "%d:crossfade@K%d" % (idx, max(2, int(s.get("zone") or 24)))
    if act == "morph":
        mult = s.get("multiplier") or max(2, int(s.get("zone") or 11) + 1)
        return "%d:morph@M%d" % (idx, mult)
    return "%d:cut" % idx


def choose_vfi_backend(args, here, lang="en"):
    """Спрашивает движок интерполяции (FILM/RIFE), если он не задан, но ComfyUI настроен.

    Нужно для ручного режима: пользователь выбрал в меню "crossfade" или "morph",
    а --seam-vfi не указан - движок выбирается прямо в диалоге и проверяется на сервере ComfyUI.
    Возвращает выбранный backend или None (нечего выбирать / отказ).
    """
    backend = getattr(args, "seam_vfi", "none")
    if backend != "none":
        return backend
    if getattr(args, "_seam_vfi_explicit", False):
        return None                      # пользователь явно попросил работать без ComfyUI
    if not (getattr(args, "comfy_url", None) or getattr(args, "comfy_input", None)):
        return None                      # ComfyUI вообще не настроен
    print(_tr(lang, "  VFI backend for this seam:", "  Движок интерполяции для этого стыка:"))
    print(_tr(lang, "    1) FILM - large motion (film_net_fp32.pt)",
              "    1) FILM - большие движения (film_net_fp32.pt)"))
    print(_tr(lang, "    2) RIFE - fast, general purpose (rife49.pth)",
              "    2) RIFE - быстрый, универсальный (rife49.pth)"))
    while True:
        try:
            raw = input(_tr(lang, "  Choose [1/2, b=back]: ",
                             "  Выберите [1/2, b=назад]: ")).strip().lower()
        except EOFError:
            return None
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if raw in ("", "b"):
            return None
        cand = None
        if raw in ("1", "film"):
            cand = "film"
        elif raw in ("2", "rife"):
            cand = "rife"
        if not cand:
            print(_tr(lang, "  Enter 1, 2 or b.", "  Введите 1, 2 или b."))
            continue
        try:
            check_vfi_node(args.comfy_url, cand, timeout=5)
            print_comfy_status(args.comfy_url, cand, getattr(args, "comfy_input", None))
            return cand
        except SystemExit as exc:
            print("  %s: %s" % (_tr(lang, "Unavailable", "Недоступно"), exc))
            print(_tr(lang, "  Try the other backend or enter 'b' to choose a CPU mode.",
                      "  Попробуйте другой движок или введите 'b' для выбора CPU-режима."))


def interactive_seam_review(seams, frames, args, fps, here, lang="en"):
    """Двухшаговый полуавтоматический диалог по каждому стыку перед сборкой."""
    if not seams:
        return seams
    total = len(seams)
    morph_why = morph_block_reason(args, here)
    cf_why = vfi_crossfade_block_reason(args, here)
    accept_all = False
    manual_edits = {}        # seam_index (0-based) -> video override token
    manual_audio_edits = {}  # seam_index (0-based) -> audio override token

    print("")
    print(_tr(lang,
              "=== Interactive seam review (%d seam(s), %.3g fps) ===" % (total, fps),
              "=== Полуавтоматическая настройка стыков (стыков: %d, %.3g fps) ===" % (total, fps)))

    def _can_pick_vfi():
        return (
            getattr(args, "seam_vfi", "none") == "none"
            and not getattr(args, "_seam_vfi_explicit", False)
            and bool(getattr(args, "comfy_url", None) or getattr(args, "comfy_input", None))
        )

    def _vfi_tag(reason, is_morph=False):
        if not reason:
            return ""
        if _can_pick_vfi() and not (is_morph and getattr(args, "no_auto_morph", False)):
            return _tr(lang, " [select FILM / RIFE]", " [выбор FILM / RIFE]")
        return _tr(lang, " [unavailable]", " [недоступно]")

    def _simulate_budget_zone(seam_idx):
        sim = [dict(x) for x in seams]
        sim_keep = keep_ranges(sim, frames)
        enforce_zone_budget(sim, sim_keep)
        return sim[seam_idx].get("zone", 0), sim[seam_idx].get("action")

    def _prompt_custom_number(family):
        if family == "fade":
            def_fade_ms = int(round(getattr(args, "fade_ms", 400)))
            while True:
                try:
                    raw_v = input(_tr(
                        lang,
                        "  Custom fade length in frames or ms (e.g. 12 or 400ms) [default %dms]: " % def_fade_ms,
                        "  Своя длина растворения в кадрах или мс (напр. 12 или 400ms) [по умолч. %d мс]: " % def_fade_ms,
                    )).strip().lower()
                except EOFError:
                    return sp.ms_to_frames(def_fade_ms, fps), {"fade_ms": def_fade_ms}, False
                if raw_v == "b":
                    return None, {}, True
                if not raw_v:
                    return sp.ms_to_frames(def_fade_ms, fps), {"fade_ms": def_fade_ms}, False
                try:
                    if raw_v.endswith("ms"):
                        ms = float(raw_v[:-2].strip())
                        val = max(1, int(round(ms / 1000.0 * fps)))
                        return val, {"fade_ms": int(round(ms))}, False
                    val = int(raw_v)
                    if val < 1:
                        print(_tr(lang, "  Must be >= 1 frame.", "  Должно быть >= 1 кадра."))
                        continue
                    return val, {"fade_ms": sp.frames_to_ms(val, fps)}, False
                except ValueError:
                    print(_tr(lang, "  Invalid number.", "  Некорректное число."))
        elif family == "crossfade":
            def_k = max(2, int(getattr(args, "rife_k", 24)))
            while True:
                try:
                    raw_v = input(_tr(
                        lang,
                        "  Custom VFI zone K in frames (>= 2) [default %d]: " % def_k,
                        "  Своя длина VFI-зоны K в кадрах (>= 2) [по умолч. %d]: " % def_k,
                    )).strip().lower()
                except EOFError:
                    return def_k, {}, False
                if raw_v == "b":
                    return None, {}, True
                if not raw_v:
                    return def_k, {}, False
                try:
                    val = int(raw_v)
                    if val < 2:
                        print(_tr(lang, "  Must be >= 2 frames.", "  Должно быть >= 2 кадров."))
                        continue
                    return val, {}, False
                except ValueError:
                    print(_tr(lang, "  Invalid integer.", "  Введите целое число."))
        elif family == "morph":
            def_m = getattr(args, "seam_multiplier", None) or 12
            while True:
                try:
                    raw_v = input(_tr(
                        lang,
                        "  Custom morph multiplier M (bridge Z=M-1, min 2) [default %d]: " % def_m,
                        "  Свой множитель морфа M (мост Z=M-1, мин. 2) [по умолч. %d]: " % def_m,
                    )).strip().lower()
                except EOFError:
                    return def_m, {}, False
                if raw_v == "b":
                    return None, {}, True
                if not raw_v:
                    return def_m, {}, False
                try:
                    val = int(raw_v)
                    if val < 2:
                        print(_tr(lang, "  Multiplier must be >= 2.", "  Множитель должен быть >= 2."))
                        continue
                    return val, {}, False
                except ValueError:
                    print(_tr(lang, "  Invalid integer.", "  Введите целое число."))
        return None, {}, True

    i = 0
    while i < total:
        if accept_all:
            break
        s = seams[i]
        is_smooth = ("frame" in s)
        a_frames = frames[i]
        b_frames = frames[i + 1]

        def _render_card():
            psnr = s.get("psnr_db")
            zncc = s.get("zncc")
            ssim = s.get("ssim")
            dluma = s.get("dluma")
            print("")
            if is_smooth:
                print(_tr(lang,
                          "[%d/%d] Jump @ frame %d->%d (%.2fs) | %.3g fps"
                          % (i + 1, total, s["frame"], s["frame"] + 1, s.get("time_sec", 0.0), fps),
                          "[%d/%d] Скачок @ кадр %d->%d (%.2f с) | %.3g fps"
                          % (i + 1, total, s["frame"], s["frame"] + 1, s.get("time_sec", 0.0), fps)))
            else:
                print(_tr(lang,
                          "[%d/%d] %s (%df) -> %s (%df) | %.3g fps"
                          % (i + 1, total, s["from"], a_frames, s["to"], b_frames, fps),
                          "[%d/%d] %s (%d к.) -> %s (%d к.) | %.3g fps"
                          % (i + 1, total, s["from"], a_frames, s["to"], b_frames, fps)))
            print("  %s: class=%s | PSNR=%s dB | ZNCC*=%s | SSIM*=%s | dL=%s | matched=%s%s" % (
                _tr(lang, "Metrics", "Метрики"),
                s.get("class"),
                ("%.2f" % psnr) if psnr is not None else "n/a",
                ("%+.3f" % zncc) if zncc is not None else "n/a",
                ("%.3f" % ssim) if ssim is not None else "n/a",
                ("%.1f" % dluma) if dluma is not None else "n/a",
                "yes" if s.get("matched") else "no",
                (" (shift %d->%d)" % (s["a_index"], s["b_index"])) if s.get("shifted") else "",
            ))
            pname = s.get("preset") or sp.nearest_preset_for_seam(s, fps)
            psrc = s.get("preset_source") or "auto"
            wf_tag = (" [%s]" % os.path.basename(s["workflow"])) if s.get("workflow") else ""
            if s.get("action") == "soft_fade":
                fms = s.get("fade_ms") or sp.frames_to_ms(max(1, int(s.get("zone") or 1)), fps)
                detail = "%d ms (%df)" % (fms, s.get("zone", 0)) if lang != "ru" else "%d мс (%d к.)" % (fms, s.get("zone", 0))
            elif s.get("action") == "morph":
                mm = s.get("multiplier") or (int(s.get("zone") or 11) + 1)
                detail = "M=%d (+%df)" % (mm, s.get("zone", 0)) if lang != "ru" else "M=%d (+%d к.)" % (mm, s.get("zone", 0))
            else:
                detail = "%d %s" % (s.get("zone", 0), _tr(lang, "frames", "кадр."))
            print("  %s [%s]: %s — %s (%s)%s" % (
                _tr(lang, "Plan", "План"), psrc, pname, s.get("action"), detail, wf_tag,
            ))
            a_src = s.get("audio_source") or "auto"
            a_mod = s.get("audio_mode") or getattr(args, "audio_mode", "auto") or "auto"
            a_ms = s.get("audio_ms") if s.get("audio_ms") is not None else getattr(args, "audio_fade_ms", None)
            a_crv = s.get("audio_curve") or getattr(args, "audio_curve", "qsin") or "qsin"
            if a_mod == "auto" and a_ms is None:
                a_desc = _tr(lang, "auto", "авто")
            elif a_mod in ("cut", "ambient", "stretch"):
                a_desc = a_mod
            else:
                a_desc = "%s%s (%s)" % (a_mod, (" %d ms" % a_ms) if a_ms is not None else "", a_crv)
            print("  %s [%s]: %s" % (_tr(lang, "Audio", "Звук"), a_src, a_desc))
            if s.get("reason"):
                print("    %s" % s["reason"])
            req_z = int(s.get("zone") or 0)
            if req_z > 0 and s.get("action") != "morph":
                eff_z, eff_act = _simulate_budget_zone(i)
                if eff_z < req_z:
                    print(_tr(lang,
                              "  ! Budget warning: adjacent clip length trims %df -> %df (%s)"
                              % (req_z, eff_z, eff_act),
                              "  ! Бюджет зоны: длина ролика урежет %d к. -> %d к. (%s)"
                              % (req_z, eff_z, eff_act)))
            fam_items = []
            if not is_smooth:
                fam_items.append("1) exact")
            fam_items += [
                "2) cut",
                "3) fade",
                "4) crossfade%s" % _vfi_tag(cf_why, is_morph=False),
                "5) morph%s" % _vfi_tag(morph_why, is_morph=True),
            ]
            print("  %s: %s" % (_tr(lang, "Families", "Семейства"), "  ".join(fam_items)))
            print(_tr(
                lang,
                "  Controls: [Enter/a]=accept  [-/+]=shorter/longer  [n]=custom  [u]=audio  [b]=prev  [A]=accept all  [q]=quit",
                "  Управление: [Enter/a]=принять  [-/+]=короче/длиннее  [n]=число  [u]=звук  [b]=назад  [A]=принять все  [q]=выход",
            ))

        def _prompt_seam_audio(seam_obj):
            print(_tr(lang, "  Audio for this seam:", "  Настройка звука на этом стыке:"))
            print(_tr(lang, "    1) auto       2) crossfade  3) dip  4) cut",
                      "    1) авто       2) crossfade (нахлёст)  3) dip (провал)  4) cut (резкий)"))
            if seam_obj.get("action") == "morph":
                print(_tr(lang, "    5) stretch (morph WSOLA)  6) ambient (morph soft tail)",
                          "    5) stretch (WSOLA морф)   6) ambient (мягкий хвост)"))
            cur_am = seam_obj.get("audio_mode") or "auto"
            while True:
                try:
                    araw = input(_tr(lang, "    Audio mode [Enter=%s, b=back]: " % cur_am,
                                     "    Режим звука [Enter=%s, b=назад]: " % cur_am)).strip().lower()
                except EOFError:
                    return
                except KeyboardInterrupt:
                    raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
                if araw == "b":
                    return
                if araw == "":
                    am = cur_am
                    break
                m_map = {"1": "auto", "auto": "auto", "2": "crossfade", "crossfade": "crossfade",
                         "3": "dip", "dip": "dip", "4": "cut", "cut": "cut",
                         "5": "stretch", "stretch": "stretch", "6": "ambient", "ambient": "ambient"}
                if araw in m_map:
                    am = m_map[araw]
                    break
                print(_tr(lang, "    Enter 1-6 or mode name.", "    Введите 1-6 или название режима."))

            seam_obj["audio_mode"] = am
            if am in ("auto", "cut", "stretch", "ambient"):
                seam_obj.pop("audio_ms", None)
                seam_obj.pop("audio_curve", None)
                seam_obj["audio_source"] = "auto" if am == "auto" else "manual"
                return
            def_ms = seam_obj.get("audio_ms") or (120 if am == "crossfade" else 60)
            while True:
                try:
                    mraw = input(_tr(lang, "    Length in ms [Enter=%d]: " % def_ms,
                                     "    Длина в мс [Enter=%d]: " % def_ms)).strip().lower()
                except EOFError:
                    ms_val = int(def_ms)
                    break
                except KeyboardInterrupt:
                    raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
                if mraw == "":
                    ms_val = int(def_ms)
                    break
                try:
                    ms_val = int(round(float(mraw.replace("ms", "").strip())))
                    if ms_val >= 0:
                        break
                except ValueError:
                    pass
                print(_tr(lang, "    Enter non-negative ms.", "    Введите число мс >= 0."))
            cur_c = seam_obj.get("audio_curve") or "qsin"
            print(_tr(lang, "    Curve: 1) qsin  2) tri  3) hsin  4) exp  5) log",
                      "    Кривая: 1) qsin  2) tri  3) hsin  4) exp  5) log"))
            cmap = {"1": "qsin", "2": "tri", "3": "hsin", "4": "exp", "5": "log"}
            c_val = cur_c
            while True:
                try:
                    craw = input(_tr(lang, "    Fade curve [1-5, Enter=%s]: " % cur_c,
                                     "    Кривая фейда [1-5, Enter=%s]: " % cur_c)).strip().lower()
                except EOFError:
                    break
                except KeyboardInterrupt:
                    raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
                if craw == "":
                    break
                if craw in cmap:
                    c_val = cmap[craw]; break
                if craw in AUDIO_CURVES:
                    c_val = craw; break
                print(_tr(lang, "    Enter 1-5 or qsin/tri/hsin/exp/log.", "    Введите 1-5 или имя кривой."))
            seam_obj["audio_ms"] = ms_val
            seam_obj["audio_curve"] = c_val
            seam_obj["audio_source"] = "manual"

        _render_card()

        while True:
            try:
                ans = input(_tr(
                    lang,
                    "  Choice [Enter/a, -/+, 1-5, n, u, b, A, q]: ",
                    "  Выбор [Enter/a, -/+, 1-5, n, u, b, A, q]: ",
                )).strip()
            except EOFError:
                print(_tr(lang, "  (EOF: accepting remaining proposals)", "  (EOF: принимаем оставшиеся предложения)"))
                accept_all = True
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))

            low = ans.lower()
            if ans == "" or low == "a":
                if ans == "A":
                    accept_all = True
                i += 1
                break
            if low == "q":
                raise SystemExit(_tr(lang, "Aborted by user", "Отменено пользователем"))
            if low == "b":
                if i > 0:
                    i -= 1
                    break
                print(_tr(lang, "  Already at first seam.", "  Это уже первый стык."))
                continue
            if low == "m":
                print(_tr(lang,
                          "  Choose 1-5 (or preset name) directly, -/+ to step length, or n for custom numbers.",
                          "  Сразу введите 1-5 (или имя пресета), -/+ для шага длины, либо n для ручного ввода числа."))
                continue
            if low == "u":
                _prompt_seam_audio(s)
                tok_a = _audio_override_token(s, i)
                if tok_a and (s.get("audio_mode") or "auto") != "auto":
                    manual_audio_edits[i] = tok_a
                else:
                    manual_audio_edits.pop(i, None)
                _render_card()
                continue

            # Прямой ввод имени пресета на экране 1 (напр. fade_short, morph_medium)
            if low in sp.SEAM_PRESETS:
                p_fam, p_val, p_meta = sp.preset_to_choice(low, fps)
                if p_fam == "exact" and is_smooth:
                    print(_tr(lang, "  exact applies only between separate clips.",
                              "  exact применим только между разными роликами."))
                    continue
                if p_fam in ("crossfade", "morph"):
                    why = cf_why if p_fam == "crossfade" else morph_why
                    if (why and getattr(args, "seam_vfi", "none") == "none"
                            and not getattr(args, "_seam_vfi_explicit", False)):
                        backend = choose_vfi_backend(args, here, lang)
                        if backend:
                            args.seam_vfi = backend
                            args._vfi_backend_chosen = True
                            cf_why = vfi_crossfade_block_reason(args, here)
                            morph_why = morph_block_reason(args, here)
                            why = cf_why if p_fam == "crossfade" else morph_why
                    if why:
                        print("  %s: %s" % (_tr(lang, "Unavailable", "Недоступно"), why))
                        continue
                cwarn = sp.metric_conflict_warning(s, p_fam, p_val, fps, lang=lang)
                if cwarn:
                    print("  " + cwarn)
                _apply_seam_choice(s, p_fam, p_val, args, fps, here, label="manual",
                                   preset_meta=p_meta, preset_source="manual")
                manual_edits[i] = _override_token(s, fps=fps)
                print("  -> %s (%s, %d %s)" % (s.get("preset"), s["action"], s["zone"], _tr(lang, "frames", "кадр.")))
                i += 1
                break

            # Шаг короче/длиннее [- / + / k / l]
            if low in ("-", "+", "k", "l"):
                direction = -1 if low in ("-", "k") else 1
                act_s, val_s, meta_s, warn_s = sp.step_seam_value(s, direction, fps=fps, lang=lang)
                if warn_s:
                    print("  " + warn_s)
                    continue
                if act_s in ("crossfade", "morph"):
                    why = cf_why if act_s == "crossfade" else morph_why
                    if why:
                        print("  %s: %s" % (_tr(lang, "Unavailable", "Недоступно"), why))
                        continue
                cwarn = sp.metric_conflict_warning(s, act_s, val_s, fps, lang=lang)
                if cwarn:
                    print("  " + cwarn)
                _apply_seam_choice(s, act_s, val_s, args, fps, here, label="manual",
                                   preset_meta=meta_s, preset_source="manual")
                manual_edits[i] = _override_token(s, fps=fps)
                _render_card()
                continue

            # Ручной ввод числа для текущего (или выбранного) семейства [n]
            if low == "n":
                cur_fam = sp.ACTION_TO_FAMILY.get(s.get("action"), "fade")
                if cur_fam not in ("fade", "crossfade", "morph"):
                    cur_fam = "fade"
                val_n, meta_n, back = _prompt_custom_number(cur_fam)
                if back:
                    _render_card()
                    continue
                if cur_fam in ("crossfade", "morph"):
                    why = cf_why if cur_fam == "crossfade" else morph_why
                    if why:
                        print("  %s: %s" % (_tr(lang, "Unavailable", "Недоступно"), why))
                        continue
                cwarn = sp.metric_conflict_warning(s, cur_fam, val_n, fps, lang=lang)
                if cwarn:
                    print("  " + cwarn)
                _apply_seam_choice(s, cur_fam, val_n, args, fps, here, label="manual",
                                   preset_meta=meta_n, preset_source="manual")
                manual_edits[i] = _override_token(s, fps=fps)
                print("  -> %s (%d %s)" % (s["action"], s["zone"], _tr(lang, "frames", "кадр.")))
                i += 1
                break

            family_map = {
                "1": "exact", "exact": "exact",
                "2": "cut", "cut": "cut",
                "3": "fade", "fade": "fade",
                "4": "crossfade", "crossfade": "crossfade",
                "5": "morph", "morph": "morph",
            }
            fam = family_map.get(low)
            if not fam:
                print(_tr(lang, "  Enter a, -/+, 1-5, preset name, n, b, A, or q.",
                          "  Введите a, -/+, 1-5, имя пресета, n, b, A или q."))
                continue
            if fam == "exact" and is_smooth:
                print(_tr(lang, "  exact applies only between separate clips.",
                          "  exact применим только между разными роликами."))
                continue

            if fam in ("exact", "cut"):
                cwarn = sp.metric_conflict_warning(s, fam, None, fps, lang=lang)
                if cwarn:
                    print("  " + cwarn)
                _apply_seam_choice(s, fam, None, args, fps, here, label="manual",
                                   preset_meta={"preset": fam}, preset_source="manual")
                manual_edits[i] = _override_token(s, fps=fps)
                print("  -> %s (0 %s)" % (s["action"], _tr(lang, "frames", "кадр.")))
                i += 1
                break

            if fam in ("crossfade", "morph"):
                why = cf_why if fam == "crossfade" else morph_why
                if (why and getattr(args, "seam_vfi", "none") == "none"
                        and not getattr(args, "_seam_vfi_explicit", False)):
                    backend = choose_vfi_backend(args, here, lang)
                    if not backend:
                        _render_card()
                        continue
                    args.seam_vfi = backend
                    args._vfi_backend_chosen = True
                    cf_why = vfi_crossfade_block_reason(args, here)
                    morph_why = morph_block_reason(args, here)
                    why = cf_why if fam == "crossfade" else morph_why
                if why:
                    print("  %s: %s" % (_tr(lang, "Unavailable", "Недоступно"), why))
                    continue

            # Экран 2: короткие именованные пресеты длины + custom
            plist = sp.FAMILY_PRESETS[fam]
            print("  %s:" % _tr(lang, "%s presets" % fam, "Пресеты %s" % fam))
            for idx_p, pname in enumerate(plist, 1):
                print("    %d) %-18s %s" % (idx_p, pname, sp.preset_option_label(pname, fps=fps, lang=lang)))
            custom_idx = len(plist) + 1
            print("    %d) %s" % (custom_idx, _tr(lang, "custom number (frames / ms)", "своё число (кадры / мс)")))

            def_pname = plist[min(1, len(plist) - 1)]
            if fam == "morph":
                def_pname = "morph_long"
            elif fam == "crossfade":
                def_pname = "crossfade_long"

            chosen_val = None
            chosen_meta = {}
            went_back = False
            while True:
                try:
                    raw_p = input(_tr(
                        lang,
                        "  Select [1-%d, Enter=%s, b=back]: " % (custom_idx, def_pname),
                        "  Выберите [1-%d, Enter=%s, b=назад]: " % (custom_idx, def_pname),
                    )).strip().lower()
                except EOFError:
                    _, chosen_val, chosen_meta = sp.preset_to_choice(def_pname, fps)
                    accept_all = True
                    break
                except KeyboardInterrupt:
                    raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))

                if raw_p == "b":
                    went_back = True
                    break
                if raw_p == "":
                    _, chosen_val, chosen_meta = sp.preset_to_choice(def_pname, fps)
                    break
                if raw_p in sp.SEAM_PRESETS and sp.SEAM_PRESETS[raw_p]["family"] == fam:
                    _, chosen_val, chosen_meta = sp.preset_to_choice(raw_p, fps)
                    break
                if raw_p in ("n", str(custom_idx)):
                    chosen_val, chosen_meta, cback = _prompt_custom_number(fam)
                    if cback:
                        continue
                    break
                try:
                    n_p = int(raw_p)
                    if 1 <= n_p <= len(plist):
                        _, chosen_val, chosen_meta = sp.preset_to_choice(plist[n_p - 1], fps)
                        break
                except ValueError:
                    pass
                print(_tr(lang, "  Enter 1-%d, preset name, or b." % custom_idx,
                          "  Введите 1-%d, имя пресета или b." % custom_idx))

            if went_back:
                _render_card()
                continue

            cwarn = sp.metric_conflict_warning(s, fam, chosen_val, fps, lang=lang)
            if cwarn:
                print("  " + cwarn)
            _apply_seam_choice(s, fam, chosen_val, args, fps, here, label="manual",
                               preset_meta=chosen_meta, preset_source="manual")
            manual_edits[i] = _override_token(s, fps=fps)
            print("  -> %s (%s, %d %s)" % (s.get("preset"), s["action"], s["zone"], _tr(lang, "frames", "кадр.")))
            i += 1
            break

    ordered_tokens = [manual_edits[k] for k in sorted(manual_edits.keys())]
    ordered_audio_tokens = [manual_audio_edits[k] for k in sorted(manual_audio_edits.keys())]
    args._manual_edits = ordered_tokens
    args._manual_audio_edits = ordered_audio_tokens
    if ordered_tokens or ordered_audio_tokens:
        vfi_hint = ("--seam-vfi %s " % args.seam_vfi) if getattr(args, "_vfi_backend_chosen", False) else ""
        parts_r = []
        if ordered_tokens:
            parts_r.append('--seam-override "%s"' % ",".join(ordered_tokens))
        if ordered_audio_tokens:
            parts_r.append('--audio-override "%s"' % ",".join(ordered_audio_tokens))
        print("")
        print(_tr(lang,
                  "Replay manual choices with: %s%s" % (vfi_hint, " ".join(parts_r)),
                  "Повтор этих же правок без диалога: %s%s" % (vfi_hint, " ".join(parts_r))))
    return seams


def print_plan(seams):
    """Печатает план по стыкам - что и почему будет сделано."""
    print(_msg("seam plan (per-seam decision):", "план стыков (решение по каждому отдельно):"))
    na_txt = _msg("n/a", "н/д")
    for s in seams:
        ssim = s.get("ssim")
        extra = ""
        if s.get("preset"):
            src_tag = s.get("preset_source") or "auto"
            extra += "  [%s (%s)]" % (s["preset"], src_tag)
        if s.get("workflow"):
            extra += "  [%s]" % os.path.basename(s["workflow"])
        zncc = s.get("zncc")
        t_mark = (" [@ %.2fs / f%d->f%d]" % (s.get("time_sec", 0.0), s["frame"], s["frame"] + 1)) if "frame" in s else ""
        print(_msg(
            "  %d. %s -> %s%s: class %s, ZNCC* %s, SSIM* %s -> %s, zone %d frames%s",
            "  %d. %s -> %s%s: класс %s, ZNCC* %s, SSIM* %s -> %s, зона %d кадров%s",
        ) % (s["index"] + 1, s["from"], s["to"], t_mark, s.get("class"),
             ("%+.3f" % zncc) if zncc is not None else na_txt,
             ("%.3f" % ssim) if ssim is not None else na_txt,
             s.get("action"), s.get("zone", 0), extra))
        if s.get("reason"):
            print("      %s" % s["reason"])


def _estimate_vfi_vram_gb(backend, width, height):
    """Грубая оценка пиковой VRAM (GiB) для ComfyUI VFI-ноды при заданном разрешении."""
    pixels = max(1, int(width or 0) * int(height or 0))
    mp = pixels / 1000000.0
    if backend == "film":
        if mp >= 1.8:
            return 5.0
        if mp >= 0.9:
            return 2.6
        return 1.4
    if backend == "rife":
        if mp >= 1.8:
            return 3.0
        if mp >= 0.9:
            return 1.6
        return 0.9
    return 0.0


def analyze_seam_and_vram_risks(seams, frames, width, height, args, comfy_url=None):
    """Анализирует потенциально опасные участки склейки (визуальные артефакты и риск OOM VRAM)."""
    comfy_seams = [s for s in seams if s.get("action") in ("morph", "vfi_morph") and s.get("zone", 0) > 0]
    backend = getattr(args, "seam_vfi", "none")
    need_vram_check = bool(comfy_seams and backend in ("film", "rife"))
    vram_info = comfy_get_vram_info(comfy_url or getattr(args, "comfy_url", None)) if need_vram_check else None

    vram_alerts = []
    if need_vram_check:
        est_gb = _estimate_vfi_vram_gb(backend, width, height)
        if vram_info:
            free_gb = vram_info["free_gb"]
            total_gb = vram_info["total_gb"]
            if free_gb < est_gb * 1.05 or (backend == "film" and (width * height) >= 1800000 and total_gb <= 8.5):
                vram_alerts.append(_msg(
                    "VRAM risk (%s at %dx%d): ~%.1f GiB needed, GPU free %.1f/%.1f GiB (%s) — auto-recovery (/free + scaled bridge) enabled"
                    % (backend.upper(), width, height, est_gb, free_gb, total_gb, vram_info["name"]),
                    "Риск нехватки VRAM (%s на %dx%d): нужно ~%.1f ГБ, свободно %.1f/%.1f ГБ (%s) — включена авто-защита (/free + сжатие зоны при OOM)"
                    % (backend.upper(), width, height, est_gb, free_gb, total_gb, vram_info["name"]),
                ))
        elif backend == "film" and (width * height) >= 1800000:
            vram_alerts.append(_msg(
                "VRAM risk (FILM fp32 at %dx%d): requires ~%.1f GiB free VRAM (auto-recovery on OOM enabled)"
                % (width, height, est_gb),
                "Риск нехватки VRAM (FILM fp32 на %dx%d): требуется ~%.1f ГБ свободной VRAM (включена авто-защита при OOM)"
                % (width, height, est_gb),
            ))

    seam_alerts = []
    for i, s in enumerate(seams):
        risks = []
        act = s.get("action")
        zone = int(s.get("zone") or 0)
        jr = s.get("jump_ratio")
        sd = s.get("ssim_drop")
        ssim = s.get("ssim")
        cls = s.get("class")

        if act in ("morph", "vfi_morph") and zone > 0:
            if (jr is not None and jr >= 20.0) or (sd is not None and sd >= 0.40):
                risks.append(_msg(
                    "strong jump (x%.1f, dSSIM %.2f) — possible morph warping" % (jr or 0.0, sd or 0.0),
                    "резкий скачок (x%.1f, dSSIM %.2f) — возможны искажения морфа" % (jr or 0.0, sd or 0.0),
                ))
            elif cls == "same_plan" and ssim is not None and ssim < 0.55:
                risks.append(_msg(
                    "low boundary similarity (SSIM* %.3f) — morph may smear" % ssim,
                    "низкое сходство краёв (SSIM* %.3f) — морф может размыть детали" % ssim,
                ))
            elif cls == "different" and act == "morph":
                risks.append(_msg(
                    "different scenes — synthetic morph bridge",
                    "разные планы — синтетический морф-мост",
                ))
            if vram_alerts and backend == "film" and (width * height) >= 1800000:
                risks.append(_msg(
                    "high VRAM (FILM fp32 %dx%d)" % (width, height),
                    "высокая нагрузка VRAM (FILM fp32 %dx%d)" % (width, height),
                ))

        if frames and i + 1 < len(frames) and zone > 0 and act != "morph":
            min_clip = min(int(frames[i] or 0), int(frames[i + 1] or 0))
            if min_clip > 0 and zone * 2 > min_clip:
                risks.append(_msg(
                    "short clip (%d frames) vs zone (%d frames)" % (min_clip, zone),
                    "короткий ролик (%d кадр.) относительно зоны (%d кадр.)" % (min_clip, zone),
                ))

        if risks:
            s["risks"] = risks
            seam_alerts.append({
                "seam": i + 1,
                "from": s.get("from"),
                "to": s.get("to"),
                "reasons": list(risks),
            })
        else:
            s.pop("risks", None)

    return {
        "has_risks": bool(vram_alerts or seam_alerts),
        "vram": vram_info,
        "vram_risks": vram_alerts,
        "seam_risks": seam_alerts,
    }


def print_seam_risks(risk_report):
    """Печатает предупреждения по потенциально опасным стыкам и нехватке VRAM."""
    if not risk_report or not risk_report.get("has_risks"):
        return
    print(_msg(
        "risk analysis (potentially tricky seams / VRAM):",
        "анализ рисков (потенциально опасные стыки и VRAM):",
    ))
    for msg in risk_report.get("vram_risks") or []:
        print("  ! %s" % msg)
    for item in risk_report.get("seam_risks") or []:
        print(_msg(
            "  ! seam %d (%s -> %s): %s" % (item["seam"], item["from"], item["to"], "; ".join(item["reasons"])),
            "  ! стык %d (%s -> %s): %s" % (item["seam"], item["from"], item["to"], "; ".join(item["reasons"])),
        ))


def seam_inputs(norm, auds, frames, keep, i, fps, tmp, tail_a=None, head_b=None):
    """Ролики и звук для зоны стыка, подрезанные по кадрам, оставшимся в финале.

    В смешанной цепочке после стыка-дубликата голову ролика уже отрезали.
    Для чистого морф-моста (tail_a / head_b) передаются только граничные кадры,
    чтобы ComfyUI не гонял и не перекодировал весь клип целиком.
    """
    specs = [
        (norm[i], auds[i],
         max(keep[i][0], keep[i][1] - tail_a) if tail_a else keep[i][0],
         keep[i][1]),
        (norm[i + 1], auds[i + 1],
         keep[i + 1][0],
         min(keep[i + 1][1], keep[i + 1][0] + head_b) if head_b else keep[i + 1][1]),
    ]
    out = []
    for k, (clip, aud, s, e) in enumerate(specs):
        vc, ac = clip, aud
        if s != 0 or e != frames[i + k]:
            vc = os.path.join(tmp, "seamin_%02d_%d.mp4" % (i, k))
            trim_video(clip, vc, s, max(e - s, 1), fps)
            ac = os.path.join(tmp, "seamin_%02d_%d.wav" % (i, k))
            trim_audio(aud, ac, s / float(fps), max(e - s, 1) / float(fps))
        out.append((vc, ac))
    return out[0][0], out[0][1], out[1][0], out[1][1]


def keep_ranges(seams, frames):
    """Диапазоны кадров [start, end), которые остаются от каждого ролика.

    На стыке с общим кадром следующий ролик начинается с кадра после совпавшего,
    а предыдущий заканчивается совпавшим кадром."""
    out = []
    n = len(frames)
    for i in range(n):
        start, end = 0, frames[i]
        if i > 0 and seams[i - 1]["action"] == "drop_duplicate" and seams[i - 1].get("matched"):
            start = seams[i - 1]["b_index"] + 1
        if i < n - 1 and seams[i]["action"] == "drop_duplicate" and seams[i].get("matched"):
            end = seams[i]["a_index"] + 1
        out.append((start, max(end, start)))
    return out


def build_blend_zone(clip_a, clip_b, keep, seam, zone, fps, out):
    """Зона растворения: fade-склейка последних zone кадров A и первых zone кадров B."""
    a_tail = out.replace(".mp4", "_a.mp4")
    b_head = out.replace(".mp4", "_b.mp4")
    trim_video(clip_a, a_tail, max(keep[seam][1] - zone, 0), zone, fps)
    trim_video(clip_b, b_head, keep[seam + 1][0], zone, fps)
    run(["ffmpeg", "-y", "-v", "error", "-i", a_tail, "-i", b_head,
         "-filter_complex", "[0:v][1:v]xfade=transition=fade:duration=%.6f:offset=0[v]"
         % (zone / float(fps)),
         "-map", "[v]", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", out])
    return out


def build_zone_audio(auds, base, seam, zone, fps, out, seam_class="different", curve=None, fade_dur=None):
    """Звук зоны растворения: адаптивная или явная кривая и длина перекрытия."""
    dur = zone / float(fps)
    a_end = base[seam][1]
    b_start = base[seam + 1][0]
    if curve not in AUDIO_CURVES:
        curve = "tri" if seam_class == "same_plan" else "qsin"
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    target_ov = float(fade_dur) if (fade_dur is not None and fade_dur > 0) else None
    if target_ov is None and dur <= 0.42:
        run(["ffmpeg", "-y", "-v", "error",
             "-ss", "%.6f" % max(a_end - dur, 0.0), "-t", "%.6f" % dur, "-i", auds[seam],
             "-ss", "%.6f" % b_start, "-t", "%.6f" % dur, "-i", auds[seam + 1],
             "-filter_complex",
             "[0:a]%s[a0];[1:a]%s[a1];[a0][a1]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
             % (fmt, fmt, dur, curve, curve, dur),
             "-map", "[a]", "-c:a", "pcm_s16le", out])
        return out
    ov = min(dur, target_ov) if target_ov is not None else min(MAX_AUDIO_OVERLAP_S, dur * 0.6)
    if ov >= dur - 0.002:
        run(["ffmpeg", "-y", "-v", "error",
             "-ss", "%.6f" % max(a_end - dur, 0.0), "-t", "%.6f" % dur, "-i", auds[seam],
             "-ss", "%.6f" % b_start, "-t", "%.6f" % dur, "-i", auds[seam + 1],
             "-filter_complex",
             "[0:a]%s[a0];[1:a]%s[a1];[a0][a1]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
             % (fmt, fmt, dur, curve, curve, dur),
             "-map", "[a]", "-c:a", "pcm_s16le", out])
        return out
    pad = (dur - ov) / 2.0
    pad_tail = dur - pad - ov
    z_a0 = max(a_end - dur, 0.0)
    run(["ffmpeg", "-y", "-v", "error",
         "-ss", "%.6f" % z_a0, "-t", "%.6f" % pad, "-i", auds[seam],
         "-ss", "%.6f" % (z_a0 + pad), "-t", "%.6f" % ov, "-i", auds[seam],
         "-ss", "%.6f" % (b_start + pad), "-t", "%.6f" % ov, "-i", auds[seam + 1],
         "-ss", "%.6f" % (b_start + pad + ov), "-t", "%.6f" % pad_tail, "-i", auds[seam + 1],
         "-filter_complex",
         "[0:a]%s,asetpts=PTS-STARTPTS[p0];"
         "[1:a]%s[c0];[2:a]%s[c1];[c0][c1]acrossfade=d=%.6f:c1=%s:c2=%s,asetpts=PTS-STARTPTS[mid];"
         "[3:a]%s,asetpts=PTS-STARTPTS[p1];"
         "[p0][mid][p1]concat=n=3:v=0:a=1,atrim=0:%.6f[a]"
         % (fmt, fmt, fmt, ov, curve, curve, fmt, dur),
         "-map", "[a]", "-c:a", "pcm_s16le", out])
    return out


def build_zone_hardcut_audio(auds, base, seam, zone, fps, out):
    """Звук зоны без crossfade (--no-audio-crossfade): прямой стык по середине зоны."""
    dur = zone / float(fps)
    half_a = (zone // 2) / float(fps)
    half_b = max(dur - half_a, 0.0)
    a_end = base[seam][1]
    b_start = base[seam + 1][0]
    parts = []
    if half_a > 0.0005:
        pa = out.replace(".wav", "_hca.wav")
        trim_audio(auds[seam], pa, max(a_end - dur, 0.0), half_a)
        parts.append(pa)
    if half_b > 0.0005:
        pb = out.replace(".wav", "_hcb.wav")
        trim_audio(auds[seam + 1], pb, b_start + half_a, half_b)
        parts.append(pb)
    if not parts:
        return build_silence_audio(dur, out)
    if len(parts) == 1:
        shutil.copyfile(parts[0], out)
        return out
    return concat_files(parts, out, "audio")


def build_segments(clips_norm, frames, seams, keep, fps, tmp, zones):
    """Сегменты роликов; между ними подставляются зоны перехода (если есть)."""
    n = len(clips_norm)
    segments = []
    for i in range(n):
        start, end = keep[i]
        if i > 0 and seams[i - 1]["zone"] and seams[i - 1].get("action") != "morph":
            start += seams[i - 1]["zone"]
        if i < n - 1 and seams[i]["zone"] and seams[i].get("action") != "morph":
            end -= seams[i]["zone"]
        seg = os.path.join(tmp, "seg_%02d.mp4" % i)
        trim_video(clips_norm[i], seg, start, max(end - start, 0), fps)
        segments.append(seg)
    out = []
    for i in range(n):
        if i > 0 and seams[i - 1]["zone"]:
            out.append(zones[i - 1])
        out.append(segments[i])
    return out


def build_xfade(clips_norm, clips_aud, fps, xfade_ms, tmp, audio_crossfade=True,
                audio_mode="auto", audio_fade_ms=None, audio_curve="qsin",
                audio_silence="off", bridge_report=None, audio_only=False, durs_override=None):
    """Кросс-фейд по цепочке одним графом ffmpeg: видео - xfade, звук - acrossfade / dip / cut / silence_bridge."""
    n = len(clips_aud if audio_only else clips_norm)
    dur = xfade_ms / 1000.0
    curve = audio_curve if audio_curve in AUDIO_CURVES else "qsin"
    eff_mode = "cut" if (not audio_crossfade or audio_mode == "cut") else audio_mode
    inputs = []
    if durs_override is not None:
        durs = list(durs_override)
    elif audio_only:
        durs = [ffprobe(c)["duration"] for c in clips_aud]
    else:
        durs = [ffprobe(c)["duration"] for c in clips_norm]
    parts = []
    cur = "0:v"
    if not audio_only:
        for c in clips_norm:
            inputs += ["-i", c]
        for i in range(1, n):
            offset = sum(durs[:i]) - dur * i
            nxt = "xf%d" % i
            parts.append("[%s][%d:v]xfade=transition=fade:duration=%.3f:offset=%.3f[%s]"
                         % (cur, i, dur, max(offset, 0.0), nxt))
            cur = nxt
        if n == 1:
            parts.append("[0:v]null[vout]")
            cur = "vout"

    if audio_silence == "bridge" and eff_mode != "cut" and n > 1:
        half = dur / 2.0
        spans = [[half if i > 0 else 0.0, max(half if i > 0 else 0.0, durs[i] - (half if i < n - 1 else 0.0))] for i in range(n)]
        orig_spans = [tuple(sp) for sp in spans]
        br_seams = {}
        des_ov = (audio_fade_ms / 1000.0) if (audio_fade_ms is not None and audio_fade_ms > 0) else None
        fallback_ov = min(dur, max(0.01, audio_fade_ms / 1000.0)) if (audio_fade_ms is not None and audio_fade_ms > 0) else (
            min(MAX_AUDIO_OVERLAP_S, dur) if dur > 0.42 else dur
        )
        for i in range(n - 1):
            avail_a = spans[i][1] - spans[i][0]
            avail_b = spans[i + 1][1] - spans[i + 1][0]
            _, trail_a, _ = detect_audio_edge_silence(clips_aud[i], spans[i][0], orig_spans[i][1])
            head_b, _, _ = detect_audio_edge_silence(clips_aud[i + 1], orig_spans[i + 1][0], spans[i + 1][1])
            if trail_a >= 0.02 or head_b >= 0.02 or (trail_a + head_b) >= 0.025:
                br_path = os.path.join(tmp, "xf_abridge_%02d.wav" % i)
                res_br, win_a, win_b, ta_sil, tb_sil = build_silence_bridge_audio(
                    clips_aud[i], orig_spans[i][1], clips_aud[i + 1], orig_spans[i + 1][0],
                    0.0, br_path, curve=curve, trail_a=trail_a, head_b=head_b,
                    avail_a=avail_a, avail_b=avail_b, desired_ov=des_ov,
                )
                if res_br:
                    spans[i][1] -= win_a
                    spans[i + 1][0] += win_b
                    br_seams[i] = res_br
                    if bridge_report is not None:
                        bridge_report[i] = {
                            "mode": eff_mode, "ms": xfade_ms, "curve": curve,
                            "tail_sil_ms": int(round(trail_a * 1000)),
                            "head_sil_ms": int(round(head_b * 1000)),
                            "silence_bridged_ms": int(round((ta_sil + tb_sil) * 1000)),
                        }
                    print(_msg(
                        "  seam %d -> %d: audio bridge - pulled %.0f ms tail + %.0f ms head (0 video frames cut)"
                        % (i + 1, i + 2, ta_sil * 1000.0, tb_sil * 1000.0),
                        "  стык %d -> %d: аудио-подтяжка - сжато %.0f мс хвоста + %.0f мс начала (кадры видео не режутся)"
                        % (i + 1, i + 2, ta_sil * 1000.0, tb_sil * 1000.0),
                    ))
                    continue
            if eff_mode != "dip" and fallback_ov >= 0.008:
                if fallback_ov <= dur + 0.002 and avail_a >= fallback_ov + 0.05 and avail_b >= fallback_ov + 0.05:
                    pad_xf = max(0.0, (dur - fallback_ov) * 0.5)
                    extra_trim = max(0.0, pad_xf + fallback_ov - half)
                    cf_path = os.path.join(tmp, "xf_acomp_%02d.wav" % i)
                    fmt_xf = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
                    run([
                        "ffmpeg", "-y", "-v", "error",
                        "-ss", "%.6f" % max(durs[i] - pad_xf - fallback_ov, 0.0), "-t", "%.6f" % fallback_ov, "-i", clips_aud[i],
                        "-ss", "%.6f" % pad_xf, "-t", "%.6f" % fallback_ov, "-i", clips_aud[i + 1],
                        "-filter_complex",
                        "[0:a]%s[a0];[1:a]%s[a1];[a0][a1]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
                        % (fmt_xf, fmt_xf, fallback_ov, curve, curve, fallback_ov),
                        "-map", "[a]", "-c:a", "pcm_s16le", cf_path,
                    ])
                    spans[i][1] -= extra_trim
                    spans[i + 1][0] += extra_trim
                    br_seams[i] = cf_path
                else:
                    cf_path = os.path.join(tmp, "xf_acomp_%02d.wav" % i)
                    res_cf, ta_c, tb_c, _ = build_compensated_crossfade_audio(
                        clips_aud[i], orig_spans[i][1], clips_aud[i + 1], orig_spans[i + 1][0],
                        fallback_ov, cf_path, curve=curve, slack_b=0.0,
                        avail_a=avail_a, avail_b=avail_b,
                    )
                    if res_cf:
                        spans[i][1] -= ta_c
                        spans[i + 1][0] += tb_c
                        br_seams[i] = res_cf
        asegs = []
        for i in range(n):
            st, en = spans[i]
            if en > st:
                a_p = os.path.join(tmp, "xf_aseg_%02d.wav" % i)
                trim_audio(clips_aud[i], a_p, st, en - st)
                asegs.append(a_p)
            if i < n - 1 and i in br_seams:
                asegs.append(br_seams[i])
        aud_merged = concat_files(asegs, os.path.join(tmp, "xf_audio.wav"), "audio")
        if audio_only:
            return aud_merged
        inputs += ["-i", aud_merged]
        aud_idx = n
        parts.append("[%d:a]anull[aout]" % aud_idx)
        graph = ";".join(parts)
        out = os.path.join(tmp, "xfade.mp4")
        cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + [
            "-filter_complex", graph, "-map", "[%s]" % cur, "-map", "[aout]",
            "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", out]
        run(cmd)
        return out

    aud_base = 0 if audio_only else n
    for c in clips_aud:
        inputs += ["-i", c]
    if eff_mode == "cut" and n > 1:
        half = dur / 2.0
        achains = []
        for i in range(n):
            st = half if i > 0 else 0.0
            en = max(durs[i] - (half if i < n - 1 else 0.0), st + 0.001)
            parts.append("[%d:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS,"
                         "aresample=%d,aformat=channel_layouts=%s[a%d]"
                         % (aud_base + i, st, en, AUDIO_RATE, AUDIO_CHANNELS, i))
            achains.append("[a%d]" % i)
        parts.append("%sconcat=n=%d:v=0:a=1[aout]" % ("".join(achains), n))
        acur = "aout"
    elif eff_mode == "dip" and n > 1:
        half = dur / 2.0
        fade_len = min(half * 0.95, max(0.0, (audio_fade_ms if audio_fade_ms is not None else 60) / 1000.0))
        achains = []
        for i in range(n):
            st = half if i > 0 else 0.0
            en = max(durs[i] - (half if i < n - 1 else 0.0), st + 0.001)
            seg_len = en - st
            f_chain = []
            if fade_len > 0.001 and i > 0:
                f_chain.append("afade=t=in:st=0:d=%.6f:curve=%s" % (min(fade_len, seg_len / 2.0), curve))
            if fade_len > 0.001 and i < n - 1:
                fo = min(fade_len, seg_len / 2.0)
                f_chain.append("afade=t=out:st=%.6f:d=%.6f:curve=%s" % (max(seg_len - fo, 0.0), fo, curve))
            f_str = ("," + ",".join(f_chain)) if f_chain else ""
            parts.append("[%d:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS,"
                         "aresample=%d,aformat=channel_layouts=%s%s[a%d]"
                         % (aud_base + i, st, en, AUDIO_RATE, AUDIO_CHANNELS, f_str, i))
            achains.append("[a%d]" % i)
        parts.append("%sconcat=n=%d:v=0:a=1[aout]" % ("".join(achains), n))
        acur = "aout"
    else:
        if audio_fade_ms is not None and audio_fade_ms > 0:
            aud_ov = min(dur, max(0.01, audio_fade_ms / 1000.0))
        else:
            aud_ov = min(MAX_AUDIO_OVERLAP_S, dur) if dur > 0.42 else dur
        pad_trim = max(0.0, (dur - aud_ov) / 2.0)
        for i in range(n):
            st_trim = pad_trim if (i > 0 and pad_trim > 0.0005) else 0.0
            en_trim = max(durs[i] - (pad_trim if (i < n - 1 and pad_trim > 0.0005) else 0.0), st_trim + 0.001)
            if st_trim > 0.0 or en_trim < durs[i]:
                parts.append("[%d:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS,"
                             "aresample=%d,aformat=channel_layouts=%s[a%d]"
                             % (aud_base + i, st_trim, en_trim, AUDIO_RATE, AUDIO_CHANNELS, i))
            else:
                parts.append("[%d:a]aresample=%d,aformat=channel_layouts=%s[a%d]"
                             % (aud_base + i, AUDIO_RATE, AUDIO_CHANNELS, i))
        acur = "a0"
        for i in range(1, n):
            nxt = "af%d" % i
            parts.append("[%s][a%d]acrossfade=d=%.3f:c1=%s:c2=%s[%s]" % (acur, i, aud_ov, curve, curve, nxt))
            acur = nxt
        if n == 1:
            parts.append("[a0]anull[aout]")
            acur = "aout"
    graph = ";".join(parts)
    if audio_only:
        out_wav = os.path.join(tmp, "xf_audio.wav")
        cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + [
            "-filter_complex", graph, "-map", "[%s]" % acur,
            "-vn", "-c:a", "pcm_s16le", out_wav]
        run(cmd)
        return out_wav
    out = os.path.join(tmp, "xfade.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + [
        "-filter_complex", graph, "-map", "[%s]" % cur, "-map", "[%s]" % acur,
        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", out]
    run(cmd)
    return out


# --------------------------------------------------------------------------- основной поток
def detect_internal_seams(path, total_frames, fps, target_size=None, fit="pad",
                          clip_name=None, min_gap=None, start_offset=0, crop_anchor="center"):
    """Ищет внутренние резкие склейки и скачки движения внутри одного ролика."""
    clip_name = clip_name or os.path.basename(path)
    if np is None or total_frames < 5:
        return []
    sw, sh = _small_dims(target_size)
    parts = []
    if target_size and target_size[0] and target_size[1]:
        if fit == "crop":
            parts.append("scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d" % (sw, sh, sw, sh))
        else:
            parts.append("scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2" % (sw, sh, sw, sh))
        parts.append("setsar=1")
    else:
        parts.append("scale=%d:%d" % (sw, sh))
    vf = ",".join(parts)

    need = sw * sh * 3
    if total_frames <= 800:
        raw = decode_frames(path, vf=vf, pix_fmt="rgb24")
        n = min(total_frames, len(raw) // need)
        if n < 5:
            return []
        rgb = np.frombuffer(raw[:n * need], dtype=np.uint8).reshape(n, sh, sw, 3)
        gray = rgb.astype(np.float32).mean(axis=3)
    else:
        chunks = []
        s_idx = 0
        while s_idx < total_frames:
            cnt = min(400, total_frames - s_idx)
            arr = extract_small(path, s_idx, cnt, target_size=target_size, fit=fit, crop_anchor=crop_anchor)
            if len(arr) == 0:
                break
            chunks.append(arr.astype(np.float32).mean(axis=3))
            s_idx += len(arr)
        if not chunks:
            return []
        gray = np.concatenate(chunks, axis=0)
        n = len(gray)
        if n < 5:
            return []

    diffs = np.abs(gray[1:] - gray[:-1])
    step_mae = diffs.mean(axis=(1, 2))
    step_mse = (diffs ** 2).mean(axis=(1, 2))
    luma = gray.mean(axis=(1, 2))
    dluma0 = np.abs(luma[1:] - luma[:-1])

    flat = gray.reshape(n, -1)
    flat_c = flat - flat.mean(axis=1, keepdims=True)
    norms = np.sqrt((flat_c ** 2).sum(axis=1))
    dots = (flat_c[1:] * flat_c[:-1]).sum(axis=1)
    denom = norms[1:] * norms[:-1]
    zncc0 = np.where(denom > 1e-9, dots / denom, 0.0)

    candidates = []
    for k in range(2, max(2, n - 3)):
        lo = max(0, k - 5)
        hi = min(n - 1, k + 6)
        neigh_m = [float(step_mae[m]) for m in range(lo, hi) if m != k]
        neigh_z = [float(zncc0[m]) for m in range(lo, hi) if m != k]
        loc_mae = float(np.median(neigh_m)) if neigh_m else float(step_mae[k])
        loc_zncc = float(np.median(neigh_z)) if neigh_z else float(zncc0[k])
        raw_ratio = float(step_mae[k]) / max(loc_mae, 0.5)
        if (raw_ratio >= 1.8
                or (float(zncc0[k]) < 0.72 and (loc_zncc - float(zncc0[k])) >= 0.15)
                or float(dluma0[k]) >= AUTO_LUMA_JUMP):
            candidates.append((k, loc_zncc))

    verified = []
    h, w = gray.shape[1], gray.shape[2]
    for k, loc_zncc in candidates:
        a = gray[k]
        b = gray[k + 1]
        best_ssim = (-2.0, 0, 0)
        best_zncc = (-2.0, 0, 0)
        for dx, dy, ra, rb in _shift_grid(h, w):
            sc = ssim_score(a[ra], b[rb])
            if sc > best_ssim[0]:
                best_ssim = (sc, dx, dy)
            zn = _zncc(a[ra], b[rb])
            if zn > best_zncc[0]:
                best_zncc = (zn, dx, dy)
        ssim_v, shift_dx, shift_dy = float(round(best_ssim[0], 4)), int(best_ssim[1]), int(best_ssim[2])
        zncc_v = float(round(best_zncc[0], 4))
        dluma_v = float(round(float(dluma0[k]), 2))

        neigh_idx = [m for m in range(max(0, k - 3), min(n - 1, k + 4)) if m != k]
        if neigh_idx:
            intra_maes = [float(step_mae[m]) for m in neigh_idx]
            intra_ssims = [ssim_score(gray[m], gray[m + 1]) for m in neigh_idx]
            intra_mae = float(np.median(intra_maes))
            intra_ssim = float(np.median(intra_ssims))
        else:
            intra_mae = float(step_mae[k])
            intra_ssim = ssim_v

        seam_mae = float(step_mae[k])
        mse_v = float(step_mse[k])
        psnr_v = 99.0 if mse_v <= 0.0 else float(round(10.0 * math_log10(255.0 ** 2 / max(mse_v, 1e-9)), 2))
        jump_ratio = float(round(seam_mae / max(intra_mae, 0.5), 2))
        ssim_drop = float(round(intra_ssim - ssim_v, 4))
        shift_mag = math.hypot(shift_dx, shift_dy)

        cls = "same_plan" if zncc_v >= AUTO_ZNCC_SAME else "different"
        keep_cut = False
        if cls == "different" or dluma_v >= AUTO_LUMA_JUMP:
            if (jump_ratio >= 1.45
                    or ssim_drop >= 0.12
                    or (loc_zncc - zncc_v) >= 0.20):
                keep_cut = True
        elif jump_ratio >= 2.2:
            if (ssim_v < AUTO_SSIM_SAME_HARD
                    or ssim_drop >= AUTO_SSIM_DROP
                    or zncc_v < AUTO_ZNCC_SAME_HARD
                    or jump_ratio >= 3.0
                    or (shift_mag >= AUTO_SHIFT_JUMP and seam_mae >= 2.5)):
                keep_cut = True
        if not keep_cut:
            continue

        score = (1000.0 if cls == "different" else 0.0) + max(0.0, ssim_drop) * 100.0 + jump_ratio
        verified.append({
            "frame": int(k + start_offset),
            "psnr_db": psnr_v,
            "mae": float(round(seam_mae, 4)),
            "matched": False,
            "shifted": False,
            "a_index": int(k + start_offset),
            "b_index": int(k + 1 + start_offset),
            "ssim": ssim_v,
            "zncc": zncc_v,
            "dluma": dluma_v,
            "shift_dx": shift_dx,
            "shift_dy": shift_dy,
            "intra_mae": float(round(intra_mae, 3)),
            "intra_ssim": float(round(intra_ssim, 4)),
            "jump_ratio": jump_ratio,
            "ssim_drop": ssim_drop,
            "class": cls,
            "_score": score,
        })

    gap = max(6, int(min_gap) if min_gap else max(8, int(round(0.4 * (fps or 24.0)))))
    selected = []
    for item in sorted(verified, key=lambda x: x["_score"], reverse=True):
        if any(abs(item["frame"] - s["frame"]) < gap for s in selected):
            continue
        selected.append(item)
    selected.sort(key=lambda x: x["frame"])

    seams = []
    for idx, item in enumerate(selected):
        item.pop("_score", None)
        k = item["frame"]
        seams.append({
            "index": idx,
            "frame": k,
            "time_sec": round((k + 1) / float(fps or 24.0), 3),
            "from": "%s#f%d" % (clip_name, k),
            "to": "%s#f%d" % (clip_name, k + 1),
            "psnr_db": item["psnr_db"],
            "mae": item["mae"],
            "matched": False,
            "shifted": False,
            "a_index": item["a_index"],
            "b_index": item["b_index"],
            "ssim": item["ssim"],
            "zncc": item["zncc"],
            "dluma": item["dluma"],
            "shift_dx": item["shift_dx"],
            "shift_dy": item["shift_dy"],
            "intra_mae": item["intra_mae"],
            "intra_ssim": item["intra_ssim"],
            "jump_ratio": item["jump_ratio"],
            "ssim_drop": item["ssim_drop"],
            "zone": 0,
            "action": "hard_cut",
            "class": item["class"],
        })
    return seams


def _assemble_segments_and_audio(norm, auds, frames, seams, args, fps, width, height,
                                 tmp, here, report, seam_multiplier=None, zone_frames=24, out_override=None,
                                 audio_only=False):
    """Общий конвейер сборки видео-зон и Audio Crossfade для join и smooth."""
    audio_cf = not getattr(args, "no_audio_crossfade", False)
    report["audio_crossfade"] = audio_cf
    all_pure_audio = bool(seams) and all(s.get("pure_audio") for s in seams)
    if all_pure_audio and args.mode == "auto":
        for s in seams:
            s["action"] = "crossfade"
            s["zone"] = 0
            s["preset"] = "crossfade_short"
            s["preset_source"] = "audio_only"
    elif args.mode in ("auto", "manual"):
        non_pure = [s for s in seams if not s.get("pure_audio")]
        if non_pure:
            plan_seams(non_pure, args, fps, here)
        for s in seams:
            if s.get("pure_audio"):
                s["action"] = "crossfade"
                s["zone"] = 0
                s["preset"] = "crossfade_short"
                s["preset_source"] = "audio_only"
        if not (getattr(args, "interactive", False) or args.mode == "manual") and non_pure:
            print_plan(seams)
    elif args.mode == "cut":
        for s in seams:
            s["action"] = "hard_cut"
            s["zone"] = 0
            s["preset"] = "cut"
            s["preset_source"] = "mode"
    elif args.seam_vfi != "none":
        for s in seams:
            if s.get("matched"):
                s["action"] = "drop_duplicate"
                s["zone"] = 0
            else:
                s["action"] = "morph" if args.seam_mode == "morph" else "vfi_morph"
                s["zone"] = zone_frames
            s["preset"] = sp.nearest_preset_for_seam(s, fps)
            s["preset_source"] = "mode"
    elif args.mode == "xfade":
        for s in seams:
            s["action"] = "soft_fade"
            s["zone"] = max(1, int(round(getattr(args, "xfade_ms", 120) / 1000.0 * fps)))
            s["fade_ms"] = int(round(getattr(args, "xfade_ms", 120)))
            s["preset"] = sp.nearest_preset_for_seam(s, fps)
            s["preset_source"] = "mode"
    else:
        for s in seams:
            s["preset"] = sp.nearest_preset_for_seam(s, fps)
            s["preset_source"] = "mode"

    if getattr(args, "interactive", False) or args.mode == "manual":
        interactive_seam_review(seams, frames, args, fps, here,
                                lang=getattr(args, "lang_resolved", "en"))
        if getattr(args, "_vfi_backend_chosen", False):
            # движок интерполяции выбрали прямо в диалоге: обновляем отчёт,
            # перепланируем стыки под него (иначе остальные остались бы в CPU-режиме)
            # и возвращаем ручные правки
            report["vfi_backend"] = args.seam_vfi
            tokens = getattr(args, "_manual_edits", [])
            plan_seams(seams, args, fps, here)
            for idx, (action, value, meta) in parse_seam_override_details(
                    ",".join(tokens), fps=fps).items():
                if 1 <= idx <= len(seams):
                    _apply_seam_choice(seams[idx - 1], action, value, args, fps, here,
                                       label="manual", preset_meta=meta, preset_source="manual")
        print_plan(seams)

    keep = keep_ranges(seams, frames)
    enforce_zone_budget(seams, keep)
    if not audio_only:
        risk_report = analyze_seam_and_vram_risks(
            seams, frames, width, height, args, comfy_url=getattr(args, "comfy_url", None),
        )
        if risk_report.get("has_risks"):
            report["risks"] = risk_report
            print_seam_risks(risk_report)

        has_comfy_seams = any(
            s.get("zone") and s.get("action") in ("morph", "vfi_morph") for s in seams
        )
        if has_comfy_seams and getattr(args, "comfy_url", None):
            comfy_free_memory(args.comfy_url)

    zones = {}
    seam_full = {}
    zone_off = {}
    keep_comfy = bool(getattr(args, "keep_temp", False))
    cache_dir = resolve_cache_dir(args)

    def _fallback_seam_to_cpu_oom(seam_idx, seam_obj, want_z, exc_obj):
        avail_a = max(
            (keep[seam_idx][1] - keep[seam_idx][0])
            - (seams[seam_idx - 1]["zone"] if (seam_idx > 0 and seams[seam_idx - 1].get("action") != "morph") else 0)
            - 1,
            0,
        )
        avail_b = max(
            (keep[seam_idx + 1][1] - keep[seam_idx + 1][0])
            - (seams[seam_idx + 1]["zone"] if (seam_idx + 1 < len(seams) and seams[seam_idx + 1].get("action") != "morph") else 0)
            - 1,
            0,
        )
        eff_z = min(int(want_z), avail_a, avail_b)
        seam_obj["fallback"] = "cpu_oom"
        if eff_z >= 1:
            seam_obj["action"] = "soft_fade"
            seam_obj["zone"] = eff_z
            seam_obj["reason"] = ((seam_obj.get("reason") or "") + _msg(
                "; ComfyUI VRAM OOM - fallback to CPU dissolve",
                "; нехватка VRAM в ComfyUI - заменено CPU-растворением",
            ))
            print(_msg(
                "  seam %d: ComfyUI VRAM exhausted (%s) -> CPU dissolve (%d frames)"
                % (seam_idx + 1, str(exc_obj).splitlines()[0], eff_z),
                "  стык %d: нехватка VRAM в ComfyUI (%s) -> CPU-растворение (%d кадр.)"
                % (seam_idx + 1, str(exc_obj).splitlines()[0], eff_z),
            ))
            zones[seam_idx] = build_blend_zone(
                norm[seam_idx], norm[seam_idx + 1], keep, seam_idx, eff_z, fps,
                os.path.join(tmp, "zone_%02d.mp4" % seam_idx),
            )
        else:
            seam_obj["action"] = "hard_cut"
            seam_obj["zone"] = 0
            seam_obj["reason"] = ((seam_obj.get("reason") or "") + _msg(
                "; ComfyUI VRAM OOM - fallback to cut",
                "; нехватка VRAM в ComfyUI - заменено прямым стыком",
            ))
            print(_msg(
                "  seam %d: ComfyUI VRAM exhausted -> hard cut" % (seam_idx + 1),
                "  стык %d: нехватка VRAM в ComfyUI -> прямой стык" % (seam_idx + 1),
            ))

    for i in range(len(norm) - 1):
        z = seams[i]["zone"]
        if audio_only or not z:
            continue
        s = seams[i]
        if s["action"] == "morph":
            na = keep[i][1] - keep[i][0]
            nb = keep[i + 1][1] - keep[i + 1][0]
            edge_a = min(na, 4)
            edge_b = min(nb, 4)
            a_clip, a_aud, b_clip, b_aud = seam_inputs(
                norm, auds, frames, keep, i, fps, tmp,
                tail_a=edge_a, head_b=edge_b,
            )
            wf = s.get("workflow") or args.workflow
            mult = s.get("multiplier") or seam_multiplier
            try:
                res = run_seam_interpolation(args.comfy_url, wf, args.comfy_input,
                                             a_clip, b_clip, z, tmp,
                                             aud_a=a_aud, aud_b=b_aud, fps=fps,
                                             multiplier=mult, keep_temp=keep_comfy,
                                             cache_dir=cache_dir)
                seam_full[i] = res
                zone_off[i] = edge_a
                zv = os.path.join(tmp, "zone_%02d.mp4" % i)
                trim_video(res, zv, edge_a, z, fps, width=width, height=height)
                zones[i] = zv
            except Exception as exc:
                if is_cuda_oom_error(exc):
                    _fallback_seam_to_cpu_oom(i, s, z, exc)
                else:
                    raise
            continue
        if s["action"] == "vfi_morph":
            na = keep[i][1] - keep[i][0]
            nb = keep[i + 1][1] - keep[i + 1][0]
            if na >= z + 1 and nb >= z + 1:
                na_seam = min(na, z + 2)
                nb_seam = min(nb, z + 2)
                a_clip, a_aud, b_clip, b_aud = seam_inputs(
                    norm, auds, frames, keep, i, fps, tmp,
                    tail_a=na_seam, head_b=nb_seam,
                )
                wf = s.get("workflow") or args.workflow
                mult = s.get("multiplier") or seam_multiplier
                try:
                    res = run_seam_interpolation(args.comfy_url, wf, args.comfy_input,
                                                 a_clip, b_clip, z, tmp,
                                                 aud_a=a_aud, aud_b=b_aud, fps=fps,
                                                 multiplier=mult, keep_temp=keep_comfy,
                                                 cache_dir=cache_dir)
                    seam_full[i] = res
                    zone_off[i] = max(na_seam - z, 0)
                    zv = os.path.join(tmp, "zone_%02d.mp4" % i)
                    trim_video(res, zv, max(na_seam - z, 0), z, fps, width=width, height=height)
                    zones[i] = zv
                except Exception as exc:
                    if is_cuda_oom_error(exc):
                        _fallback_seam_to_cpu_oom(i, s, z, exc)
                    else:
                        raise
                continue
            s["action"] = "soft_fade"
            s["zone"] = max(1, min(z - 1, na, nb))
            s["reason"] = ((s.get("reason") or "") +
                           _msg("; clip shorter than zone - fallback to dissolve",
                                "; ролик короче зоны - заменено растворением"))
            z = s["zone"]
            print(_msg(
                "  seam %d: clip shorter than interpolation zone - %d-frame dissolve",
                "  стык %d: ролик короче зоны интерполяции - растворение %d кадров",
            ) % (i + 1, z))
        zv = build_blend_zone(norm[i], norm[i + 1], keep, i, z, fps,
                              os.path.join(tmp, "zone_%02d.mp4" % i))
        zones[i] = zv

    est_total_frames = sum(max(keep[i][1] - keep[i][0], 0) for i in range(len(norm)))
    for s in seams:
        if s.get("zone"):
            if s.get("action") == "morph":
                est_total_frames += int(s["zone"])
            else:
                est_total_frames -= int(s["zone"])
    report["estimated_video_frames"] = int(est_total_frames)
    report["estimated_video_duration"] = round(est_total_frames / float(fps), 4) if fps else 0.0
    if not audio_only:
        segments = build_segments(norm, frames, seams, keep, fps, tmp, zones)
        vid = concat_files(segments, os.path.join(tmp, "video.mp4"), "video")
    else:
        vid = None
    report["seams"] = seams

    if all_pure_audio:
        base = [(0.0, float(ffprobe(auds[i]).get("duration") or (keep[i][1] / float(fps)))) for i in range(len(norm))]
    else:
        base = [(keep[i][0] / float(fps), keep[i][1] / float(fps)) for i in range(len(norm))]
    spans = []
    for i in range(len(norm)):
        s0, e0 = base[i]
        if i > 0 and seams[i - 1]["zone"] and seams[i - 1].get("action") != "morph":
            s0 += seams[i - 1]["zone"] / float(fps)
        if i < len(norm) - 1 and seams[i]["zone"] and seams[i].get("action") != "morph":
            e0 -= seams[i]["zone"] / float(fps)
        spans.append([s0, max(e0, s0)])
    orig_spans = [tuple(sp) for sp in spans]

    custom_fade_ms = getattr(args, "audio_fade_ms", None)
    dip_ms = getattr(args, "dip_ms", 60)
    dip_ms_explicit = getattr(args, "_dip_ms_explicit", False)
    morph_audio_opt = getattr(args, "morph_audio", "auto")
    global_audio_mode = getattr(args, "audio_mode", "auto") or "auto"
    if not audio_cf:
        global_audio_mode = "cut"
    global_audio_curve = getattr(args, "audio_curve", None)
    audio_silence_mode = getattr(args, "audio_silence", "off") or "off"
    audio_ov_map = parse_audio_overrides(getattr(args, "audio_override", None))
    for idx_ov, ov_spec in audio_ov_map.items():
        if 0 <= idx_ov < len(seams):
            seams[idx_ov]["audio_mode"] = ov_spec["mode"]
            if ov_spec.get("ms") is not None:
                seams[idx_ov]["audio_ms"] = ov_spec["ms"]
            if ov_spec.get("curve"):
                seams[idx_ov]["audio_curve"] = ov_spec["curve"]
            seams[idx_ov]["audio_source"] = "manual"

    report["audio"] = {
        "mode": global_audio_mode,
        "fade_ms": custom_fade_ms,
        "curve": global_audio_curve or "auto",
        "morph_audio": morph_audio_opt,
        "audio_silence": audio_silence_mode,
    }

    seam_fade_s = [0.0] * len(seams)
    seam_fade_curve = ["qsin"] * len(seams)
    seam_audio_off = [False] * len(seams)
    seam_eff_mode = ["auto"] * len(seams)
    seam_eff_ms = [None] * len(seams)
    exact_ov = {}
    comp_ov = {}
    bridge_ov = {}
    morph_stretch = {}

    for i, s in enumerate(seams):
        eff_mode = s.get("audio_mode") or global_audio_mode
        eff_ms = s.get("audio_ms") if s.get("audio_ms") is not None else custom_fade_ms
        eff_curve = s.get("audio_curve") or global_audio_curve
        if eff_mode == "cut":
            seam_audio_off[i] = True
        seam_eff_mode[i] = eff_mode
        seam_eff_ms[i] = eff_ms

        if audio_silence_mode == "bridge" and not seam_audio_off[i]:
            dur_z = (s["zone"] / float(fps)) if s["zone"] else 0.0
            avail_a = spans[i][1] - spans[i][0]
            avail_b = spans[i + 1][1] - spans[i + 1][0]
            _, trail_a, _ = detect_audio_edge_silence(auds[i], spans[i][0], orig_spans[i][1])
            head_b, _, _ = detect_audio_edge_silence(auds[i + 1], orig_spans[i + 1][0], spans[i + 1][1])
            if trail_a >= 0.02 or head_b >= 0.02 or (trail_a + head_b) >= 0.025:
                use_curve = eff_curve if eff_curve in AUDIO_CURVES else ("tri" if s.get("class") == "same_plan" else "hsin")
                des_ov = (eff_ms / 1000.0) if (eff_ms is not None and eff_ms > 0) else None
                br_path = os.path.join(tmp, "abridge_%02d.wav" % i)
                res_br, win_a, win_b, ta_sil, tb_sil = build_silence_bridge_audio(
                    auds[i], orig_spans[i][1], auds[i + 1], orig_spans[i + 1][0],
                    dur_z, br_path, curve=use_curve,
                    trail_a=trail_a, head_b=head_b,
                    avail_a=avail_a, avail_b=avail_b, desired_ov=des_ov,
                )
                if res_br:
                    spans[i][1] -= win_a
                    spans[i + 1][0] += win_b
                    bridge_ov[i] = res_br
                    s["audio"] = "silence_bridge"
                    s["audio_detail"] = {
                        "mode": eff_mode,
                        "ms": int(round(dur_z * 1000)),
                        "curve": use_curve,
                        "source": s.get("audio_source", "auto"),
                        "tail_sil_ms": int(round(trail_a * 1000)),
                        "head_sil_ms": int(round(head_b * 1000)),
                        "silence_bridged_ms": int(round((ta_sil + tb_sil) * 1000)),
                    }
                    print(_msg(
                        "  seam %d -> %d: audio bridge - pulled %.0f ms tail + %.0f ms head (0 video frames cut)"
                        % (i + 1, i + 2, ta_sil * 1000.0, tb_sil * 1000.0),
                        "  стык %d -> %d: аудио-подтяжка - сжато %.0f мс хвоста + %.0f мс начала (кадры видео не режутся)"
                        % (i + 1, i + 2, ta_sil * 1000.0, tb_sil * 1000.0),
                    ))
                    continue

        if s["zone"]:
            if seam_audio_off[i]:
                s["audio"] = "silence" if s["action"] == "morph" else "hard_cut"
                s["audio_detail"] = {"mode": "cut", "ms": 0, "curve": None, "source": s.get("audio_source", "auto")}
            elif s["action"] == "morph":
                dur = s["zone"] / float(fps)
                use_curve = eff_curve if eff_curve in AUDIO_CURVES else ("tri" if s.get("class") == "same_plan" else "hsin")
                if eff_mode == "dip":
                    s["audio"] = "dip_fade"
                    s["audio_detail"] = {"mode": "dip", "ms": eff_ms or int(round(dur * 1000)), "curve": use_curve, "source": s.get("audio_source", "auto")}
                elif eff_mode == "morph_ambient":
                    s["audio"] = "morph_ambient"
                    s["audio_detail"] = {"mode": "morph_ambient", "ms": int(round(dur * 1000)), "curve": use_curve, "source": s.get("audio_source", "auto")}
                else:
                    rem_a = spans[i][1] - spans[i][0]
                    rem_b = spans[i + 1][1] - spans[i + 1][0]
                    orig_a = orig_spans[i][1] - orig_spans[i][0]
                    orig_b = orig_spans[i + 1][1] - orig_spans[i + 1][0]
                    # Для роликов >= 2.2 с даже короткий морф в режиме auto пускаем вперёд через мягкий stretch (r >= 0.78),
                    # чтобы полностью исключить areverse-эхо и lowpass-гул
                    try_forward_stretch = (
                        eff_mode == "morph_stretch"
                        or (dur > MORPH_MICRO_AUDIO_MAX_S)
                        or (morph_audio_opt in ("auto", "stretch") and rem_a >= 2.2 and rem_b >= 2.2 and dur >= 0.035)
                    )
                    if try_forward_stretch:
                        chosen_ma = "stretch" if eff_mode == "morph_stretch" else morph_audio_opt
                        if chosen_ma == "auto":
                            chosen_ma = detect_morph_audio_mode(
                                auds[i], spans[i][1],
                                auds[i + 1], spans[i + 1][0],
                                dur, rem_a, rem_b,
                            )
                        if chosen_ma == "stretch":
                            cap_a, cap_b, r_target, r_min, max_ov = _clip_audio_seam_budget(
                                rem_a, rem_b, dur_zone=dur, orig_a=orig_a, orig_b=orig_b,
                            )
                            ov_est = min(max_ov, max(0.06, dur * 0.40))
                            half_est = (dur + ov_est) / 2.0
                            need_win = half_est * (r_target / max(1.0 - r_target, 0.05))
                            win_a = min(cap_a, max(dur, 0.45, need_win))
                            win_b = min(cap_b, max(dur, 0.45, need_win))
                            ov_est = min(ov_est, max(0.06, min(win_a, win_b) * 0.35))
                            half_est = (dur + ov_est) / 2.0
                            r_a_est = win_a / (win_a + half_est + 0.008)
                            r_b_est = win_b / (win_b + half_est + 0.008)
                            if win_a >= 0.20 and win_b >= 0.20 and r_a_est >= r_min and r_b_est >= r_min:
                                spans[i][1] -= win_a
                                spans[i + 1][0] += win_b
                                morph_stretch[i] = (win_a, win_b, orig_spans[i][1], orig_spans[i + 1][0], use_curve, ov_est)
                                s["audio"] = "morph_stretch"
                            else:
                                s["audio"] = "morph_ambient" if dur > MORPH_MICRO_AUDIO_MAX_S else "morph_crossfade"
                        else:
                            s["audio"] = "morph_ambient" if dur > MORPH_MICRO_AUDIO_MAX_S else "morph_crossfade"
                        s["audio_detail"] = {"mode": s["audio"], "ms": int(round(dur * 1000)), "curve": use_curve, "source": s.get("audio_source", "auto")}
                    else:
                        s["audio"] = "morph_crossfade"
                        s["audio_detail"] = {"mode": "crossfade", "ms": int(round(dur * 1000)), "curve": use_curve, "source": s.get("audio_source", "auto")}
            else:
                use_curve = eff_curve if eff_curve in AUDIO_CURVES else ("tri" if s.get("class") == "same_plan" else "qsin")
                seam_fade_curve[i] = use_curve
                s["audio_detail"] = {"mode": eff_mode, "ms": eff_ms, "curve": use_curve, "source": s.get("audio_source", "auto")}
            continue

        if seam_audio_off[i]:
            seam_fade_s[i] = 0.0
            s["audio"] = "hard_cut"
            s["audio_detail"] = {"mode": "cut", "ms": 0, "curve": None, "source": s.get("audio_source", "auto")}
        elif eff_mode == "crossfade" and s.get("pure_audio"):
            ms = eff_ms if eff_ms is not None else 240
            use_curve = eff_curve if eff_curve in AUDIO_CURVES else "qsin"
            avail_a = spans[i][1] - spans[i][0]
            avail_b = spans[i + 1][1] - spans[i + 1][0]
            ov_pa = min(max(0.0, ms / 1000.0), max(0.0, avail_a * 0.40), max(0.0, avail_b * 0.40))
            if ov_pa >= 0.012:
                spans[i][1] -= ov_pa
                spans[i + 1][0] += ov_pa
                pa_path = os.path.join(tmp, "apa_%02d.wav" % i)
                fmt_pa = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
                run([
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", "%.6f" % max(orig_spans[i][1] - ov_pa, 0.0), "-t", "%.6f" % ov_pa, "-i", auds[i],
                    "-ss", "%.6f" % orig_spans[i + 1][0], "-t", "%.6f" % ov_pa, "-i", auds[i + 1],
                    "-filter_complex",
                    "[0:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[a0];"
                    "[1:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[a1];"
                    "[a0][a1]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
                    % (fmt_pa, ov_pa, ov_pa, fmt_pa, ov_pa, ov_pa, ov_pa, use_curve, use_curve, ov_pa),
                    "-map", "[a]", "-c:a", "pcm_s16le", pa_path,
                ])
                comp_ov[i] = pa_path
                s["audio"] = "crossfade"
            else:
                seam_fade_s[i] = 0.0
                s["audio"] = "hard_cut"
            s["audio_detail"] = {"mode": "crossfade", "ms": int(round(ov_pa * 1000)), "curve": use_curve, "source": s.get("audio_source", "auto")}
        elif eff_mode == "crossfade":
            ms = eff_ms if eff_ms is not None else 120
            use_curve = eff_curve if eff_curve in AUDIO_CURVES else "qsin"
            if ms <= 0:
                seam_fade_s[i] = 0.0
                s["audio"] = "hard_cut"
            else:
                dur_ov = ms / 1000.0
                slack_b = base[i + 1][0] if s.get("action") == "drop_duplicate" and s.get("matched") else 0.0
                avail_a = spans[i][1] - spans[i][0]
                avail_b = spans[i + 1][1] - spans[i + 1][0]
                ov_path = os.path.join(tmp, "acomp_%02d.wav" % i)
                res_path, ta, tb, used_ov = build_compensated_crossfade_audio(
                    auds[i], orig_spans[i][1], auds[i + 1], orig_spans[i + 1][0],
                    dur_ov, ov_path, curve=use_curve, slack_b=slack_b,
                    avail_a=avail_a, avail_b=avail_b,
                )
                if res_path:
                    spans[i][1] -= ta
                    spans[i + 1][0] += tb
                    comp_ov[i] = res_path
                    s["audio"] = "compensated_crossfade" if abs(tb) > 0.001 else "exact_crossfade"
                else:
                    seam_fade_s[i] = dur_ov
                    seam_fade_curve[i] = use_curve
                    s["audio"] = "crossfade"
            s["audio_detail"] = {"mode": "crossfade", "ms": ms, "curve": use_curve, "source": s.get("audio_source", "auto")}
        elif eff_mode == "dip" or (eff_mode == "auto" and args.mode == "dip"):
            ms = eff_ms if eff_ms is not None else dip_ms
            use_curve = eff_curve if eff_curve in AUDIO_CURVES else "qsin"
            seam_fade_s[i] = max(0.0, ms / 1000.0)
            seam_fade_curve[i] = use_curve
            s["audio"] = "dip_fade" if ms > 0 else "hard_cut"
            s["audio_detail"] = {"mode": "dip", "ms": ms, "curve": use_curve, "source": s.get("audio_source", "auto")}
        elif eff_ms is not None:
            use_curve = eff_curve if eff_curve in AUDIO_CURVES else "qsin"
            seam_fade_s[i] = max(0.0, eff_ms / 1000.0)
            seam_fade_curve[i] = use_curve
            s["audio"] = "crossfade" if eff_ms > 0 else "hard_cut"
            s["audio_detail"] = {"mode": eff_mode, "ms": eff_ms, "curve": use_curve, "source": s.get("audio_source", "auto")}
        elif s.get("action") == "drop_duplicate":
            slack_b = base[i + 1][0]
            len_a = orig_spans[i][1] - orig_spans[i][0]
            ov = min(DEFAULT_EXACT_OVERLAP_S, slack_b, len_a * 0.42)
            use_curve = eff_curve if eff_curve in AUDIO_CURVES else "tri"
            if s.get("matched") and ov >= 0.008:
                spans[i][1] -= ov
                exact_ov[i] = (ov, orig_spans[i][1], base[i + 1][0], use_curve)
                s["audio"] = "exact_crossfade"
            else:
                seam_fade_s[i] = DEFAULT_HARD_CUT_DECLICK_MS / 1000.0
                seam_fade_curve[i] = eff_curve if eff_curve in AUDIO_CURVES else "hsin"
                s["audio"] = "declick_crossfade"
            s["audio_detail"] = {"mode": "auto", "ms": int(round(ov * 1000)) if i in exact_ov else DEFAULT_HARD_CUT_DECLICK_MS, "curve": seam_fade_curve[i] if i not in exact_ov else use_curve, "source": s.get("audio_source", "auto")}
        elif s.get("pure_audio"):
            avail_a = spans[i][1] - spans[i][0]
            avail_b = spans[i + 1][1] - spans[i + 1][0]
            req_ov = (eff_ms / 1000.0) if (eff_ms is not None and eff_ms > 0) else 0.24
            ov_pa = min(req_ov, max(0.0, avail_a * 0.40), max(0.0, avail_b * 0.40))
            use_curve = eff_curve if eff_curve in AUDIO_CURVES else "qsin"
            if ov_pa >= 0.012:
                spans[i][1] -= ov_pa
                spans[i + 1][0] += ov_pa
                pa_path = os.path.join(tmp, "apa_%02d.wav" % i)
                fmt_pa = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
                run([
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", "%.6f" % max(orig_spans[i][1] - ov_pa, 0.0),
                    "-t", "%.6f" % ov_pa, "-i", auds[i],
                    "-ss", "%.6f" % orig_spans[i + 1][0], "-t", "%.6f" % ov_pa, "-i", auds[i + 1],
                    "-filter_complex",
                    "[0:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[a0];"
                    "[1:a]%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[a1];"
                    "[a0][a1]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
                    % (fmt_pa, ov_pa, ov_pa, fmt_pa, ov_pa, ov_pa, ov_pa, use_curve, use_curve, ov_pa),
                    "-map", "[a]", "-c:a", "pcm_s16le", pa_path,
                ])
                comp_ov[i] = pa_path
                s["audio"] = "crossfade"
                s["audio_detail"] = {"mode": "crossfade", "ms": int(round(ov_pa * 1000)), "curve": use_curve, "source": s.get("audio_source", "auto")}
            else:
                seam_fade_s[i] = 0.0
                s["audio"] = "hard_cut"
                s["audio_detail"] = {"mode": "cut", "ms": 0, "curve": None, "source": s.get("audio_source", "auto")}
        else:
            ms = dip_ms if dip_ms_explicit else DEFAULT_HARD_CUT_DECLICK_MS
            seam_fade_s[i] = max(0.0, ms / 1000.0)
            seam_fade_curve[i] = eff_curve if eff_curve in AUDIO_CURVES else ("qsin" if dip_ms_explicit else "hsin")
            s["audio"] = "dip_crossfade" if ms > 0 else "hard_cut"
            s["audio_detail"] = {"mode": "auto", "ms": ms, "curve": seam_fade_curve[i], "source": s.get("audio_source", "auto")}

    if args.mode == "dip" and audio_cf and not any(s["zone"] for s in seams):
        report["note"] = _msg(
            "dip audio crossfade %d ms per seam (audio duration = video duration)"
            % (custom_fade_ms if custom_fade_ms is not None else dip_ms),
            "провальный кросс-фейд звука %d мс на каждом стыке (длина звука = длина видео)"
            % (custom_fade_ms if custom_fade_ms is not None else dip_ms),
        )

    asegs = []
    for i in range(len(norm)):
        start, end = spans[i]
        if end > start:
            length = end - start
            fi = seam_fade_s[i - 1] if (i > 0 and not seams[i - 1]["zone"]) else 0.0
            fo = seam_fade_s[i] if (i < len(norm) - 1 and not seams[i]["zone"]) else 0.0
            fi = min(fi, length / 2.0) if fi > 0 else 0.0
            fo = min(fo, length / 2.0) if fo > 0 else 0.0
            curve_in = seam_fade_curve[i - 1] if i > 0 else "qsin"
            curve_out = seam_fade_curve[i] if i < len(norm) - 1 else "qsin"
            if fi > 0.0 or fo > 0.0:
                for k, (ps, pd, cfi, cfo) in enumerate(dip_segments(start, end, fi, fo)):
                    a = os.path.join(tmp, "aseg_%02d_%d.wav" % (i, k))
                    seg_curve = curve_in if (cfi > 0 and (cfo == 0 or cfi >= cfo)) else curve_out
                    fade_audio(auds[i], a, ps, pd, cfi, cfo, curve=seg_curve)
                    asegs.append(a)
            else:
                a = os.path.join(tmp, "aseg_%02d.wav" % i)
                trim_audio(auds[i], a, start, length)
                asegs.append(a)
        if i < len(norm) - 1 and i in bridge_ov:
            asegs.append(bridge_ov[i])
        elif i < len(norm) - 1 and i in comp_ov:
            asegs.append(comp_ov[i])
        elif i < len(norm) - 1 and i in exact_ov:
            ov, a_end_t, b_start_t, ex_curve = exact_ov[i]
            ex_path = os.path.join(tmp, "aexact_%02d.wav" % i)
            build_exact_overlap_audio(auds[i], a_end_t, auds[i + 1], b_start_t, ov, ex_path, curve=ex_curve)
            asegs.append(ex_path)
        elif i < len(norm) - 1 and seams[i]["zone"]:
            zone_audio = os.path.join(tmp, "azone_%02d.wav" % i)
            z = seams[i]["zone"]
            dur = z / float(fps)
            if seam_audio_off[i]:
                if seams[i]["action"] == "morph":
                    build_silence_audio(dur, zone_audio)
                    seams[i]["audio"] = "silence"
                else:
                    build_zone_hardcut_audio(auds, base, i, z, fps, zone_audio)
                    seams[i]["audio"] = "hard_cut"
            elif seams[i]["action"] == "morph":
                if i in morph_stretch:
                    win_a, win_b, seg_a_end, seg_b_start, m_curve, m_ov = morph_stretch[i]
                    build_morph_stretch_audio(
                        auds[i], seg_a_end, auds[i + 1], seg_b_start,
                        win_a, win_b, dur, zone_audio, curve=m_curve, ov_override=m_ov,
                    )
                    seams[i]["audio"] = "morph_stretch"
                elif seams[i].get("audio") == "morph_ambient" or dur > MORPH_MICRO_AUDIO_MAX_S:
                    build_morph_bridge_audio(
                        auds, base, i, z, fps, zone_audio,
                        tail_cap=MORPH_AMBIENT_TAIL_MAX_S, warm_lowpass=True,
                    )
                elif seam_eff_mode[i] == "dip":
                    z_fd = min(dur / 2.0, max(0.01, (seam_eff_ms[i] or int(round(dur * 500))) / 1000.0))
                    build_zone_hardcut_audio(auds, base, i, z, fps, zone_audio)
                    fa_tmp = zone_audio.replace(".wav", "_zdip.wav")
                    _dip_zone_audio_midpoint(zone_audio, fa_tmp, dur, z_fd, curve=seam_fade_curve[i] or "qsin")
                    shutil.move(fa_tmp, zone_audio)
                    seams[i]["audio"] = "dip_fade"
                else:
                    build_morph_bridge_audio(auds, base, i, z, fps, zone_audio)
                    seams[i]["audio"] = "morph_crossfade"
            elif seams[i]["action"] == "vfi_morph" and i in seam_full and ffprobe(seam_full[i]).get("has_audio"):
                off = zone_off.get(i, keep[i][1] - z)
                run(["ffmpeg", "-y", "-v", "error",
                     "-ss", "%.6f" % max(off / float(fps), 0.0),
                     "-i", seam_full[i], "-t", "%.6f" % dur, "-vn",
                     "-af", "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS),
                     "-c:a", "pcm_s16le", zone_audio])
                seams[i]["audio"] = "vfi_crossfade"
            elif seam_eff_mode[i] == "dip":
                z_fd = min(dur / 2.0, max(0.01, (seam_eff_ms[i] or 60) / 1000.0))
                build_zone_hardcut_audio(auds, base, i, z, fps, zone_audio)
                fa_tmp = zone_audio.replace(".wav", "_zdip.wav")
                _dip_zone_audio_midpoint(zone_audio, fa_tmp, dur, z_fd, curve=seam_fade_curve[i] or "qsin")
                shutil.move(fa_tmp, zone_audio)
                seams[i]["audio"] = "dip_fade"
            else:
                z_curve = seam_fade_curve[i] if (seams[i].get("audio_curve") or global_audio_curve) else None
                z_fdur = (seam_eff_ms[i] / 1000.0) if (seam_eff_ms[i] is not None and seam_eff_ms[i] > 0) else None
                build_zone_audio(
                    auds, base, i, z, fps, zone_audio,
                    seam_class=seams[i].get("class", "different"),
                    curve=z_curve, fade_dur=z_fdur,
                )
                seams[i]["audio"] = "crossfade_capped" if (z_fdur is None and dur > 0.42) else "crossfade"
            asegs.append(zone_audio)

    aud = concat_files(asegs, os.path.join(tmp, "audio.wav"), "audio")
    target_out = os.path.abspath(out_override or args.out)
    ensure_parent_dir(target_out)
    if audio_only:
        return export_audio_only(aud, target_out)
    return mux(vid, aud, target_out)


def analyze(args):
    check_ffmpeg_tools()
    paths = collect_clips(args.input_dir, args.input, args.pattern)
    if not args.input and not getattr(args, "pattern", None) and len(paths) >= 2:
        scan = detect_filename_order_issues(paths)
        if scan["ambiguous"]:
            paths = resolve_ambiguous_clip_order(
                paths, scan, args.input_dir, lang=getattr(args, "lang_resolved", "en"),
            )
    infos = []
    for p in paths:
        info = ffprobe(p)
        info["frames"] = count_frames(p)
        if info.get("fps"):
            info["duration"] = info["frames"] / info["fps"]
        infos.append(info)
    for info in infos:
        if not args.no_trim_black and info.get("fps") and info.get("width"):
            s0, e0 = black_trim_range(info["path"], info["width"], info["height"], args.black_thresh)
            if (s0, e0) != (0, info["frames"]):
                info["black_trim"] = [s0, e0]
                print(_msg(
                    "  black padding: %s - %d frames at start, %d at end (will trim on join)",
                    "  чёрный padding: %s - %d кадров в начале, %d в конце (обрежется при сборке)",
                ) % (info["name"], s0, info["frames"] - e0))

    if getattr(args, "seam_vfi", "none") != "none":
        try:
            check_vfi_node(args.comfy_url, args.seam_vfi, timeout=5)
        except SystemExit as exc:
            args._vfi_block_reason = str(exc)

    seams = []
    target_w = getattr(args, "width", None) or infos[0].get("width")
    target_h = getattr(args, "height", None) or infos[0].get("height")
    target = (target_w, target_h)
    fit_mode = getattr(args, "fit", "pad")
    anchor_mode = getattr(args, "crop_anchor", "center")
    if len(infos) == 1:
        one = infos[0]
        seams = detect_internal_seams(
            one["path"], one.get("frames", 0), one.get("fps") or 24.0,
            target_size=target, fit=fit_mode, clip_name=one["name"],
            min_gap=getattr(args, "min_gap", None), crop_anchor=anchor_mode,
        )
    else:
        for i in range(len(infos) - 1):
            a, b = infos[i], infos[i + 1]
            a_end = (a.get("black_trim") or [0, a["frames"]])[1]
            b_start = (b.get("black_trim") or [0, b["frames"]])[0]
            wa = max(1, min(args.seam_search, a_end))
            wb = max(1, min(args.seam_search, b["frames"] - b_start))
            try:
                res = seam_search(a["path"], a_end - wa, wa, b["path"], b_start, wb,
                                  args.match_db, target_size=target, fit=fit_mode,
                                  crop_anchor=anchor_mode)
            except Exception as exc:
                res = {"psnr_db": None, "mae": None, "matched": False, "shifted": False,
                       "a_index": a_end - 1, "b_index": b_start, "pairs": 0,
                       "error": str(exc)}
            idx_a = res.get("a_index") if res.get("matched") else a_end - 1
            idx_b = res.get("b_index") if res.get("matched") else b_start
            met = seam_metrics(a["path"], idx_a, b["path"], idx_b, target_size=target,
                               fit=fit_mode, crop_anchor=anchor_mode)
            seam = {
                "index": i,
                "from": a["name"],
                "to": b["name"],
                "psnr_db": res.get("psnr_db"),
                "mae": res.get("mae"),
                "identical": bool(res.get("mae") == 0),
                "matched": bool(res.get("matched")),
                "shifted": bool(res.get("shifted")),
                "a_index": res.get("a_index"),
                "b_index": res.get("b_index"),
                "pairs_tested": res.get("pairs"),
                "ssim": met["ssim"], "zncc": met["zncc"], "dluma": met["dluma"],
                "shift_dx": met["shift_dx"], "shift_dy": met["shift_dy"],
                "intra_mae": met["intra_mae"], "intra_ssim": met["intra_ssim"],
                "jump_ratio": met["jump_ratio"], "ssim_drop": met["ssim_drop"],
                "action": "drop_duplicate" if res.get("matched") else "hard_cut",
            }
            seam["class"] = classify_seam(seam, met)
            seams.append(seam)

    plan_err = None
    try:
        fps_a = infos[0].get("fps") or 30.0
        plan_seams(seams, args, fps_a, os.path.dirname(os.path.abspath(__file__)))
    except SystemExit as exc:
        plan_err = str(exc)
    report = {"clips": infos, "seams": seams, "single_clip": len(infos) == 1}
    risk_rep = None
    if plan_err is None and seams:
        analyze_frames = [i.get("frames") or 0 for i in infos] if len(infos) > 1 else None
        risk_rep = analyze_seam_and_vram_risks(
            seams, analyze_frames, target_w or 0, target_h or 0, args,
            comfy_url=getattr(args, "comfy_url", None),
        )
        if risk_rep.get("has_risks"):
            report["risks"] = risk_rep
    rep_path = resolve_report_path(args.report, input_dir=args.input_dir)
    if rep_path:
        ensure_parent_dir(rep_path)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
        print(_msg("report: %s" % rep_path, "отчёт: %s" % rep_path))
    print(_msg("clips: %d" % len(infos), "роликов: %d" % len(infos)))
    for i, info in enumerate(infos):
        print(_msg(
            "  %2d. %-28s %sx%s  %5.2f fps  %4d frames  %6.2f s  audio: %s",
            "  %2d. %-28s %sx%s  %5.2f fps  %4d кадров  %6.2f с  звук: %s",
        ) % (i + 1, info["name"], info.get("width"), info.get("height"),
             info.get("fps", 0), info.get("frames", 0), info.get("duration", 0),
             _msg("yes", "да") if info["has_audio"] else _msg("no", "нет")))
    sizes = sorted(set((i.get("width"), i.get("height")) for i in infos))
    if len(sizes) > 1 and target_w and target_h:
        print(_msg(
            "clip resolutions differ: %s -> joining at %dx%d",
            "разрешения роликов различаются: %s -> при сборке берётся %dx%d",
        ) % (", ".join("%dx%d" % s for s in sizes), target_w, target_h))
    fps_vals = sorted(set(round(i.get("fps") or 0, 3) for i in infos))
    if len(fps_vals) > 1:
        print(_msg("clip FPS values differ: %s", "fps роликов различаются: %s")
              % ", ".join("%.3f" % f for f in fps_vals))
        print(_msg(
            "  target FPS defaults to first clip (%.3f), others are converted",
            "  при сборке целевой fps берётся из первого ролика (%.3f), остальные приводятся к нему",
        ) % (infos[0].get("fps") or 0))
        print(_msg(
            "  upsampling duplicates frames (stutter); use --interp rife (ComfyUI) or --interp minterpolate (CPU)",
            "  повышением fps кадры дублируются (\"залипание\"); интерполяция: "
            "--interp rife (ComfyUI) или --interp minterpolate (CPU)",
        ))
    if len(infos) == 1:
        print(_msg(
            "internal jumps detected (smooth scan): %d",
            "обнаруженные внутренние скачки (режим smooth): %d",
        ) % len(seams))
    else:
        print(_msg("seams:", "стыки:"))
        for s in seams:
            extra = ""
            if s.get("shifted"):
                extra = _msg(
                    "  (shifted match point: frame %s / %s)",
                    "  (точка склейки со сдвигом: кадр %s / %s)",
                ) % (s["a_index"], s["b_index"])
            print(_msg(
                "  %s -> %s : PSNR %s dB  %s  (%s)%s",
                "  %s -> %s : PSNR %s дБ  %s  (%s)%s",
            ) % (s["from"], s["to"], s["psnr_db"],
                 _msg("match", "совпадают") if s["matched"] else _msg("differ", "различаются"),
                 s["action"], extra))
    if plan_err is not None:
        print(_msg("auto plan: %s" % plan_err, "план режима auto: %s" % plan_err))
    elif seams:
        print_plan(seams)
        if risk_rep and risk_rep.get("has_risks"):
            print_seam_risks(risk_rep)
    elif len(infos) == 1:
        print(_msg("  no sharp internal jumps detected (clip looks smooth).",
                   "  резких внутренних скачков не найдено (ролик уже плавный)."))
    return report


def join(args):
    check_ffmpeg_tools()
    here = os.path.dirname(os.path.abspath(__file__))
    lang = getattr(args, "lang_resolved", "en")
    if _is_audio_output_path(getattr(args, "out", None)) and not getattr(args, "audio_only", False):
        args.audio_only = True
        args._audio_only_auto = True
    audio_only = bool(getattr(args, "audio_only", False))
    paths = collect_clips(args.input_dir, args.input, args.pattern, allow_audio=audio_only)
    # результат не должен попасть во входные ролики: иначе при следующем прогоне
    # он соберётся в цепочку сам (и поставит лишний стык)
    if getattr(args, "out", None):
        try:
            out_abs = os.path.abspath(args.out)
            paths = [p for p in paths if os.path.abspath(p) != out_abs]
        except Exception:
            pass
    if not args.input and not getattr(args, "pattern", None) and len(paths) >= 2:
        scan = detect_filename_order_issues(paths)
        if scan["ambiguous"]:
            paths = resolve_ambiguous_clip_order(
                paths, scan, args.input_dir, lang=lang,
            )
    infos = []
    for p in paths:
        info = ffprobe(p)
        if info.get("has_video"):
            info["frames"] = count_frames(p)
            if info.get("fps"):
                info["duration"] = info["frames"] / info["fps"]
        else:
            info["frames"] = 0
        infos.append(info)
    if not infos:
        raise SystemExit(_msg("no clips to join", "нечего собирать"))

    any_video = any(i.get("has_video") for i in infos)
    if not any_video and not audio_only:
        audio_only = True
        args.audio_only = True
        args._audio_only_auto = True

    is_manual_req = (
        getattr(args, "mode", "auto") == "manual"
        or bool(getattr(args, "manual", False))
        or bool(getattr(args, "interactive", False))
    )
    is_dialog = not bool(getattr(args, "auto", False)) and (
        bool(getattr(args, "dialog", False))
        or (
            sys.stdin.isatty()
            and not bool(getattr(args, "overwrite", False))
            and not is_manual_req
        )
    )
    if is_dialog:
        _maybe_print_clip_overview(infos, args, lang=lang)
    if is_dialog and not getattr(args, "out", None) and not getattr(args, "out_dir", None):
        chosen_o, _ = _prompt_output_path_or_dir(None, lang=lang, is_dir=False)
        if chosen_o:
            args.out = chosen_o
    if _is_audio_output_path(getattr(args, "out", None)) and not audio_only:
        audio_only = True
        args.audio_only = True
        args._audio_only_auto = True
    args.out = resolve_single_output_path(
        paths, args, default_name=("joined_audio.m4a" if audio_only else "joined.mp4")
    )
    if _is_audio_output_path(args.out) and not audio_only:
        audio_only = True
        args.audio_only = True
        args._audio_only_auto = True
    confirm_overwrite(args.out, overwrite=getattr(args, "overwrite", False))

    if audio_only:
        why_tag = _msg("by output extension", "по расширению вывода") if getattr(args, "_audio_only_auto", False) else "--audio-only"
        print(_msg(
            "Audio-only mode (%s -> %s): calculating timeline & seams, skipping video rendering.",
            "Режим только аудио (%s -> %s): расчёт таймлайна и стыков без рендера видео.",
        ) % (why_tag, os.path.basename(args.out)))

    if any_video:
        width, height, fps = prompt_target_format(
            infos, args, here, lang=lang,
            force_dialog=is_dialog,
            force_auto=bool(getattr(args, "auto", False)),
        )
        if is_dialog:
            prompt_join_seam_dialog(args, here, lang=lang)
            prompt_join_audio_dialog(
                args, lang=lang, has_morph=(getattr(args, "seam_vfi", "none") != "none"),
            )
    else:
        width, height, fps = 0, 0, 100.0
        if is_dialog:
            prompt_join_audio_dialog(args, lang=lang, has_morph=False)

    upscale_mode = getattr(args, "upscale", "cpu")
    if upscale_mode == "seedvr2":
        any_needs_upscale = any(
            (i.get("width") or width) < width or (i.get("height") or height) < height
            for i in infos
        )
    elif upscale_mode == "cpu_cas":
        any_needs_upscale = any(
            (i.get("width") or width, i.get("height") or height) != (width, height)
            for i in infos
        )
    else:
        any_needs_upscale = False
    single_smooth = (len(infos) == 1 and bool(getattr(args, "_single_smooth", False)))
    any_needs_interp = any((i.get("fps") or fps) < fps - 0.01 for i in infos)
    if not audio_only:
        ensure_comfy_ready_or_prompt_cpu(
            args,
            needs_upscale=any_needs_upscale,
            has_seams=(len(infos) >= 2 or single_smooth),
            needs_interp=any_needs_interp,
        )
    upscale_mode = getattr(args, "upscale", "cpu")
    crop_anchor = getattr(args, "crop_anchor", "center")
    sizes = sorted(set((i.get("width"), i.get("height")) for i in infos))
    if len(sizes) > 1:
        if args.fit == "pad":
            fit_desc = _msg(" with padding (--fit stretch / crop / blur / outpaint avoid bars)",
                            " с чёрными полями (--fit stretch / crop / blur / outpaint без полос)")
        elif args.fit == "crop":
            fit_desc = _msg(" (crop %s)" % crop_anchor, " (обрезка: %s)" % crop_anchor)
        elif args.fit == "blur":
            fit_desc = _msg(" (blurred background)", " (размытый фон)")
        elif args.fit == "stretch":
            fit_desc = _msg(" (stretch Lanczos CPU)", " (растяжение Lanczos CPU)")
        else:
            fit_desc = _msg(" (ProPainterOutpaint AI edges)", " (ProPainterOutpaint: дорисовка краёв)")
        up_tag = ""
        if any_needs_upscale and upscale_mode != "cpu":
            up_tag = _msg(" | upscale: %s" % upscale_mode, " | апскейл: %s" % upscale_mode)
        print(_msg(
            "warning: clip resolutions differ (%s) -> scaling to %dx%d%s%s",
            "внимание: разрешения роликов различаются (%s) -> берётся %dx%d, остальные масштабируются%s%s",
        ) % (", ".join("%dx%d" % s for s in sizes), width, height, fit_desc, up_tag))
    down_mode = getattr(args, "fps_down", "drop") or "drop"
    src_fps_list = [i.get("fps") or 0.0 for i in infos]
    any_fps_up = any(0 < f < fps - 0.01 for f in src_fps_list)
    any_fps_down = any(f > fps + 0.01 for f in src_fps_list)
    if len(set(round(f, 3) for f in src_fps_list if f > 0)) > 1:
        print(_msg(
            "warning: clip FPS values differ (%s) -> target %.3f fps",
            "внимание: fps роликов различаются (%s) -> целевой %.3f fps",
        ) % (", ".join("%.3f" % f for f in src_fps_list), fps))
        if any_fps_up:
            if args.interp == "dup":
                print(_msg(
                    "  lower-FPS clips will duplicate frames (stutter).",
                    "  ролики с меньшим fps будут с дублированием кадров (картинка \"залипает\").",
                ))
                print(_msg(
                    "  options: --interp rife | --interp minterpolate | --fps-pick lowest | --fps 30",
                    "  как исправить: --interp rife (ComfyUI), --interp minterpolate (CPU), "
                    "--fps-pick lowest, --fps 30",
                ))
            else:
                print(_msg("  FPS upsampling method: %s", "  способ повышения fps: %s") % args.interp)
        if any_fps_down:
            print(_msg("  FPS downsampling method: %s", "  способ понижения fps: %s") % down_mode)
        for info in infos:
            src_fps = info.get("fps") or 0.0
            if src_fps > 0 and src_fps < fps - 0.01:
                ratio = fps / src_fps
                if abs(ratio - round(ratio)) > 1e-3:
                    print(_msg(
                        "  warning: %s: %.3f -> %.3f fps is a non-integer ratio (%.3f); boundary frame alignment may shift.",
                        "  внимание: %s: %.3f -> %.3f fps - отношение нецелое (%.3f), общий кадр стыка может сдвинуться.",
                    ) % (info["name"], src_fps, fps, ratio))

    tmp = tempfile.mkdtemp(prefix="joinclips_")
    report = {"target": {"width": width, "height": height, "fps": fps, "fit": args.fit,
                         "crop_anchor": crop_anchor, "max_stretch": getattr(args, "max_stretch", None),
                         "upscale": upscale_mode, "rcas": str(getattr(args, "rcas", "auto")),
                         "interp": args.interp, "fps_down": down_mode, "mode": args.mode},
              "seam_mode": args.seam_mode, "seam_length": getattr(args, "seam_length", "medium"),
              "vfi_backend": args.seam_vfi, "clips": [], "seams": []}
    cache_dir = resolve_cache_dir(args)
    try:
        if audio_only:
            report["audio_only"] = True
            report["audio_only_auto"] = bool(getattr(args, "_audio_only_auto", False))
        # --- нормализация (в т.ч. приведение fps)
        norm, auds, frames, clip_src_meta = [], [], [], []
        for i, info in enumerate(infos):
            src_fps = info.get("fps") or fps
            if audio_only:
                duration = info.get("duration") or 0.0
                src_range = None
                if info.get("has_video") and not args.no_trim_black and src_fps > 0:
                    s0, e0 = black_trim_range(info["path"], info.get("width") or width,
                                              info.get("height") or height, args.black_thresh,
                                              frames=info.get("frames"))
                    if (s0, e0) != (0, info["frames"]):
                        src_range = (s0, e0)
                        duration = (e0 - s0) / src_fps
                        print(_msg(
                            "  %s: black padding - trimmed %d frames at start, %d at end",
                            "  %s: чёрный padding - обрезано %d кадров в начале и %d в конце",
                        ) % (info["name"], s0, info["frames"] - e0))
                expected = max(1, int(round(duration * fps))) if duration > 0 else max(1, info.get("frames") or 1)
                na = os.path.join(tmp, "aud_%02d.wav" % i)
                if not info.get("has_audio"):
                    print(_msg(
                        "  %s: no audio stream - inserting silence",
                        "  %s: звуковой дорожки нет - на этом месте будет тишина",
                    ) % info["name"])
                if src_range:
                    na_full = os.path.join(tmp, "audfull_%02d.wav" % i)
                    extract_audio(info["path"], na_full, info.get("duration"))
                    trim_audio(na_full, na, src_range[0] / src_fps, duration)
                else:
                    extract_audio(info["path"], na, duration if duration > 0 else info.get("duration"))
                norm.append(info["path"])
                auds.append(na)
                frames.append(expected)
                clip_src_meta.append((src_fps, src_range, info.get("frames") or expected))
                report["clips"].append({"name": info["name"], "src_frames": info["frames"],
                                        "norm_frames": expected, "fps": fps,
                                        "src_size": [info.get("width"), info.get("height")],
                                        "src_fps": info.get("fps"), "has_audio": info["has_audio"],
                                        "black_trim": list(src_range) if src_range else None,
                                        "fit": "skipped_audio_only", "upscale": None,
                                        "fps_conv": {"src_fps": src_fps, "target_fps": fps,
                                                     "method": "audio_only", "expected_frames": expected}})
                continue
            duration = info.get("duration") or 0.0
            src_range = None
            if not args.no_trim_black and src_fps > 0:
                s0, e0 = black_trim_range(info["path"], info.get("width") or width,
                                          info.get("height") or height, args.black_thresh,
                                          frames=info.get("frames"))
                if (s0, e0) != (0, info["frames"]):
                    src_range = (s0, e0)
                    duration = (e0 - s0) / src_fps
                    print(_msg(
                        "  %s: black padding - trimmed %d frames at start, %d at end",
                        "  %s: чёрный padding - обрезано %d кадров в начале и %d в конце",
                    ) % (info["name"], s0, info["frames"] - e0))
            expected = max(1, int(round(duration * fps))) if duration > 0 else None
            src_for_norm = info["path"]
            eff_src_range = src_range
            eff_src_w = info.get("width") or width
            eff_src_h = info.get("height") or height
            fit_stats = _clip_fit_stats(eff_src_w, eff_src_h, width, height)
            clip_fit_resolved = resolve_clip_fit(
                args.fit, fit_stats, max_stretch=getattr(args, "max_stretch", None)
            )
            if args.fit == "stretch" and clip_fit_resolved != "stretch":
                print(_msg(
                    "  %s: stretch %.1f%% exceeds --max-stretch %.1f%% -> using --fit %s",
                    "  %s: растяжение %.1f%% превышает --max-stretch %.1f%% -> режим %s",
                ) % (info["name"], fit_stats["stretch_pct"], float(args.max_stretch), clip_fit_resolved))

            needs_clip_upscale = (
                (upscale_mode == "seedvr2" and (eff_src_w < width or eff_src_h < height))
                or (upscale_mode == "cpu_cas" and (eff_src_w, eff_src_h) != (width, height))
            )
            needs_outpaint = (clip_fit_resolved == "outpaint" and fit_stats["pad_gap"] >= 2)
            off_wf = os.path.join(here, "propainter_outpaint_offload_api.json")
            wf_outpaint = getattr(args, "outpaint_workflow", None) or (
                off_wf if os.path.exists(off_wf) else os.path.join(here, "fit_outpaint_api.json")
            )
            wf_upscale = getattr(args, "upscale_workflow", None) or os.path.join(
                here, "seedvr2_upscale_offload_api.json"
            )
            clip_upscale_info = None
            fps_dropped_pre = False
            work_fps = src_fps

            if (needs_clip_upscale or needs_outpaint) and src_fps > fps + 0.01:
                pre_fps_clip = os.path.join(tmp, "prefps_%02d.mp4" % i)
                pre_down_filter = down_mode if down_mode in ("optical", "blend") else "dup"
                pre_src = src_for_norm
                if pre_down_filter == "optical":
                    if eff_src_range:
                        pre_src = os.path.join(tmp, "premitrim_%02d.mp4" % i)
                        trim_video(src_for_norm, pre_src, eff_src_range[0], eff_src_range[1] - eff_src_range[0], src_fps)
                        eff_src_range = None
                    pre_src = pad_tail(pre_src, os.path.join(tmp, "premipad_%02d.mp4" % i), src_fps)
                normalize_clip(pre_src, pre_fps_clip, eff_src_w, eff_src_h, fps, "pad",
                               frames=expected, interp=pre_down_filter, src_fps=src_fps,
                               src_range=eff_src_range, crop_anchor="center")
                if expected:
                    pre_fps_clip = ensure_frames(pre_fps_clip, expected, fps)
                pre_fps_clip = keep_last_frame(pre_fps_clip, info["path"], tmp, i,
                                               eff_src_w, eff_src_h, fps, fit="pad")
                src_for_norm = pre_fps_clip
                eff_src_range = None
                work_fps = fps
                fps_dropped_pre = True

            if needs_clip_upscale:
                rcas_val = resolve_rcas_strength(
                    getattr(args, "rcas", "auto"), src_for_norm,
                    eff_src_w, eff_src_h, width, height,
                    backend=upscale_mode, src_range=eff_src_range,
                )
                src_for_norm, up_w, up_h = run_upscale_clip(
                    args.comfy_url, upscale_mode, wf_upscale, args.comfy_input,
                    src_for_norm, width, height, eff_src_w, eff_src_h, work_fps, tmp,
                    fit=clip_fit_resolved, crop_anchor=crop_anchor, rcas_strength=rcas_val,
                    src_range=eff_src_range, keep_temp=getattr(args, "keep_temp", False),
                    cache_dir=cache_dir,
                )
                clip_upscale_info = {
                    "backend": upscale_mode,
                    "rcas": rcas_val,
                    "from": [eff_src_w, eff_src_h],
                    "to": [up_w, up_h],
                }
                eff_src_w, eff_src_h = up_w, up_h
                eff_src_range = None
                fit_stats = _clip_fit_stats(eff_src_w, eff_src_h, width, height)
                needs_outpaint = (clip_fit_resolved == "outpaint" and fit_stats["pad_gap"] >= 2)

            if needs_outpaint:
                src_for_norm = run_propainter_outpaint(
                    args.comfy_url, wf_outpaint, args.comfy_input, src_for_norm,
                    width, height, eff_src_w, eff_src_h, work_fps, tmp,
                    src_range=eff_src_range, keep_temp=getattr(args, "keep_temp", False), cache_dir=cache_dir,
                )
                eff_src_range = None

            clip_fit = "pad" if clip_fit_resolved == "outpaint" else clip_fit_resolved
            single_smooth_seams = None
            single_smooth_audio = None
            single_smooth_ready = None
            if single_smooth:
                report["smooth"] = True
                sm_nv = os.path.join(tmp, "sm_pre_%02d.mp4" % i)
                sm_exp = max(1, int(round(duration * work_fps))) if duration > 0 else None
                normalize_clip(
                    src_for_norm, sm_nv, width, height, work_fps, clip_fit,
                    frames=sm_exp, interp="dup", src_fps=work_fps,
                    src_range=eff_src_range, crop_anchor=crop_anchor,
                )
                if sm_exp:
                    sm_nv = ensure_frames(sm_nv, sm_exp, work_fps)
                eff_src_range = None
                sm_na = os.path.join(tmp, "sm_aud_%02d.wav" % i)
                if not info.get("has_audio"):
                    print(_msg(
                        "  %s: no audio stream - inserting silence",
                        "  %s: звуковой дорожки нет - на этом месте будет тишина",
                    ) % info["name"])
                if src_range:
                    sm_na_full = os.path.join(tmp, "sm_audfull_%02d.wav" % i)
                    extract_audio(info["path"], sm_na_full, info.get("duration"))
                    trim_audio(sm_na_full, sm_na, src_range[0] / src_fps, duration)
                else:
                    extract_audio(info["path"], sm_na, info.get("duration"))
                sm_nf = count_frames(sm_nv)
                sm_seams = detect_internal_seams(
                    sm_nv, sm_nf, work_fps, target_size=(width, height), fit=clip_fit,
                    clip_name=info["name"], min_gap=getattr(args, "min_gap", None),
                    crop_anchor=crop_anchor,
                )
                print(_msg(
                    "smooth scan (%s, %d frames, %.3f fps): detected %d internal jump(s)",
                    "анализ ролика (%s, %d кадров, %.3f fps): найдено внутренних скачков: %d",
                ) % (info["name"], sm_nf, work_fps, len(sm_seams)))
                single_smooth_seams = sm_seams
                if sm_seams:
                    bounds = [0] + [s["frame"] + 1 for s in sm_seams] + [sm_nf]
                    sub_v, sub_a, sub_f = [], [], []
                    for sidx in range(len(bounds) - 1):
                        s_i, e_i = bounds[sidx], bounds[sidx + 1]
                        cnt = max(1, e_i - s_i)
                        sv = os.path.join(tmp, "sm_sub_%03d.mp4" % sidx)
                        sa = os.path.join(tmp, "sm_sub_%03d.wav" % sidx)
                        trim_video(sm_nv, sv, s_i, cnt, work_fps)
                        trim_audio(sm_na, sa, s_i / float(work_fps), cnt / float(work_fps))
                        sub_v.append(sv)
                        sub_a.append(sa)
                        sub_f.append(cnt)
                    sm_rep_out = os.path.join(tmp, "sm_repaired.mp4")
                    _assemble_segments_and_audio(
                        sub_v, sub_a, sub_f, sm_seams, args, work_fps, width, height,
                        tmp, here, report, out_override=sm_rep_out,
                    )
                    if work_fps < fps - 0.01:
                        sm_rep_info = ffprobe(sm_rep_out)
                        sm_rep_nf = count_frames(sm_rep_out)
                        expected = max(1, int(round((sm_rep_nf / float(work_fps)) * fps)))
                        single_smooth_audio = os.path.join(tmp, "sm_repaired_aud.wav")
                        extract_audio(sm_rep_out, single_smooth_audio, sm_rep_info.get("duration"))
                        src_for_norm = sm_rep_out
                        eff_src_w, eff_src_h = width, height
                    else:
                        single_smooth_ready = sm_rep_out
                else:
                    print(_msg(
                        "  no sharp jumps detected — continuing without seam rebuild.",
                        "  резких скачков не обнаружено — продолжаем без пересборки стыков.",
                    ))
                    src_for_norm = sm_nv
                    single_smooth_audio = sm_na
                    eff_src_w, eff_src_h = width, height
            interp_filter = "dup"
            if single_smooth_ready:
                method = down_mode if (src_fps > fps + 0.01 or fps_dropped_pre) else "keep"
            elif work_fps < fps - 0.01:
                if args.interp in ("rife", "film"):
                    if (needs_clip_upscale and upscale_mode == "seedvr2") or needs_outpaint:
                        comfy_free_memory(args.comfy_url)
                    mult = max(2, int(math.ceil(fps / work_fps - 1e-6)))
                    wf_fps = args.fps_workflow or os.path.join(
                        here, "film_fps_api.json" if args.interp == "film" else "rife_fps_api.json"
                    )
                    chunk_frames = (
                        args.rife_chunk
                        if (args.interp != "film" or getattr(args, "_rife_chunk_explicit", False))
                        else min(args.rife_chunk, 32)
                    )
                    if eff_src_range:
                        trimmed_in = os.path.join(tmp, "vfi_trim_%02d.mp4" % i)
                        trim_video(src_for_norm, trimmed_in, eff_src_range[0], eff_src_range[1] - eff_src_range[0], work_fps)
                        src_for_norm = trimmed_in
                        eff_src_range = None
                    src_for_norm = run_rife_interpolation(
                        args.comfy_url, wf_fps, args.comfy_input,
                        src_for_norm, work_fps, mult, chunk_frames, tmp,
                        keep_temp=getattr(args, "keep_temp", False),
                        backend=args.interp, cache_dir=cache_dir)
                    method = "%s x%d" % (args.interp, mult)
                elif args.interp == "minterpolate":
                    method = "minterpolate"
                    interp_filter = "minterpolate"
                else:
                    method = "dup"
            elif work_fps > fps + 0.01:
                method = down_mode
                interp_filter = down_mode if down_mode in ("optical", "blend") else "dup"
            elif src_fps > fps + 0.01 or fps_dropped_pre:
                method = down_mode
            else:
                method = "keep"
            if single_smooth_ready:
                nv = single_smooth_ready
                na = os.path.join(tmp, "aud_%02d.wav" % i)
                extract_audio(single_smooth_ready, na, None)
            else:
                nv = os.path.join(tmp, "norm_%02d.mp4" % i)
                mi_cache_name = None
                mi_hit = False
                if interp_filter in ("minterpolate", "optical", "blend") and cache_dir:
                    mi_key = json.dumps({
                        "v": 2,
                        "filter": interp_filter,
                        "src": _sha256_file(src_for_norm),
                        "src_range": list(eff_src_range) if eff_src_range else None,
                        "w": width, "h": height,
                        "fps": round(float(fps), 4),
                        "fit": clip_fit,
                        "anchor": crop_anchor,
                        "expected": expected,
                    }, sort_keys=True).encode("utf-8")
                    mi_cache_name = "norm_mi_%s.mp4" % hashlib.sha256(mi_key).hexdigest()[:24]
                    if _cache_fetch(cache_dir, mi_cache_name, nv):
                        print(_msg("  cache hit (%s): %s" % (interp_filter, mi_cache_name),
                                   "  кэш (%s): %s" % (interp_filter, mi_cache_name)))
                        mi_hit = True
                if not mi_hit:
                    if interp_filter in ("minterpolate", "optical"):
                        pad_src = src_for_norm
                        if eff_src_range:
                            pad_src = os.path.join(tmp, "mitrim_%02d.mp4" % i)
                            trim_video(src_for_norm, pad_src, eff_src_range[0], eff_src_range[1] - eff_src_range[0], work_fps)
                            eff_src_range = None
                        src_for_norm = pad_tail(pad_src,
                                                os.path.join(tmp, "mipad_%02d.mp4" % i), work_fps)
                    normalize_clip(src_for_norm, nv, width, height, fps, clip_fit,
                                   frames=expected, interp=interp_filter, src_fps=work_fps,
                                   src_range=eff_src_range, crop_anchor=crop_anchor)
                    if expected:
                        nv = ensure_frames(nv, expected, fps)
                    if mi_cache_name:
                        _cache_store(cache_dir, mi_cache_name, nv)
                if src_fps > fps + 0.01 and not fps_dropped_pre and not (clip_fit_resolved == "outpaint" and fit_stats["pad_gap"] >= 2) and not needs_clip_upscale and len(infos) >= 2:
                    # понижение fps могло выбросить кадр стыка - возвращаем его на место
                    nv = keep_last_frame(nv, info["path"], tmp, i, width, height, fps,
                                         fit=clip_fit, crop_anchor=crop_anchor)
                na = os.path.join(tmp, "aud_%02d.wav" % i)
                if single_smooth_audio and os.path.exists(single_smooth_audio):
                    shutil.copyfile(single_smooth_audio, na)
                else:
                    if not info.get("has_audio"):
                        print(_msg(
                            "  %s: no audio stream - inserting silence",
                            "  %s: звуковой дорожки нет - на этом месте будет тишина",
                        ) % info["name"])
                    if src_range:
                        na_full = os.path.join(tmp, "audfull_%02d.wav" % i)
                        extract_audio(info["path"], na_full, info.get("duration"))
                        trim_audio(na_full, na, src_range[0] / src_fps, duration)
                    else:
                        extract_audio(info["path"], na, info.get("duration"))
            nf = count_frames(nv)
            norm.append(nv)
            auds.append(na)
            frames.append(nf)
            report["clips"].append({"name": info["name"], "src_frames": info["frames"],
                                    "norm_frames": nf, "fps": fps,
                                    "src_size": [info.get("width"), info.get("height")],
                                    "src_fps": info.get("fps"), "has_audio": info["has_audio"],
                                    "black_trim": list(src_range) if src_range else None,
                                    "fit": clip_fit_resolved,
                                    "upscale": clip_upscale_info,
                                    "fps_conv": {"src_fps": src_fps, "target_fps": fps,
                                                 "method": method, "expected_frames": expected}})

        # --- параметры зоны стыка (интерполятор через ComfyUI)
        seam_multiplier = None
        zone_frames = args.rife_k
        if args.seam_vfi != "none" and args.mode in ("auto", "manual"):
            report["vfi_backend"] = args.seam_vfi
        elif args.seam_vfi != "none":
            seam_multiplier = workflow_vfi_multiplier(args.workflow)
            if args.seam_multiplier is not None:
                seam_multiplier = args.seam_multiplier
            if not seam_multiplier:
                raise SystemExit(_msg(
                    "VFI node not found in workflow %s" % args.workflow,
                    "в воркфлоу %s не найден интерполятор" % args.workflow,
                ))
            if args.seam_mode == "morph":
                zone_frames = seam_multiplier - 1
                if seam_multiplier < 2:
                    raise SystemExit(_msg(
                        "morph multiplier must be >= 2 (Z = M - 1 >= 1), set --seam-multiplier",
                        "в режиме морфа множитель должен быть >= 2 (вставка моста Z = M-1, минимум 1 кадр), задайте --seam-multiplier",
                    ))
            tool = "morph" if args.seam_mode == "morph" else "crossfade"
            report["seam_mode"] = args.seam_mode
            report["seam_tool"] = tool
            report["vfi_backend"] = args.seam_vfi
            report["zone_frames"] = zone_frames
            report["seam_multiplier"] = seam_multiplier
            print(_msg(
                "seam zone: tool %s, backend %s, length %d frames",
                "зона стыка: режим %s, интерполятор %s, длина %d кадров",
            ) % (tool, args.seam_vfi, zone_frames))

        # --- стыки: сравнение граничных кадров + поиск точки склейки
        seams = []
        norm_target = (width, height)
        for i in range(len(norm) - 1):
            if audio_only and not (infos[i].get("has_video") and infos[i + 1].get("has_video")):
                seams.append({"index": i, "from": infos[i]["name"], "to": infos[i + 1]["name"],
                              "psnr_db": None, "mae": None, "matched": False, "shifted": False,
                              "a_index": frames[i] - 1, "b_index": 0,
                              "ssim": None, "zncc": None, "dluma": None,
                              "shift_dx": 0, "shift_dy": 0, "intra_mae": None,
                              "intra_ssim": None, "jump_ratio": None, "ssim_drop": None,
                              "zone": 0, "action": "crossfade", "class": "different",
                              "pure_audio": True})
                continue
            if audio_only and clip_src_meta:
                src_fps_a, rng_a, nf_src_a = clip_src_meta[i]
                src_fps_b, rng_b, nf_src_b = clip_src_meta[i + 1]
                a0_src, a1_src = rng_a if rng_a else (0, nf_src_a)
                b0_src, b1_src = rng_b if rng_b else (0, nf_src_b)
                wa_src = max(1, min(args.seam_search, max(1, a1_src - a0_src)))
                wb_src = max(1, min(args.seam_search, max(1, b1_src - b0_src)))
                fit_m = getattr(args, "fit", "pad")
                anc_m = getattr(args, "crop_anchor", "center")
                res = seam_search(norm[i], max(a0_src, a1_src - wa_src), wa_src,
                                  norm[i + 1], b0_src, wb_src, args.match_db,
                                  target_size=norm_target, fit=fit_m, crop_anchor=anc_m)
                idx_a = res["a_index"] if res["matched"] else max(a0_src, a1_src - 1)
                idx_b = res["b_index"] if res["matched"] else b0_src
                met = seam_metrics(norm[i], idx_a, norm[i + 1], idx_b,
                                   target_size=norm_target, fit=fit_m, crop_anchor=anc_m)
                if res["matched"] and res["shifted"]:
                    a_trim_src = max(0, (a1_src - 1) - res["a_index"])
                    b_trim_src = max(0, res["b_index"] - b0_src)
                    mapped_a = max(0, frames[i] - 1 - int(round(a_trim_src * fps / max(src_fps_a, 1e-3))))
                    mapped_b = min(max(frames[i + 1] - 1, 0), int(round(b_trim_src * fps / max(src_fps_b, 1e-3))))
                else:
                    mapped_a = frames[i] - 1
                    mapped_b = 0
                a_rep_idx, b_rep_idx = mapped_a, mapped_b
            else:
                wa = max(1, min(args.seam_search, frames[i]))
                wb = max(1, min(args.seam_search, frames[i + 1]))
                res = seam_search(norm[i], frames[i] - wa, wa,
                                  norm[i + 1], 0, wb, args.match_db,
                                  target_size=norm_target, fit=clip_fit, crop_anchor=crop_anchor)
                # граничные кадры для метрик: если общий кадр найден со сдвигом -
                # берём именно его, иначе - последний кадр A и первый кадр B
                idx_a = res["a_index"] if res["matched"] else frames[i] - 1
                idx_b = res["b_index"] if res["matched"] else 0
                met = seam_metrics(norm[i], idx_a, norm[i + 1], idx_b,
                                   target_size=norm_target, fit=clip_fit, crop_anchor=crop_anchor)
                a_rep_idx, b_rep_idx = res["a_index"], res["b_index"]
            seams.append({"index": i, "from": infos[i]["name"],
                          "to": infos[i + 1]["name"],
                          "psnr_db": (float(res["psnr_db"]) if res["psnr_db"] is not None else None),
                          "mae": (float(res["mae"]) if res["mae"] is not None else None),
                          "matched": bool(res["matched"]), "shifted": bool(res["shifted"]),
                          "a_index": a_rep_idx, "b_index": b_rep_idx,
                          "ssim": met["ssim"], "zncc": met["zncc"],
                          "dluma": met["dluma"],
                          "shift_dx": met["shift_dx"], "shift_dy": met["shift_dy"],
                          "intra_mae": met["intra_mae"], "intra_ssim": met["intra_ssim"],
                          "jump_ratio": met["jump_ratio"], "ssim_drop": met["ssim_drop"],
                          "zone": 0,
                          "action": "drop_duplicate" if res["matched"] else "hard_cut"})
            seams[-1]["class"] = classify_seam(seams[-1], met)

        audio_cf = not getattr(args, "no_audio_crossfade", False)
        report["audio_crossfade"] = audio_cf
        if len(norm) == 1:
            ensure_parent_dir(args.out)
            final = os.path.abspath(args.out)
            if audio_only:
                report["estimated_video_frames"] = int(frames[0])
                report["estimated_video_duration"] = round(frames[0] / float(fps), 4) if fps else 0.0
                final = export_audio_only(auds[0], final)
            elif single_smooth and single_smooth_ready:
                shutil.copyfile(single_smooth_ready, final)
            else:
                final = mux(norm[0], auds[0], final)
            if single_smooth_seams is not None:
                report["seams"] = single_smooth_seams
        elif args.mode == "xfade" and not getattr(args, "interactive", False):
            xf_sil_mode = getattr(args, "audio_silence", "off") or "off"
            xf_br_rep = {}
            xf_durs = [ffprobe(a)["duration"] for a in auds] if audio_only else None
            tmpout = build_xfade(
                norm, auds, fps, args.xfade_ms, tmp,
                audio_crossfade=audio_cf,
                audio_mode=getattr(args, "audio_mode", "auto"),
                audio_fade_ms=getattr(args, "audio_fade_ms", None),
                audio_curve=getattr(args, "audio_curve", "qsin"),
                audio_silence=xf_sil_mode,
                bridge_report=xf_br_rep,
                audio_only=audio_only,
                durs_override=xf_durs,
            )
            ensure_parent_dir(args.out)
            final = os.path.abspath(args.out)
            if audio_only:
                est_xf_dur = max(0.0, sum(xf_durs or []) - (args.xfade_ms / 1000.0) * max(0, len(norm) - 1))
                report["estimated_video_frames"] = int(round(est_xf_dur * fps)) if any_video else 0
                report["estimated_video_duration"] = round(est_xf_dur, 4)
                final = export_audio_only(tmpout, final)
            else:
                shutil.copyfile(tmpout, final)
            report["audio"] = {
                "mode": getattr(args, "audio_mode", "auto") or "auto",
                "fade_ms": getattr(args, "audio_fade_ms", None),
                "curve": getattr(args, "audio_curve", "qsin") or "qsin",
                "audio_silence": xf_sil_mode,
            }
            for si, s in enumerate(seams):
                s["action"] = "crossfade"
                if si in xf_br_rep:
                    s["audio"] = "silence_bridge"
                    s["audio_detail"] = xf_br_rep[si]
                else:
                    s["audio"] = "crossfade" if audio_cf else "hard_cut"
            report["seams"] = seams
            report["note"] = _msg(
                "%d ms crossfade at each seam%s" % (args.xfade_ms, "" if audio_cf else " (audio crossfade off)"),
                "кросс-фейд %d мс на каждом стыке%s" % (args.xfade_ms, "" if audio_cf else " (audio crossfade выключен)"),
            )
        else:
            final = _assemble_segments_and_audio(
                norm, auds, frames, seams, args, fps, width, height, tmp, here, report,
                seam_multiplier=seam_multiplier, zone_frames=zone_frames,
                audio_only=audio_only,
            )
        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final) if out_info.get("has_video") else 0
        report["output"] = out_info
        rep_path = resolve_report_path(args.report, out_path=final)
        if rep_path:
            ensure_parent_dir(rep_path)
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
            print(_msg("report: %s" % rep_path, "отчёт: %s" % rep_path))
        print(_msg("done: %s" % final, "готово: %s" % final))
        if audio_only:
            est_f = report.get("estimated_video_frames", 0)
            est_note = (
                _msg(" (video timeline: %d frames @ %.3f fps)" % (est_f, fps),
                     " (видео-таймлайн: %d кадров @ %.3f fps)" % (est_f, fps))
                if any_video and est_f else ""
            )
            print(_msg(
                "  audio only: %s, %d Hz, %d ch, %.2f s%s",
                "  только аудио: %s, %d Гц, %d кан., %.2f с%s",
            ) % (out_info.get("audio_codec") or "audio", out_info.get("sample_rate") or AUDIO_RATE,
                 out_info.get("channels") or 2, out_info.get("duration", 0), est_note))
        else:
            print(_msg(
                "  %sx%s, %.3f fps, %d frames, %.2f s",
                "  %sx%s, %.3f fps, %d кадров, %.2f с",
            ) % (out_info.get("width"), out_info.get("height"), out_info.get("fps", 0),
                 out_info["frames"], out_info.get("duration", 0)))
        for c in report["clips"]:
            fc = c.get("fps_conv") or {}
            if fc.get("method") not in (None, "keep"):
                print(_msg(
                    "  %s: %.3f -> %.3f fps  (%s, %d frames)",
                    "  %s: %.3f -> %.3f fps  (%s, %d кадров)",
                ) % (c["name"], fc.get("src_fps", 0), fc.get("target_fps", 0),
                     fc.get("method"), c.get("norm_frames", 0)))
        for s in report["seams"]:
            print(_msg(
                "  seam %s -> %s: %s (PSNR %s)",
                "  стык %s -> %s: %s (PSNR %s)",
            ) % (s["from"], s["to"], s["action"], s["psnr_db"]))
        return final
    finally:
        if not args.keep_temp:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(_msg("temp directory: %s" % tmp, "временные файлы: %s" % tmp))


def _smooth_one_clip(src_path, out_path, args, here, report_out_path=None):
    """Выполняет smooth для одного ролика с сохранением его исходного разрешения и FPS."""
    confirm_overwrite(out_path, overwrite=getattr(args, "overwrite", False))
    info = ffprobe(src_path)
    info["frames"] = count_frames(src_path)
    if info.get("fps"):
        info["duration"] = info["frames"] / info["fps"]

    width = int(info.get("width") or 1280)
    height = int(info.get("height") or 720)
    fps = float(info.get("fps") or 24.0)

    tmp = tempfile.mkdtemp(prefix="smoothclip_")
    report = {
        "smooth": True,
        "target": {"width": width, "height": height, "fps": fps, "mode": args.mode},
        "seam_mode": args.seam_mode,
        "vfi_backend": args.seam_vfi,
        "clips": [],
        "seams": [],
    }
    try:
        src_fps = info.get("fps") or fps
        duration = info.get("duration") or 0.0
        src_range = None
        if not args.no_trim_black and src_fps > 0:
            s0, e0 = black_trim_range(info["path"], width, height, args.black_thresh,
                                      frames=info.get("frames"))
            if (s0, e0) != (0, info["frames"]):
                src_range = (s0, e0)
                duration = (e0 - s0) / src_fps
                print(_msg(
                    "  %s: black padding - trimmed %d frames at start, %d at end",
                    "  %s: чёрный padding - обрезано %d кадров в начале и %d в конце",
                ) % (info["name"], s0, info["frames"] - e0))

        expected = max(1, int(round(duration * fps))) if duration > 0 else None
        nv = os.path.join(tmp, "norm_full.mp4")
        normalize_clip(info["path"], nv, width, height, fps, "pad",
                       frames=expected, interp="dup", src_fps=src_fps, src_range=src_range,
                       crop_anchor="center")
        if expected:
            nv = ensure_frames(nv, expected, fps)
        na = os.path.join(tmp, "aud_full.wav")
        if not info.get("has_audio"):
            print(_msg(
                "  %s: no audio stream - inserting silence",
                "  %s: звуковой дорожки нет - на этом месте будет тишина",
            ) % info["name"])
        if src_range:
            na_full = os.path.join(tmp, "aud_raw.wav")
            extract_audio(info["path"], na_full, info.get("duration"))
            trim_audio(na_full, na, src_range[0] / src_fps, duration)
        else:
            extract_audio(info["path"], na, info.get("duration"))

        nf = count_frames(nv)
        report["clips"].append({
            "name": info["name"], "src_frames": info["frames"], "norm_frames": nf,
            "fps": fps, "src_size": [width, height],
            "src_fps": info.get("fps"), "has_audio": info["has_audio"],
            "black_trim": list(src_range) if src_range else None,
        })

        seams = detect_internal_seams(
            nv, nf, fps, target_size=(width, height), fit="pad",
            clip_name=info["name"], min_gap=getattr(args, "min_gap", None),
            crop_anchor="center",
        )
        print(_msg(
            "smooth scan (%s, %d frames, %.3f fps): detected %d internal jump(s)",
            "анализ ролика (%s, %d кадров, %.3f fps): найдено внутренних скачков: %d",
        ) % (info["name"], nf, fps, len(seams)))

        if not seams:
            report["audio_crossfade"] = not getattr(args, "no_audio_crossfade", False)
            ensure_parent_dir(out_path)
            final = mux(nv, na, os.path.abspath(out_path))
            print(_msg(
                "  no sharp jumps detected — output matches original clip.",
                "  резких скачков не обнаружено — сохранён исходный ролик без пересборки стыков.",
            ))
        else:
            bounds = [0] + [s["frame"] + 1 for s in seams] + [nf]
            sub_v, sub_a, sub_f = [], [], []
            for idx in range(len(bounds) - 1):
                s_idx, e_idx = bounds[idx], bounds[idx + 1]
                cnt = max(1, e_idx - s_idx)
                sv = os.path.join(tmp, "sub_%03d.mp4" % idx)
                sa = os.path.join(tmp, "sub_%03d.wav" % idx)
                trim_video(nv, sv, s_idx, cnt, fps)
                trim_audio(na, sa, s_idx / float(fps), cnt / float(fps))
                sub_v.append(sv)
                sub_a.append(sa)
                sub_f.append(cnt)
            final = _assemble_segments_and_audio(
                sub_v, sub_a, sub_f, seams, args, fps, width, height, tmp, here, report,
                out_override=os.path.abspath(out_path),
            )

        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final)
        report["output"] = out_info
        if report_out_path:
            ensure_parent_dir(report_out_path)
            with open(report_out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
            print(_msg("report: %s" % report_out_path, "отчёт: %s" % report_out_path))
        print(_msg("done: %s" % final, "готово: %s" % final))
        print(_msg(
            "  %sx%s, %.3f fps, %d frames, %.2f s",
            "  %sx%s, %.3f fps, %d кадров, %.2f с",
        ) % (out_info.get("width"), out_info.get("height"), out_info.get("fps", 0),
             out_info["frames"], out_info.get("duration", 0)))
        return final, report
    finally:
        if not getattr(args, "keep_temp", False):
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(_msg("temp directory: %s" % tmp, "временные файлы: %s" % tmp))


def smooth(args):
    """Сглаживает внутренние резкие скачки/склейки в 1 видеоролике или пакетно по папке (без склейки)."""
    check_ffmpeg_tools()
    here = os.path.dirname(os.path.abspath(__file__))
    lang = getattr(args, "lang_resolved", "en")
    if not args.input and args.input_dir == "clips" and not os.path.isdir("clips"):
        raise SystemExit(_msg(
            "smooth requires --input <video...> or an existing --input-dir",
            "для режима smooth укажите --input <видео...> или существующую папку --input-dir",
        ))
    paths = collect_clips(args.input_dir, [args.input] if isinstance(args.input, str) else args.input, args.pattern)

    is_manual_sm = (
        getattr(args, "mode", "auto") == "manual"
        or bool(getattr(args, "manual", False))
        or bool(getattr(args, "interactive", False))
    )
    is_dialog = not bool(getattr(args, "auto", False)) and (
        bool(getattr(args, "dialog", False))
        or (
            sys.stdin.isatty()
            and not bool(getattr(args, "overwrite", False))
            and not is_manual_sm
        )
    )
    if is_dialog:
        if len(paths) >= 2:
            try:
                _maybe_print_clip_overview([ffprobe(p) for p in paths], args, lang=lang)
            except Exception:
                pass
        prompt_smooth_dialog(args, here, lang=lang)
        if len(paths) == 1 and not getattr(args, "out", None) and not getattr(args, "out_dir", None):
            chosen_o, _ = _prompt_output_path_or_dir(None, lang=lang, is_dir=False)
            if chosen_o:
                args.out = chosen_o
        elif len(paths) >= 2 and not getattr(args, "out_dir", None):
            chosen_d, _ = _prompt_output_path_or_dir(None, lang=lang, is_dir=True)
            if chosen_d:
                args.out_dir = chosen_d

    ensure_comfy_ready_or_prompt_cpu(args, needs_upscale=False, has_seams=True, needs_interp=False)

    if len(paths) == 1:
        out_path = resolve_single_output_path(
            paths, args, default_name="smooth_" + os.path.basename(paths[0]),
        )
        args.out = out_path
        rep_path = resolve_report_path(args.report, out_path=out_path)
        final, _ = _smooth_one_clip(paths[0], out_path, args, here, report_out_path=rep_path)
        return final

    out_dir = resolve_batch_output_dir(paths, args)
    batch_results = []
    for idx, src_path in enumerate(paths, 1):
        bname = os.path.basename(src_path)
        if os.path.abspath(out_dir) == os.path.dirname(os.path.abspath(src_path)):
            bname = "smooth_" + bname
        dst = os.path.join(out_dir, bname)
        print(_msg(
            "[%d/%d] smooth: %s -> %s" % (idx, len(paths), os.path.basename(src_path), dst),
            "[%d/%d] smooth: %s -> %s" % (idx, len(paths), os.path.basename(src_path), dst),
        ))
        final, rep = _smooth_one_clip(src_path, dst, args, here, report_out_path=None)
        batch_results.append({"input": os.path.abspath(src_path), "output": final, "report": rep})

    rep_path = resolve_report_path(args.report, out_path=os.path.join(out_dir, "smooth_batch.mp4"))
    if rep_path:
        ensure_parent_dir(rep_path)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump({"smooth": True, "batch": True, "out_dir": out_dir, "items": batch_results},
                      f, ensure_ascii=False, indent=2, default=json_safe)
        print(_msg("batch report: %s" % rep_path, "пакетный отчёт: %s" % rep_path))
    return batch_results


def _upscale_target_for_clip(src_w, src_h, args):
    w_in = getattr(args, "width", None)
    h_in = getattr(args, "height", None)
    if w_in and h_in:
        return max(16, (int(w_in) // 2) * 2), max(16, (int(h_in) // 2) * 2)
    if w_in:
        tw = max(16, (int(w_in) // 2) * 2)
        th = max(16, int(round(src_h * (tw / float(max(1, src_w))) / 2.0)) * 2)
        return tw, th
    if h_in:
        th = max(16, (int(h_in) // 2) * 2)
        tw = max(16, int(round(src_w * (th / float(max(1, src_h))) / 2.0)) * 2)
        return tw, th
    return _default_upscale_size(src_w, src_h)


def _upscale_one_clip(info, out_path, args, here, cache_dir, report_out_path=None):
    """Масштабирует/меняет разрешение ОДНОГО ролика с сохранением его исходного FPS."""
    confirm_overwrite(out_path, overwrite=getattr(args, "overwrite", False))
    src_path = info["path"]
    src_w = info.get("width") or 720
    src_h = info.get("height") or 1280
    src_fps = float(info.get("fps") or 24.0)
    fps = src_fps
    width, height = _upscale_target_for_clip(src_w, src_h, args)
    upscale_mode = getattr(args, "upscale", "seedvr2")
    if upscale_mode == "seedvr2" and src_w >= width and src_h >= height:
        upscale_mode = "cpu"
    crop_anchor = getattr(args, "crop_anchor", "center")

    if (src_w, src_h) == (width, height):
        ensure_parent_dir(out_path)
        final = os.path.abspath(out_path)
        if os.path.abspath(src_path) != final:
            shutil.copyfile(src_path, final)
        print(_msg(
            "upscale %s: already %dx%d — copied without re-encoding" % (info["name"], width, height),
            "апскейл %s: уже %dx%d — скопирован без перекодирования" % (info["name"], width, height),
        ))
        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final)
        report = {
            "upscale": True, "skipped": True,
            "source": {"name": info["name"], "width": src_w, "height": src_h, "fps": src_fps, "frames": info["frames"]},
            "target": {"width": width, "height": height, "fps": fps, "fit": args.fit, "upscale": upscale_mode, "rcas": 0.0},
            "output": out_info,
        }
        if report_out_path:
            ensure_parent_dir(report_out_path)
            with open(report_out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
        return final, report

    fit_stats = _clip_fit_stats(src_w, src_h, width, height)
    eff_fit = resolve_clip_fit(args.fit, fit_stats, max_stretch=getattr(args, "max_stretch", None))
    if eff_fit == "outpaint" and fit_stats["pad_gap"] < 2:
        eff_fit = "pad"

    wf_upscale = getattr(args, "upscale_workflow", None) or os.path.join(
        here, "seedvr2_upscale_offload_api.json"
    )
    tmp = tempfile.mkdtemp(prefix="upscaleclip_")
    try:
        src_range = None
        duration = info.get("duration") or 0.0
        if not args.no_trim_black and src_fps > 0:
            s0, e0 = black_trim_range(src_path, src_w, src_h, args.black_thresh, frames=info.get("frames"))
            if (s0, e0) != (0, info["frames"]):
                src_range = (s0, e0)
                duration = (e0 - s0) / src_fps
                print(_msg(
                    "  %s: black padding - trimmed %d frames at start, %d at end",
                    "  %s: чёрный padding - обрезано %d кадров в начале и %d в конце",
                ) % (info["name"], s0, info["frames"] - e0))

        rcas_val = resolve_rcas_strength(
            getattr(args, "rcas", "auto"), src_path,
            src_w, src_h, width, height,
            backend=upscale_mode, src_range=src_range,
        )
        print(_msg(
            "upscale %s: %dx%d -> %dx%d (keep %.3f fps) | mode=%s | rcas=%.2f | fit=%s",
            "апскейл %s: %dx%d -> %dx%d (FPS %.3f сохранён) | режим=%s | rcas=%.2f | вписывание=%s",
        ) % (info["name"], src_w, src_h, width, height, src_fps, upscale_mode, rcas_val, eff_fit))

        up_vid, up_w, up_h = run_upscale_clip(
            args.comfy_url, upscale_mode, wf_upscale, args.comfy_input,
            src_path, width, height, src_w, src_h, fps, tmp,
            fit=eff_fit, crop_anchor=crop_anchor, rcas_strength=rcas_val,
            src_range=src_range, keep_temp=getattr(args, "keep_temp", False),
            cache_dir=cache_dir,
        )

        norm_vid = up_vid
        if (up_w, up_h) != (width, height):
            if eff_fit == "outpaint":
                wf_op = getattr(args, "outpaint_workflow", None) or os.path.join(here, "propainter_outpaint_offload_api.json")
                if not os.path.exists(wf_op):
                    wf_op = os.path.join(here, "fit_outpaint_api.json")
                norm_vid = run_propainter_outpaint(
                    args.comfy_url, wf_op, args.comfy_input, up_vid,
                    width, height, up_w, up_h, fps, tmp,
                    keep_temp=getattr(args, "keep_temp", False), cache_dir=cache_dir,
                )
            else:
                norm_vid = os.path.join(tmp, "upscale_fit.mp4")
                normalize_clip(up_vid, norm_vid, width, height, fps, eff_fit, src_fps=fps, crop_anchor=crop_anchor)

        na = os.path.join(tmp, "upscale_aud.wav")
        if src_range:
            na_full = os.path.join(tmp, "upscale_aud_raw.wav")
            extract_audio(src_path, na_full, info.get("duration"))
            trim_audio(na_full, na, src_range[0] / src_fps, duration)
        else:
            extract_audio(src_path, na, info.get("duration"))

        ensure_parent_dir(out_path)
        final = mux(norm_vid, na, os.path.abspath(out_path))
        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final)

        report = {
            "upscale": True, "skipped": False,
            "source": {"name": info["name"], "width": src_w, "height": src_h, "fps": src_fps, "frames": info["frames"]},
            "target": {"width": width, "height": height, "fps": fps, "fit": eff_fit, "upscale": upscale_mode, "rcas": rcas_val},
            "output": out_info,
        }
        if report_out_path:
            ensure_parent_dir(report_out_path)
            with open(report_out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
            print(_msg("report: %s" % report_out_path, "отчёт: %s" % report_out_path))
        print(_msg("done: %s" % final, "готово: %s" % final))
        print(_msg(
            "  %sx%s, %.3f fps, %d frames, %.2f s",
            "  %sx%s, %.3f fps, %d кадров, %.2f с",
        ) % (out_info.get("width"), out_info.get("height"), out_info.get("fps", 0),
             out_info["frames"], out_info.get("duration", 0)))
        return final, report
    finally:
        if not getattr(args, "keep_temp", False):
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(_msg("temp directory: %s" % tmp, "временные файлы: %s" % tmp))


def upscale(args):
    """Отдельная команда upscale: меняет разрешение 1 ролика или папки (сохраняя FPS каждого ролика)."""
    check_ffmpeg_tools()
    here = os.path.dirname(os.path.abspath(__file__))
    lang = getattr(args, "lang_resolved", "en")
    if not args.input and args.input_dir == "clips" and not os.path.isdir("clips"):
        raise SystemExit(_msg(
            "upscale requires --input <video...> or an existing --input-dir",
            "для команды upscale укажите --input <видео...> или существующую папку --input-dir",
        ))
    paths = collect_clips(args.input_dir, [args.input] if isinstance(args.input, str) else args.input, args.pattern)
    infos = []
    for p in paths:
        info = ffprobe(p)
        info["frames"] = count_frames(p)
        if info.get("fps"):
            info["duration"] = info["frames"] / info["fps"]
        infos.append(info)

    missing_size = not (getattr(args, "_width_explicit", False) or getattr(args, "_height_explicit", False))
    need_fit_prompt = False
    if (
        not missing_size
        and not getattr(args, "_fit_explicit", False)
        and not getattr(args, "_crop_anchor_explicit", False)
        and not getattr(args, "overwrite", False)
    ):
        for inf in infos:
            sw0 = int(inf.get("width") or 720)
            sh0 = int(inf.get("height") or 1280)
            tw0, th0 = _upscale_target_for_clip(sw0, sh0, args)
            st0 = _clip_fit_stats(sw0, sh0, tw0, th0)
            if sw0 > tw0 or sh0 > th0 or st0["pad_gap"] >= 2:
                need_fit_prompt = True
                break
    is_dialog = not bool(getattr(args, "auto", False)) and (
        bool(getattr(args, "dialog", False))
        or sys.stdin.isatty()
        or missing_size
        or need_fit_prompt
    )
    if is_dialog:
        _maybe_print_clip_overview(infos, args, lang=lang)
        prompt_upscale_dialog(infos, args, here, lang=lang)
        ask_out_prompt = bool(getattr(args, "dialog", False)) or sys.stdin.isatty()
        if ask_out_prompt:
            if len(infos) == 1 and not getattr(args, "out", None) and not getattr(args, "out_dir", None):
                chosen_o, _ = _prompt_output_path_or_dir(None, lang=lang, is_dir=False)
                if chosen_o:
                    args.out = chosen_o
            elif len(infos) >= 2 and not getattr(args, "out_dir", None):
                chosen_d, _ = _prompt_output_path_or_dir(None, lang=lang, is_dir=True)
                if chosen_d:
                    args.out_dir = chosen_d

    any_needs_upscale = any(
        ((i.get("width") or 720) < _upscale_target_for_clip(i.get("width") or 720, i.get("height") or 1280, args)[0]
         or (i.get("height") or 1280) < _upscale_target_for_clip(i.get("width") or 720, i.get("height") or 1280, args)[1])
        for i in infos
    )
    ensure_comfy_ready_or_prompt_cpu(args, needs_upscale=any_needs_upscale, has_seams=False, needs_interp=False)

    if len(infos) == 1:
        out_path = resolve_single_output_path(
            paths, args, default_name="upscale_" + os.path.basename(paths[0]),
        )
        args.out = out_path
        cache_dir = resolve_cache_dir(args)
        rep_path = resolve_report_path(args.report, out_path=out_path)
        final, _ = _upscale_one_clip(infos[0], out_path, args, here, cache_dir, report_out_path=rep_path)
        return final

    out_dir = resolve_batch_output_dir(paths, args)
    args.out = os.path.join(out_dir, "upscale_batch.mp4")
    cache_dir = resolve_cache_dir(args)
    batch_results = []
    for idx, info in enumerate(infos, 1):
        bname = os.path.basename(info["path"])
        if os.path.abspath(out_dir) == os.path.dirname(os.path.abspath(info["path"])):
            bname = "upscale_" + bname
        dst = os.path.join(out_dir, bname)
        print(_msg(
            "[%d/%d] upscale: %s -> %s" % (idx, len(infos), info["name"], dst),
            "[%d/%d] upscale: %s -> %s" % (idx, len(infos), info["name"], dst),
        ))
        final, rep = _upscale_one_clip(info, dst, args, here, cache_dir, report_out_path=None)
        batch_results.append({"input": os.path.abspath(info["path"]), "output": final, "report": rep})

    rep_path = resolve_report_path(args.report, out_path=os.path.join(out_dir, "upscale_batch.mp4"))
    if rep_path:
        ensure_parent_dir(rep_path)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump({"upscale": True, "batch": True, "out_dir": out_dir, "items": batch_results},
                      f, ensure_ascii=False, indent=2, default=json_safe)
        print(_msg("batch report: %s" % rep_path, "пакетный отчёт: %s" % rep_path))
    return batch_results


def _fps_one_clip(info, target_fps, out_path, args, here, cache_dir, report_out_path=None):
    """Меняет FPS ОДНОГО ролика, строго сохраняя его исходное разрешение."""
    confirm_overwrite(out_path, overwrite=getattr(args, "overwrite", False))
    src_path = info["path"]
    width = int(info.get("width") or 720)
    height = int(info.get("height") or 1280)
    src_fps = float(info.get("fps") or 24.0)
    interp_mode = getattr(args, "interp", "rife") or "rife"
    down_mode = getattr(args, "fps_down", "drop") or "drop"

    if abs(src_fps - target_fps) <= 0.01:
        ensure_parent_dir(out_path)
        final = os.path.abspath(out_path)
        if os.path.abspath(src_path) != final:
            shutil.copyfile(src_path, final)
        print(_msg(
            "fps %s: already %.3f fps — copied without re-encoding" % (info["name"], src_fps),
            "fps %s: уже %.3f fps — скопирован без перекодирования" % (info["name"], src_fps),
        ))
        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final)
        report = {
            "fps": True, "skipped": True,
            "source": {"name": info["name"], "width": width, "height": height, "fps": src_fps, "frames": info["frames"]},
            "target": {"width": width, "height": height, "fps": target_fps, "interp": interp_mode, "fps_down": down_mode},
            "output": out_info,
        }
        if report_out_path:
            ensure_parent_dir(report_out_path)
            with open(report_out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
        return final, report

    tmp = tempfile.mkdtemp(prefix="fpsclip_")
    try:
        src_range = None
        duration = info.get("duration") or 0.0
        if not args.no_trim_black and src_fps > 0:
            s0, e0 = black_trim_range(src_path, width, height, args.black_thresh, frames=info.get("frames"))
            if (s0, e0) != (0, info["frames"]):
                src_range = (s0, e0)
                duration = (e0 - s0) / src_fps
                print(_msg(
                    "  %s: black padding - trimmed %d frames at start, %d at end",
                    "  %s: чёрный padding - обрезано %d кадров в начале и %d в конце",
                ) % (info["name"], s0, info["frames"] - e0))

        expected = max(1, int(round(duration * target_fps))) if duration > 0 else None
        nv = os.path.join(tmp, "fps_vid.mp4")

        if target_fps > src_fps + 0.01 and interp_mode in ("rife", "film"):
            mult = max(2, int(math.ceil(target_fps / src_fps - 1e-6)))
            wf_fps = getattr(args, "fps_workflow", None) or os.path.join(
                here, "film_fps_api.json" if interp_mode == "film" else "rife_fps_api.json"
            )
            chunk_frames = (
                getattr(args, "rife_chunk", 48)
                if (interp_mode != "film" or getattr(args, "_rife_chunk_explicit", False))
                else min(getattr(args, "rife_chunk", 48), 32)
            )
            src_for_fps = src_path
            if src_range:
                src_for_fps = os.path.join(tmp, "fps_trimmed.mp4")
                normalize_clip(src_path, src_for_fps, width, height, src_fps, "pad",
                               frames=(src_range[1] - src_range[0]), interp="dup",
                               src_fps=src_fps, src_range=src_range, crop_anchor="center")
            method_tag = "%s(%dx,chunk=%d)" % (interp_mode, mult, chunk_frames)
            print(_msg(
                "fps %s (%dx%d kept): %.3f -> %.3f fps (%s)" % (info["name"], width, height, src_fps, target_fps, method_tag),
                "fps %s (%dx%d сохранён): %.3f -> %.3f fps (%s)" % (info["name"], width, height, src_fps, target_fps, method_tag),
            ))
            rife_raw = run_rife_interpolation(
                args.comfy_url, wf_fps, args.comfy_input,
                src_for_fps, src_fps, mult, chunk_frames, tmp,
                keep_temp=getattr(args, "keep_temp", False),
                backend=interp_mode, cache_dir=cache_dir,
            )
            rife_nf = count_frames(rife_raw)
            actual_rife_fps = src_fps * mult
            if abs(actual_rife_fps - target_fps) > 0.05 or (expected and rife_nf != expected):
                normalize_clip(rife_raw, nv, width, height, target_fps, "pad",
                               frames=expected, interp="dup", src_fps=actual_rife_fps, crop_anchor="center")
                if expected:
                    nv = ensure_frames(nv, expected, target_fps)
            else:
                nv = rife_raw
        else:
            if target_fps > src_fps + 0.01:
                use_interp = interp_mode
                method_tag = use_interp
            else:
                use_interp = down_mode if down_mode in ("optical", "blend") else "dup"
                method_tag = down_mode
            print(_msg(
                "fps %s (%dx%d kept): %.3f -> %.3f fps (%s)" % (info["name"], width, height, src_fps, target_fps, method_tag),
                "fps %s (%dx%d сохранён): %.3f -> %.3f fps (%s)" % (info["name"], width, height, src_fps, target_fps, method_tag),
            ))
            fps_src_in = src_path
            fps_src_range = src_range
            if use_interp == "optical":
                if fps_src_range:
                    fps_trim = os.path.join(tmp, "fps_mitrim.mp4")
                    trim_video(src_path, fps_trim, fps_src_range[0], fps_src_range[1] - fps_src_range[0], src_fps)
                    fps_src_in = fps_trim
                    fps_src_range = None
                fps_src_in = pad_tail(fps_src_in, os.path.join(tmp, "fps_mipad.mp4"), src_fps)
            normalize_clip(fps_src_in, nv, width, height, target_fps, "pad",
                           frames=expected, interp=use_interp, src_fps=src_fps,
                           src_range=fps_src_range, crop_anchor="center")
            if expected:
                nv = ensure_frames(nv, expected, target_fps)

        na = os.path.join(tmp, "fps_aud.wav")
        if src_range:
            na_full = os.path.join(tmp, "fps_aud_raw.wav")
            extract_audio(src_path, na_full, info.get("duration"))
            trim_audio(na_full, na, src_range[0] / src_fps, duration)
        else:
            extract_audio(src_path, na, info.get("duration"))

        ensure_parent_dir(out_path)
        final = mux(nv, na, os.path.abspath(out_path))
        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final)

        report = {
            "fps": True, "skipped": False,
            "source": {"name": info["name"], "width": width, "height": height, "fps": src_fps, "frames": info["frames"]},
            "target": {"width": width, "height": height, "fps": target_fps, "interp": interp_mode, "fps_down": down_mode, "method": method_tag},
            "output": out_info,
        }
        if report_out_path:
            ensure_parent_dir(report_out_path)
            with open(report_out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
            print(_msg("report: %s" % report_out_path, "отчёт: %s" % report_out_path))
        print(_msg("done: %s" % final, "готово: %s" % final))
        print(_msg(
            "  %sx%s, %.3f fps, %d frames, %.2f s",
            "  %sx%s, %.3f fps, %d кадров, %.2f с",
        ) % (out_info.get("width"), out_info.get("height"), out_info.get("fps", 0),
             out_info["frames"], out_info.get("duration", 0)))
        return final, report
    finally:
        if not getattr(args, "keep_temp", False):
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(_msg("temp directory: %s" % tmp, "временные файлы: %s" % tmp))


def fps(args):
    """Отдельная команда fps: меняет частоту кадров 1 ролика или папки (сохраняя разрешение каждого ролика)."""
    check_ffmpeg_tools()
    here = os.path.dirname(os.path.abspath(__file__))
    lang = getattr(args, "lang_resolved", "en")
    if not args.input and args.input_dir == "clips" and not os.path.isdir("clips"):
        raise SystemExit(_msg(
            "fps requires --input <video...> or an existing --input-dir",
            "для команды fps укажите --input <видео...> или существующую папку --input-dir",
        ))
    paths = collect_clips(args.input_dir, [args.input] if isinstance(args.input, str) else args.input, args.pattern)
    infos = []
    for p in paths:
        info = ffprobe(p)
        info["frames"] = count_frames(p)
        if info.get("fps"):
            info["duration"] = info["frames"] / info["fps"]
        infos.append(info)

    missing_fps = not getattr(args, "_fps_explicit", False)
    min_src_fps = min(float(i.get("fps") or 24.0) for i in infos) if infos else 24.0
    max_src_fps = max(float(i.get("fps") or 24.0) for i in infos) if infos else 24.0
    need_interp_prompt = (
        not missing_fps
        and float(args.fps) > min_src_fps + 0.01
        and not getattr(args, "_interp_explicit", False)
        and not getattr(args, "overwrite", False)
    )
    need_down_prompt = (
        not missing_fps
        and float(args.fps) < max_src_fps - 0.01
        and not getattr(args, "_fps_down_explicit", False)
        and not getattr(args, "overwrite", False)
    )
    is_dialog = not bool(getattr(args, "auto", False)) and (
        bool(getattr(args, "dialog", False))
        or sys.stdin.isatty()
        or missing_fps
        or need_interp_prompt
        or need_down_prompt
    )
    if is_dialog:
        _maybe_print_clip_overview(infos, args, lang=lang)
        prompt_fps_dialog(infos, args, here, lang=lang)
        ask_out_prompt = bool(getattr(args, "dialog", False)) or sys.stdin.isatty()
        if ask_out_prompt:
            if len(infos) == 1 and not getattr(args, "out", None) and not getattr(args, "out_dir", None):
                chosen_o, _ = _prompt_output_path_or_dir(None, lang=lang, is_dir=False)
                if chosen_o:
                    args.out = chosen_o
            elif len(infos) >= 2 and not getattr(args, "out_dir", None):
                chosen_d, _ = _prompt_output_path_or_dir(None, lang=lang, is_dir=True)
                if chosen_d:
                    args.out_dir = chosen_d

    if getattr(args, "fps", None) is None:
        max_f = max(float(i.get("fps") or 24.0) for i in infos)
        target_fps = 48.0 if max_f < 47.0 else 60.0
    else:
        target_fps = float(args.fps)

    any_needs_interp = any(target_fps > float(i.get("fps") or 24.0) + 0.01 for i in infos)
    ensure_comfy_ready_or_prompt_cpu(args, needs_upscale=False, has_seams=False, needs_interp=any_needs_interp)

    if len(infos) == 1:
        out_path = resolve_single_output_path(
            paths, args, default_name="fps_%s_%s" % (_format_fps_token(target_fps), os.path.basename(paths[0])),
        )
        args.out = out_path
        cache_dir = resolve_cache_dir(args)
        rep_path = resolve_report_path(args.report, out_path=out_path)
        final, _ = _fps_one_clip(infos[0], target_fps, out_path, args, here, cache_dir, report_out_path=rep_path)
        return final

    out_dir = resolve_batch_output_dir(paths, args)
    args.out = os.path.join(out_dir, "fps_batch.mp4")
    cache_dir = resolve_cache_dir(args)
    batch_results = []
    for idx, info in enumerate(infos, 1):
        bname = os.path.basename(info["path"])
        if os.path.abspath(out_dir) == os.path.dirname(os.path.abspath(info["path"])):
            bname = ("fps%s_" % _format_fps_token(target_fps)) + bname
        dst = os.path.join(out_dir, bname)
        print(_msg(
            "[%d/%d] fps: %s -> %s" % (idx, len(infos), info["name"], dst),
            "[%d/%d] fps: %s -> %s" % (idx, len(infos), info["name"], dst),
        ))
        final, rep = _fps_one_clip(info, target_fps, dst, args, here, cache_dir, report_out_path=None)
        batch_results.append({"input": os.path.abspath(info["path"]), "output": final, "report": rep})

    rep_path = resolve_report_path(args.report, out_path=os.path.join(out_dir, "fps_batch.mp4"))
    if rep_path:
        ensure_parent_dir(rep_path)
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump({"fps": True, "batch": True, "out_dir": out_dir, "target_fps": target_fps, "items": batch_results},
                      f, ensure_ascii=False, indent=2, default=json_safe)
        print(_msg("batch report: %s" % rep_path, "пакетный отчёт: %s" % rep_path))
    return batch_results


def _prompt_no_mode_action_dialog(raw_argv, lang="en"):
    """Диалог выбора действия, когда подкоманда (smooth/upscale/fps/join/analyze) не указана."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--lang", default="auto")
    pre.add_argument("--input-dir", default="clips")
    pre.add_argument("--input", nargs="+", default=None)
    pre.add_argument("--pattern", default=None)
    pre.add_argument("--out", default=None)
    pre.add_argument("--audio-only", action="store_true")
    ns, _ = pre.parse_known_args(raw_argv)

    inp_files = [ns.input] if isinstance(ns.input, str) else ns.input
    allow_aud = bool(ns.audio_only or _is_audio_output_path(ns.out))
    paths = collect_clips(ns.input_dir, inp_files, ns.pattern, allow_audio=allow_aud)
    has_mode_flags = any(
        a in ("--auto", "--dialog", "--manual", "-i", "--interactive")
        or a == "--mode" or a.startswith("--mode=")
        for a in raw_argv
    )

    print("")
    if len(paths) == 1:
        inf = ffprobe(paths[0])
        w0, h0 = inf.get("width") or "?", inf.get("height") or "?"
        f0 = _format_fps_token(inf.get("fps") or 0) if inf.get("fps") else "?"
        print(_tr(
            lang,
            "Single input clip: %s (%sx%s, %s fps)" % (os.path.basename(paths[0]), w0, h0, f0),
            "Входной ролик (1 шт.): %s (%sx%s, %s fps)" % (os.path.basename(paths[0]), w0, h0, f0),
        ))
        print(_tr(lang, "1. SINGLE VIDEO PROCESSING (exclusive mode):",
                  "1. ОБРАБОТКА ОДНОГО ВИДЕО (выбор одного режима):"))
        print(_tr(lang, "  1) smooth   - Smooth internal jump cuts (keeps resolution & FPS)",
                  "  1) smooth   - сгладить внутренние резкие скачки (без смены размера и FPS)"))
        print(_tr(lang, "  2) upscale  - Change resolution (SeedVR2 / cpu_cas / cpu, keeps FPS)",
                  "  2) upscale  - изменить разрешение (SeedVR2 / cpu_cas / cpu, FPS не меняется)"))
        print(_tr(lang, "  3) fps      - Change FPS (RIFE / FILM / minterpolate / dup, keeps size)",
                  "  3) fps      - изменить FPS (RIFE / FILM / minterpolate / dup, размер не меняется)"))
        while True:
            try:
                raw = input(_tr(lang, "Choose action [1..3 or name, Enter=1]: ",
                                 "Выберите действие [1..3 или имя, Enter=1]: ")).strip().lower()
            except EOFError:
                print(_tr(lang, "  (EOF: defaulting to smooth)", "  (EOF: по умолчанию smooth)"))
                raw = "smooth"
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if raw in ("", "1", "smooth"):
                raw = "smooth"; break
            if raw in ("2", "upscale"):
                raw = "upscale"; break
            if raw in ("3", "fps"):
                raw = "fps"; break
            print(_tr(lang, "  Enter 1 (smooth), 2 (upscale), or 3 (fps).",
                      "  Введите 1 (smooth), 2 (upscale) или 3 (fps)."))

        out_argv = [raw] + list(raw_argv)
        if not has_mode_flags:
            out_argv.append("--dialog")
        return raw, out_argv

    src_label = (
        ("%d files" % len(paths)) if inp_files else ns.input_dir
    )
    print(_tr(
        lang,
        "Found %d clips (%s):" % (len(paths), src_label),
        "Найдено роликов: %d (%s):" % (len(paths), src_label),
    ))
    print(_tr(lang, "1. JOIN MULTIPLE VIDEOS INTO ONE FILE:",
              "1. СКЛЕЙКА НЕСКОЛЬКИХ ВИДЕО В ОДИН ФАЙЛ:"))
    print(_tr(lang, "  1) join (dialog) - Join clips with interactive format, seam & Audio setup",
              "  1) join (dialog) - склеить ролики с настройкой формата, стыков и Audio"))
    print(_tr(lang, "  2) join (manual) - Join clips choosing unique video & audio for EVERY seam",
              "  2) join (manual) - склеить с ручным выбором видео и звука на КАЖДОМ стыке"))
    print(_tr(lang, "  3) join (auto)   - Join clips automatically without parameter dialog",
              "  3) join (auto)   - автоматическая склейка без диалогов"))
    print(_tr(lang, "  4) analyze       - Inspect clips and seam plan without encoding",
              "  4) analyze       - анализ роликов и предпросмотр плана стыков"))
    print(_tr(lang, "2. BATCH FOLDER PROCESSING (without joining -> saves to join_video_<N> / --out-dir):",
              "2. ПАКЕТНАЯ ОБРАБОТКА ПАПКИ (без склейки -> в join_video_<N> или --out-dir):"))
    print(_tr(lang, "  5) smooth        - Smooth internal jumps inside each clip",
              "  5) smooth        - сгладить внутренние скачки в каждом ролике"))
    print(_tr(lang, "  6) upscale       - Change resolution of each clip (keeps each clip's FPS)",
              "  6) upscale       - изменить разрешение каждого ролика (FPS сохраняется)"))
    print(_tr(lang, "  7) fps           - Change FPS of each clip (keeps each clip's resolution)",
              "  7) fps           - изменить FPS каждого ролика (разрешение сохраняется)"))
    print(_tr(lang, "  8) join audio    - Join clips keeping audio track only (--audio-only)",
              "  8) join audio    - склеить только аудио-дорожку (расчёт стыков без рендера видео)"))

    picked_cmd = None
    extra_flag = None
    extra_flags = []
    while True:
        try:
            raw = input(_tr(lang, "Choose action [1..8 or command, Enter=1]: ",
                             "Выберите действие [1..8 или команду, Enter=1]: ")).strip().lower()
        except EOFError:
            print(_tr(lang, "  (EOF: defaulting to join --auto)", "  (EOF: по умолчанию join --auto)"))
            picked_cmd, extra_flag = "join", "--auto"
            break
        except KeyboardInterrupt:
            raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
        if raw in ("", "1", "join_dialog", "dialog"):
            picked_cmd, extra_flag = "join", "--dialog"; break
        if raw in ("2", "manual", "join_manual"):
            picked_cmd, extra_flag = "join", "--manual"; break
        if raw in ("3", "auto", "join", "join_auto"):
            picked_cmd, extra_flag = "join", "--auto"; break
        if raw in ("4", "analyze"):
            picked_cmd, extra_flag = "analyze", None; break
        if raw in ("5", "smooth"):
            picked_cmd, extra_flag = "smooth", "--dialog"; break
        if raw in ("6", "upscale"):
            picked_cmd, extra_flag = "upscale", "--dialog"; break
        if raw in ("7", "fps"):
            picked_cmd, extra_flag = "fps", "--dialog"; break
        if raw in ("8", "audio", "join_audio", "join audio", "audio-only"):
            picked_cmd = "join"
            extra_flag = "--dialog"
            if "--audio-only" not in raw_argv:
                extra_flags.append("--audio-only")
            break
        print(_tr(lang, "  Enter 1..8 or command name.", "  Введите 1..8 или имя команды."))

    out_argv = [picked_cmd] + list(raw_argv)
    if extra_flag and not has_mode_flags:
        out_argv.append(extra_flag)
    for ef in extra_flags:
        if ef not in out_argv:
            out_argv.append(ef)
    return picked_cmd, out_argv


def main(argv=None):
    # konsol Windows s kirillitsej: ne padat na neraspechatyvaemyh simvolah
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass
    if argv is None:
        argv = sys.argv[1:]
    else:
        argv = list(argv)

    lang = detect_cli_lang(argv)
    T = lambda en, ru: ru if lang == "ru" else en

    ap = argparse.ArgumentParser(
        description=T(
            "Smart video joining, batch processing, seam smoothing, resolution scaling, and FPS interpolation",
            "Умная склейка цепочки видеороликов, пакетная обработка папки, smooth, upscale и FPS",
        ),
        epilog=T(
            "1. SINGLE VIDEO & BATCH FOLDER PROCESSING (SUBCOMMANDS without joining, exclusive):\n"
            "  smooth   Detect and smooth internal sharp jumps in 1 video or every video in a folder\n"
            "  upscale  Change resolution (SeedVR2 / cpu_cas / cpu) for 1 video or folder (keeps FPS)\n"
            "  fps      Change FPS (RIFE / FILM / minterpolate / dup) for 1 video or folder (keeps size)\n\n"
            "2. JOINING MULTIPLE VIDEOS INTO ONE FILE:\n"
            "  join     Normalize and join multiple clips into one output file\n"
            "  analyze  Inspect clips, metrics, and seam plan without encoding\n\n"
            "JOIN MODES & INTERACTION (without --auto, interactive parameter dialog opens by default):\n"
            "  --auto               Automatic execution without parameter dialogs\n"
            "  --dialog             Interactive setup dialog (join includes Format, Seams, and Audio sections)\n"
            "  --manual             Unique manual video + audio choice on EVERY seam pair (join / smooth)\n"
            "  --mode {auto,exact,xfade,cut,dip}  Join seam strategy (default: auto)\n\n"
            "OUTPUT FOLDERS & REPLAY:\n"
            "  --out FILE           Output file (single video / join)\n"
            "  --out-dir DIR        Output directory for batch processing (if omitted, creates join_video_<N>)\n"
            "  --audio-mode {auto,crossfade,dip,cut}  Global join audio transition\n"
            "  --audio-fade-ms MS / --audio-curve {qsin,tri,hsin,exp,log}\n"
            "  --audio-override SPEC  Per-seam audio: \"1:crossfade@200ms:exp,2:dip@100ms:tri\"\n"
            "  --log [FILE]         Save JSON report on demand\n"
            "  --lang {auto,en,ru}  CLI language\n\n"
            "EXAMPLES:\n"
            "  python3 join_clips.py --input-dir clips                  (opens Action Dialog)\n"
            "  python3 join_clips.py smooth --input-dir clips --dialog  (batch smooth -> join_video_1/)\n"
            "  python3 join_clips.py upscale --input video.mp4          (prompts WxH, method, and fit)\n"
            "  python3 join_clips.py fps --input video.mp4 --fps 48 --interp rife --auto\n"
            "  python3 join_clips.py join --input-dir clips --dialog   (includes Audio section)\n"
            "  python3 join_clips.py join --input-dir clips --manual   (per-seam manual setup)\n\n"
            "Detailed subcommand help:\n"
            "  python3 join_clips.py <smooth|upscale|fps|join|analyze> --help",

            "1. ОДИНОЧНОЕ ВИДЕО И ПАКЕТНАЯ ОБРАБОТКА ПАПКИ (ПОДКОМАНДЫ без склейки):\n"
            "  smooth   Поиск и сглаживание скачков в 1 ролике или в каждом файле папки\n"
            "  upscale  Изменение разрешения (SeedVR2 / cpu_cas / cpu) 1 ролика или папки (FPS сохраняется)\n"
            "  fps      Изменение FPS (RIFE / FILM / minterpolate / dup) 1 ролика или папки (размер сохраняется)\n\n"
            "2. СКЛЕЙКА НЕСКОЛЬКИХ ВИДЕО В ОДИН ФАЙЛ:\n"
            "  join     Нормализация и склейка роликов в один итоговый файл\n"
            "  analyze  Анализ роликов и предпросмотр плана стыков без перекодирования\n\n"
            "РЕЖИМЫ СБОРКИ И ДИАЛОГИ (без --auto диалог параметров открывается по умолчанию):\n"
            "  --auto               Автоматический режим без диалогов параметров\n"
            "  --dialog             Удобный диалог выбора параметров (в join включает раздел Audio)\n"
            "  --manual             Уникальная настройка видео и звука для КАЖДОГО стыка (join / smooth)\n"
            "  --mode {auto,exact,xfade,cut,dip}  Стратегия склейки стыков (по умолчанию: auto)\n\n"
            "ВЫВОД И АУДИО-ПАРАМЕТРЫ:\n"
            "  --out FILE           Итоговый файл (для 1 ролика или join)\n"
            "  --out-dir DIR        Папка вывода при пакетной обработке (по умолч. создаёт join_video_<N>)\n"
            "  --audio-mode {auto,crossfade,dip,cut}  Режим склейки звука\n"
            "  --audio-fade-ms MS / --audio-curve {qsin,tri,hsin,exp,log}\n"
            "  --audio-override SPEC  Звук по стыкам: \"1:crossfade@200ms:exp,2:dip@100ms:tri\"\n"
            "  --log [FILE]         Сохранить JSON-отчёт по требованию\n"
            "  --lang {auto,en,ru}  Язык справки и диалогов\n\n"
            "ПРИМЕРЫ ЗАПУСКА:\n"
            "  python join_clips.py --input-dir clips                  (меню выбора действия)\n"
            "  python join_clips.py smooth --input-dir clips --dialog  (пакетный smooth -> join_video_1/)\n"
            "  python join_clips.py upscale --input video.mp4          (запросит WxH, метод и fit)\n"
            "  python join_clips.py fps --input video.mp4 --fps 48 --interp rife --auto\n"
            "  python join_clips.py join --input-dir clips --dialog   (с отдельным разделом Audio)\n"
            "  python join_clips.py join --input-dir clips --manual   (постыковый ручной режим)\n\n"
            "Подробная справка по подкоманде:\n"
            "  python join_clips.py <smooth|upscale|fps|join|analyze> --help",
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--lang",
        choices=["auto", "en", "ru"],
        default="auto",
        help=T(
            "CLI help and interactive prompt language (default: auto from terminal locale)",
            "Язык справки CLI и интерактива (по умолчанию auto - по локали терминала)",
        ),
    )
    sub = ap.add_subparsers(dest="cmd")

    def add_io_args(p):
        p.add_argument(
            "--lang",
            choices=["auto", "en", "ru"],
            default="auto",
            help=T("CLI help and interactive prompt language", "Язык справки CLI и интерактива"),
        )
        p.add_argument(
            "--input-dir",
            default="clips",
            help=T("Directory with input video clips", "Папка с входными роликами"),
        )
        p.add_argument(
            "--input",
            nargs="+",
            default=None,
            metavar="VIDEO",
            help=T("Explicit list of input video file(s)", "Явный список входных видеофайлов"),
        )
        p.add_argument(
            "--pattern",
            default=None,
            help=T("Substring filter for file names", "Подстрока фильтра в имени файла"),
        )
        p.add_argument(
            "--out",
            default=None,
            help=T("Output video file path (single file or join)", "Путь к итоговому видеофайлу"),
        )
        p.add_argument(
            "--out-dir",
            default=None,
            help=T("Output directory for batch processing (default: join_video_<N> in input folder)",
                   "Папка вывода для пакетной обработки (по умолч. создаёт join_video_<N>)"),
        )
        p.add_argument(
            "-y", "--overwrite",
            action="store_true",
            help=T("Overwrite existing output file(s) without asking", "Перезаписать существующий вывод без подтверждения"),
        )
        p.add_argument(
            "--log",
            dest="report",
            nargs="?",
            const="__AUTO__",
            default=None,
            metavar="PATH",
            help=T("Write JSON report only on demand", "Писать JSON-отчёт только по требованию"),
        )
        p.add_argument(
            "--keep-temp",
            action="store_true",
            help=T("Keep temporary working directory", "Не удалять временную папку"),
        )
        p.add_argument(
            "--cache-dir",
            default=None,
            help=T("Directory for intermediate cache", "Папка промежуточного кэша"),
        )
        p.add_argument(
            "--no-cache",
            action="store_true",
            help=T("Disable cache read/write", "Отключить кэш"),
        )
        p.add_argument(
            "--comfy-url",
            default=os.environ.get("COMFY_URL") or "http://127.0.0.1:8188",
            help=T("ComfyUI server URL (default: http://127.0.0.1:8188)", "Адрес сервера ComfyUI"),
        )
        p.add_argument(
            "--comfy-input",
            default=os.environ.get("COMFY_INPUT") or None,
            help=T("Optional local ComfyUI/input path", "Локальная папка ComfyUI/input (необязательна)"),
        )
        p.add_argument(
            "--no-trim-black",
            action="store_true",
            help=T("Do not trim black padding frames at clip start/end",
                   "Не обрезать чёрные кадры в начале и в конце роликов"),
        )
        p.add_argument(
            "--black-thresh",
            type=float,
            default=18.0,
            help=T("Mean luma below this value counts as black frame",
                   "Порог средней яркости чёрного кадра"),
        )

    def add_interaction_args(p, allow_manual=True):
        p.add_argument(
            "--auto",
            action="store_true",
            help=T("Run automatically without parameter dialogs", "Автоматический запуск без диалогов"),
        )
        p.add_argument(
            "--dialog",
            action="store_true",
            help=T("Interactive dialog to configure parameters cleanly", "Удобный диалог выбора параметров"),
        )
        p.add_argument(
            "--manual",
            action="store_true",
            help=(
                T("Per-seam manual mode (choose unique video + audio on every seam)",
                  "Ручной выбор видео и звука для каждого стыка отдельно")
                if allow_manual else argparse.SUPPRESS
            ),
        )

    def add_seam_args(p):
        p.add_argument("--match-db", type=float, default=30.0,
                       help=T("PSNR threshold (dB) for matching boundary frames",
                              "Порог PSNR (дБ) для совпадающих кадров стыка"))
        p.add_argument("--seam-search", type=int, default=12,
                       help=T("Search window (frames) for shifted matching seam frames",
                              "Окно поиска общей точки склейки в кадрах"))
        p.add_argument("--fade-ms", type=int, default=400,
                       help=T("Static dissolve length in ms (default: 400)",
                              "Длина статичного растворения в мс (по умолч. 400)"))
        p.add_argument("--seam-vfi", choices=["none", "rife", "film"], default="none",
                       help=T("Seam VFI backend: none, rife, or film",
                              "Интерполятор зоны стыка: none, rife или film"))
        p.add_argument("--seam-mode", choices=["auto", "crossfade", "morph"], default="auto",
                       help=T("Seam zone type: auto, crossfade, or morph",
                              "Устройство зоны стыка: auto, crossfade или morph"))
        p.add_argument("--seam-length", choices=["short", "medium", "long", "extra"], default="medium",
                       help=T("Non-linear transition duration scale: short, medium (default), long, extra",
                              "Нелинейный масштаб длительности стыка: short, medium (по умолч.), long, extra"))
        p.add_argument("--seam-multiplier", type=int, default=None,
                       help=T("VFI multiplier M (morph bridge Z = M - 1 frames)",
                              "Множитель интерполятора M (мост Z = M - 1 кадров)"))
        p.add_argument("--no-auto-morph", action="store_true",
                       help=T("In auto mode, never call ComfyUI for morph",
                              "В режиме auto не вызывать ComfyUI на стыках"))
        p.add_argument("--seam-preset", choices=sorted(sp.SEAM_PRESETS.keys()), default=None,
                       help=T("Apply named preset to all seams by default",
                              "Применить пресет ко всем стыкам по умолчанию"))
        p.add_argument("--seam-override", default=None, metavar="SPEC",
                       help=T('Manual per-seam override: "1:cut,2:fade@400ms,3:morph@M12"',
                              'Ручная правка стыков: "1:cut,2:fade@400ms,3:morph@M12"'))
        p.add_argument("--auto-cut", choices=["auto", "hard", "fade"], default="auto",
                       help=T("How to join same-shot seams: auto, hard, or fade",
                              "Стыки одного плана: auto, hard или fade"))
        p.add_argument("--workflow", default=None,
                       help=T("Custom ComfyUI API workflow JSON for seams",
                              "API-воркфлоу ComfyUI для стыков"))
        p.add_argument("--rife-k", type=int, default=24,
                       help=T("Seam zone length in frames for VFI crossfade (default: 24)",
                              "Длина VFI crossfade-зоны в кадрах (по умолч. 24)"))

    def add_audio_args(p, include_override=True):
        p.add_argument("--no-audio-crossfade", action="store_true",
                       help=T("Disable automatic audio crossfade across seams",
                              "Выключить автоматический audio crossfade"))
        p.add_argument("--audio-fade-ms", type=int, default=None,
                       help=T("Audio crossfade/dip duration in ms (arbitrary)",
                              "Длина аудио-фейда / кросс-фейда в мс (произвольная)"))
        p.add_argument("--dip-ms", type=int, default=60,
                       help=T("Audio dip fade duration in ms for 0-frame cuts (default: 60)",
                              "Длина провального аудио-фейда в мс на прямых стыках (по умолч. 60)"))
        p.add_argument("--audio-mode", choices=list(AUDIO_MODES), default="auto",
                       help=T("Audio splice mode: auto, crossfade, dip, or cut",
                              "Режим склейки звука: auto, crossfade, dip или cut"))
        p.add_argument("--audio-curve", choices=list(AUDIO_CURVES), default="qsin",
                       help=T("Audio fade curve shape: qsin (default), tri, hsin, exp, log",
                              "Форма кривой фейда: qsin (по умолч.), tri, hsin, exp, log"))
        if include_override:
            p.add_argument("--audio-override", default=None, metavar="SPEC",
                           help=T('Per-seam audio override: "1:crossfade@200ms:exp,2:dip@100ms:tri"',
                                  'Звук по стыкам: "1:crossfade@200ms:exp,2:dip@100ms:tri"'))
        p.add_argument("--morph-audio", choices=["auto", "ambient", "stretch"], default="auto",
                       help=T("Audio bridge style on long morphs (>220ms)",
                              "Озвучка длинных морф-мостов (>220 мс)"))
        p.add_argument("--audio-silence", choices=list(AUDIO_SILENCE_MODES), default="off",
                       help=T("Bridge/pull edge audio silence across seams without cutting video: off (default) or bridge",
                              "Аудио-подтяжка (сглаживание тихих краёв на стыках без обрезки видео): off или bridge"))

    def add_upscale_args(p, default_upscale="cpu"):
        p.add_argument("--width", type=int, default=None,
                       help=T("Target output width", "Целевая ширина кадра"))
        p.add_argument("--height", type=int, default=None,
                       help=T("Target output height", "Целевая высота кадра"))
        p.add_argument("--fit", choices=["pad", "crop", "blur", "outpaint", "stretch"], default="pad",
                       help=T("Aspect ratio fit: pad, crop, blur, outpaint, or stretch",
                              "Вписывание пропорций: pad, crop, blur, outpaint или stretch"))
        p.add_argument("--max-stretch", type=float, default=None,
                       help=T("Max aspect distortion (%%) for --fit stretch",
                              "Макс. искажение (%%) для --fit stretch"))
        p.add_argument("--crop-anchor", choices=["center", "top", "bottom"], default="center",
                       help=T("Crop anchor when --fit crop: center, top, bottom",
                              "Якорь обрезки при --fit crop: center, top, bottom"))
        p.add_argument("--outpaint-workflow", default=None,
                       help=T("API workflow for --fit outpaint", "API-воркфлоу для --fit outpaint"))
        p.add_argument("--upscale", choices=["cpu", "cpu_cas", "seedvr2"], default=default_upscale,
                       help=T("Upscale method: seedvr2, cpu_cas, or cpu",
                              "Способ апскейла: seedvr2, cpu_cas или cpu"))
        p.add_argument("--rcas", default="auto",
                       help=T("RCAS/CAS sharpen strength: 'auto' or float 0.0..2.0",
                              "Сила резкости RCAS/CAS: 'auto' или число 0.0..2.0"))
        p.add_argument("--upscale-workflow", default=None,
                       help=T("API workflow for --upscale seedvr2",
                              "API-воркфлоу для --upscale seedvr2"))

    def add_fps_args(p, default_interp="dup", include_fps_pick=False):
        p.add_argument("--fps", type=float, default=None,
                       help=T("Target output FPS", "Целевой FPS"))
        if include_fps_pick:
            p.add_argument("--fps-pick", choices=["first", "lowest", "highest"], default="first",
                           help=T("Auto FPS target when --fps omitted",
                                  "Выбор FPS без --fps: first, lowest, highest"))
        p.add_argument("--interp", choices=["dup", "minterpolate", "rife", "film"], default=default_interp,
                       help=T("FPS interpolation: rife, film, minterpolate, or dup",
                              "Интерполяция FPS: rife, film, minterpolate или dup"))
        p.add_argument("--fps-down", choices=["drop", "optical", "blend"], default="drop",
                       help=T("FPS downsampling: drop (fast), optical (minterpolate bidir), or blend (framerate)",
                              "Понижение FPS: drop (быстро), optical (minterpolate bidir) или blend (смешение framerate)"))
        p.add_argument("--rife-chunk", type=int, default=48,
                       help=T("Clip chunk length (frames) for VFI FPS interpolation (default: 48)",
                              "Размер чанка (кадры) для VFI-интерполяции FPS (по умолч. 48)"))
        p.add_argument("--fps-workflow", default=None,
                       help=T("Custom ComfyUI API workflow for RIFE/FILM FPS",
                              "API-воркфлоу ComfyUI для RIFE/FILM FPS"))

    # --- 1. Single & Batch commands ---
    ps = sub.add_parser(
        "smooth",
        help=T("Smooth sharp internal jumps in 1 video or batch folder (keeps size & FPS)",
               "Сгладить внутренние скачки в 1 ролике или папке (без смены размера и FPS)"),
        description=T("Exclusive mode: detect and smooth internal jump cuts in 1 video or folder without joining",
                      "Строгий режим: поиск и сглаживание скачков в 1 ролике или папке без склейки"),
    )
    add_io_args(ps)
    add_interaction_args(ps)
    add_seam_args(ps)
    add_audio_args(ps, include_override=True)
    ps.add_argument("--mode", choices=["auto", "manual"], default="auto",
                    help=argparse.SUPPRESS)
    ps.add_argument("-i", "--interactive", action="store_true",
                    help=T("Interactive Q&A for each detected jump", "Интерактивный выбор на каждом скачке"))
    ps.add_argument("--min-gap", type=int, default=None,
                    help=T("Minimum frames between detected internal jumps",
                           "Минимальный интервал кадров между скачками"))
    ps.set_defaults(func=smooth)

    pu = sub.add_parser(
        "upscale",
        help=T("Upscale / resize 1 video or batch folder (SeedVR2 / cpu_cas / cpu, keeps FPS)",
               "Апскейл / размер 1 ролика или папки (SeedVR2 / cpu_cas / cpu, FPS не меняется)"),
        description=T("Exclusive mode: change video resolution for 1 video or folder while keeping each clip's FPS",
                      "Строгий режим: изменение разрешения 1 ролика или папки с сохранением FPS каждого файла"),
    )
    add_io_args(pu)
    add_interaction_args(pu, allow_manual=False)
    add_upscale_args(pu, default_upscale="seedvr2")
    pu.set_defaults(func=upscale)

    pf = sub.add_parser(
        "fps",
        help=T("Change FPS for 1 video or batch folder (RIFE / FILM / minterpolate / dup, keeps size)",
               "Изменить FPS 1 ролика или папки (RIFE / FILM / minterpolate / dup, размер сохраняется)"),
        description=T("Exclusive mode: change frame rate for 1 video or folder while keeping each clip's resolution",
                      "Строгий режим: изменение FPS 1 ролика или папки с сохранением разрешения каждого файла"),
    )
    add_io_args(pf)
    add_interaction_args(pf, allow_manual=False)
    add_fps_args(pf, default_interp="rife", include_fps_pick=False)
    pf.set_defaults(func=fps)

    # --- 2. Joining commands ---
    pj = sub.add_parser(
        "join",
        help=T("Join multiple clips into one output video", "Склеить ролики в один видеофайл"),
        description=T("Normalize and join multiple clips into a single output file",
                      "Нормализация и склейка роликов в один файл"),
    )
    add_io_args(pj)
    add_interaction_args(pj, allow_manual=True)
    add_seam_args(pj)
    add_audio_args(pj, include_override=True)
    add_upscale_args(pj, default_upscale="cpu")
    add_fps_args(pj, default_interp="dup", include_fps_pick=True)
    pj.add_argument("--mode", choices=["auto", "manual", "exact", "xfade", "cut", "dip"], default="auto",
                    help=T("Join seam strategy: auto (default), exact, xfade, cut, dip (use --manual for per-seam review)",
                           "Стратегия склейки: auto (по умолч.), exact, xfade, cut, dip (для ручного выбора используйте --manual)"))
    pj.add_argument("-i", "--interactive", action="store_true",
                    help=T("Per-seam Q&A (keeps format unless sizes/FPS differ)",
                           "Пошаговый опрос на каждом стыке"))
    pj.add_argument("--xfade-ms", type=int, default=120,
                    help=T("Crossfade duration in ms for --mode xfade (default: 120)",
                           "Длина кросс-фейда в мс для --mode xfade (по умолч. 120)"))
    pj.add_argument("--audio-only", action="store_true",
                    help=T("Calculate timeline & seams but skip video rendering and output audio only (auto-enabled for audio --out like .m4a/.wav/.mp3)",
                           "Рассчитать таймлайн и стыки без рендера видео, вывести только аудио (автоматически для .m4a/.wav/.mp3 в --out)"))
    pj.set_defaults(func=join)

    pa = sub.add_parser(
        "analyze",
        help=T("Analyze clips and preview seam decisions without encoding",
               "Анализ роликов и предпросмотр плана стыков без перекодирования"),
        description=T("Analyze clips and preview seam decisions",
                      "Анализ роликов и предпросмотр решений по стыкам"),
    )
    add_io_args(pa)
    add_interaction_args(pa)
    add_seam_args(pa)
    add_audio_args(pa, include_override=True)
    add_upscale_args(pa, default_upscale="cpu")
    add_fps_args(pa, default_interp="dup", include_fps_pick=True)
    pa.add_argument("--mode", choices=["auto", "manual", "exact", "xfade", "cut", "dip"], default="auto")
    pa.add_argument("-i", "--interactive", action="store_true")
    pa.add_argument("--xfade-ms", type=int, default=120)
    pa.add_argument("--min-gap", type=int, default=None,
                    help=T("Minimum frames between internal jumps when analyzing 1 clip",
                           "Минимальный интервал кадров между внутренними скачками (для 1 ролика)"))
    pa.set_defaults(func=analyze)

    # Определяем подкоманду даже если перед ней указан --lang <val>
    first_pos = None
    skip_next = False
    for a in argv:
        if skip_next:
            skip_next = False
            continue
        if a in ("--lang", "--input-dir", "--out", "--out-dir", "--pattern", "--comfy-url", "--comfy-input", "--cache-dir"):
            skip_next = True
            continue
        if any(a.startswith(opt + "=") for opt in ("--lang", "--input-dir", "--out", "--out-dir", "--pattern", "--comfy-url", "--comfy-input", "--cache-dir")):
            continue
        if not a.startswith("-"):
            first_pos = a
            break

    if first_pos in ("analyze", "join", "smooth", "upscale", "fps"):
        args = ap.parse_args(argv)
    elif any(a in ("-h", "--help") for a in argv):
        ap.print_help()
        print("\n" + T(
            "Note: without a subcommand, an interactive Action Dialog opens (unless -y and --out <file> are passed).",
            "Примечание: без подкоманды открывается диалог выбора действия (кроме случая с -y и --out <файл>).",
        ))
        return 0
    else:
        out_cli = None
        for idx_a, tok_a in enumerate(argv):
            if tok_a == "--out" and idx_a + 1 < len(argv):
                out_cli = argv[idx_a + 1]
            elif tok_a.startswith("--out="):
                out_cli = tok_a.split("=", 1)[1]
        has_audio_out_cli = _is_audio_output_path(out_cli)
        has_audio_only_cli = ("--audio-only" in argv)
        has_force_join = (
            any(a in ("-y", "--overwrite", "--auto") for a in argv)
            and any(a == "--out" or a.startswith("--out=") for a in argv)
        )
        if has_force_join or has_audio_out_cli or has_audio_only_cli:
            args = pj.parse_args(argv)
            args.cmd = "join"
            if has_audio_out_cli and not getattr(args, "audio_only", False):
                args.audio_only = True
                args._audio_only_auto = True
        else:
            picked_cmd, new_argv = _prompt_no_mode_action_dialog(argv, lang=lang)
            argv = new_argv
            args = ap.parse_args(argv)
            args.cmd = picked_cmd

    args.lang_resolved = lang
    set_runtime_lang(lang)
    if args.cmd == "join" and _is_audio_output_path(getattr(args, "out", None)) and not getattr(args, "audio_only", False):
        args.audio_only = True
        args._audio_only_auto = True

    # Взаимоисключение --auto и диалоговых флагов
    if getattr(args, "auto", False) and (
        getattr(args, "dialog", False)
        or getattr(args, "manual", False)
        or getattr(args, "interactive", False)
        or getattr(args, "mode", "auto") == "manual"
    ):
        ap.error(T(
            "--auto cannot be combined with --dialog, --manual, --mode manual, or -i",
            "--auto нельзя совмещать с --dialog, --manual, --mode manual или -i",
        ))

    if getattr(args, "manual", False):
        if args.cmd in ("join", "smooth"):
            args.mode = "manual"
        else:
            args.dialog = True

    args._seam_vfi_explicit = any(a == "--seam-vfi" or a.startswith("--seam-vfi=") for a in argv)
    args._dip_ms_explicit = any(a == "--dip-ms" or a.startswith("--dip-ms=") for a in argv)
    args._fps_pick_explicit = any(a == "--fps-pick" or a.startswith("--fps-pick=") for a in argv)
    args._fit_explicit = any(a == "--fit" or a.startswith("--fit=") for a in argv)
    args._crop_anchor_explicit = any(a == "--crop-anchor" or a.startswith("--crop-anchor=") for a in argv)
    args._outpaint_workflow_explicit = any(a == "--outpaint-workflow" or a.startswith("--outpaint-workflow=") for a in argv)
    args._interp_explicit = any(a == "--interp" or a.startswith("--interp=") for a in argv)
    args._fps_down_explicit = any(a == "--fps-down" or a.startswith("--fps-down=") for a in argv)
    args._rife_chunk_explicit = any(a == "--rife-chunk" or a.startswith("--rife-chunk=") for a in argv)
    args._width_explicit = any(a == "--width" or a.startswith("--width=") for a in argv)
    args._height_explicit = any(a == "--height" or a.startswith("--height=") for a in argv)
    args._fps_explicit = any(a == "--fps" or a.startswith("--fps=") for a in argv)
    args._mode_explicit = any(a == "--mode" or a.startswith("--mode=") for a in argv) or bool(getattr(args, "manual", False) and args.cmd in ("join", "smooth"))
    args._upscale_explicit = any(a == "--upscale" or a.startswith("--upscale=") for a in argv)
    args._upscale_workflow_explicit = any(a == "--upscale-workflow" or a.startswith("--upscale-workflow=") for a in argv)
    args._audio_mode_explicit = any(a == "--audio-mode" or a.startswith("--audio-mode=") for a in argv)
    args._audio_fade_ms_explicit = any(a == "--audio-fade-ms" or a.startswith("--audio-fade-ms=") for a in argv)
    args._audio_curve_explicit = any(a == "--audio-curve" or a.startswith("--audio-curve=") for a in argv)
    args._no_audio_crossfade_explicit = ("--no-audio-crossfade" in argv)

    args.user_workflow = getattr(args, "workflow", None)
    here = os.path.dirname(os.path.abspath(__file__))

    if args.cmd in ("join", "smooth", "upscale", "fps"):
        if args.comfy_input and not os.path.isdir(args.comfy_input):
            raise SystemExit(_msg(
                "--comfy-input directory not found: %s" % args.comfy_input,
                "папка --comfy-input не найдена: %s" % args.comfy_input,
            ))

    if args.cmd in ("join", "smooth"):
        if getattr(args, "seam_preset", None):
            sp_act, _, _ = sp.preset_to_choice(args.seam_preset, 24.0)
            if sp_act == "morph":
                why = morph_block_reason(args, here)
                if why:
                    raise SystemExit(_msg(
                        "--seam-preset %s unavailable: %s" % (args.seam_preset, why),
                        "--seam-preset %s невозможен: %s" % (args.seam_preset, why),
                    ))
            elif sp_act == "crossfade":
                why = vfi_crossfade_block_reason(args, here)
                if why:
                    raise SystemExit(_msg(
                        "--seam-preset %s unavailable: %s" % (args.seam_preset, why),
                        "--seam-preset %s невозможен: %s" % (args.seam_preset, why),
                    ))
        if getattr(args, "seam_override", None):
            for idx, (action, value) in parse_seam_overrides(args.seam_override).items():
                if action == "morph":
                    why = morph_block_reason(args, here)
                    if why:
                        raise SystemExit(_msg(
                            "--seam-override: morph on seam %d unavailable: %s" % (idx, why),
                            "--seam-override: морф на стыке %d невозможен: %s" % (idx, why),
                        ))
                elif action == "crossfade":
                    why = vfi_crossfade_block_reason(args, here)
                    if why:
                        raise SystemExit(_msg(
                            "--seam-override: crossfade on seam %d unavailable: %s" % (idx, why),
                            "--seam-override: crossfade на стыке %d невозможен: %s" % (idx, why),
                        ))
        if getattr(args, "audio_override", None):
            parse_audio_overrides(args.audio_override)
        if getattr(args, "seam_vfi", "none") != "none":
            if getattr(args, "mode", "auto") in ("auto", "manual"):
                tool = "crossfade" if args.seam_mode == "crossfade" else "morph"
            else:
                tool = "morph" if args.seam_mode == "morph" else "crossfade"
            if not args.workflow:
                args.workflow = os.path.join(here, SEAM_WORKFLOWS[(tool, args.seam_vfi)])
            if not os.path.exists(args.workflow):
                raise SystemExit(_msg(
                    "workflow not found: %s" % args.workflow,
                    "не найден воркфлоу: %s" % args.workflow,
                ))

    is_audio_only_cmd = (args.cmd == "join" and bool(getattr(args, "audio_only", False)))
    if not is_audio_only_cmd and args.cmd in ("join", "upscale") and getattr(args, "upscale", "cpu") == "seedvr2":
        if not getattr(args, "upscale_workflow", None):
            args.upscale_workflow = os.path.join(here, "seedvr2_upscale_offload_api.json")
        if not os.path.exists(args.upscale_workflow):
            raise SystemExit(_msg(
                "workflow not found: %s" % args.upscale_workflow,
                "не найден воркфлоу: %s" % args.upscale_workflow,
            ))

    if not is_audio_only_cmd and args.cmd in ("join", "upscale") and getattr(args, "fit", "pad") == "outpaint":
        if not getattr(args, "outpaint_workflow", None):
            off_wf = os.path.join(here, "propainter_outpaint_offload_api.json")
            args.outpaint_workflow = off_wf if os.path.exists(off_wf) else os.path.join(here, "fit_outpaint_api.json")
        if not os.path.exists(args.outpaint_workflow):
            raise SystemExit(_msg(
                "workflow not found: %s" % args.outpaint_workflow,
                "не найден воркфлоу: %s" % args.outpaint_workflow,
            ))

    if not is_audio_only_cmd and args.cmd in ("join", "fps") and getattr(args, "interp", "dup") in ("rife", "film"):
        if not getattr(args, "fps_workflow", None):
            args.fps_workflow = os.path.join(
                here, "film_fps_api.json" if args.interp == "film" else "rife_fps_api.json"
            )
        if not os.path.exists(args.fps_workflow):
            raise SystemExit(_msg(
                "workflow not found: %s" % args.fps_workflow,
                "не найден воркфлоу: %s" % args.fps_workflow,
            ))

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _sigterm_abort(_signum, _frame):
            raise KeyboardInterrupt()
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _sigterm_abort)
        except Exception:
            prev_sigterm = None
    try:
        args.func(args)
    except KeyboardInterrupt:
        comfy_cancel_job(announce=True)
        print(_msg(
            "\nAborted by user (Ctrl+C).",
            "\nПрервано пользователем (Ctrl+C).",
        ), file=sys.stderr, flush=True)
        return 130
    except ComfyUIError as exc:
        raise SystemExit(str(exc))
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
