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
AUDIO_RATE = 48000
AUDIO_CHANNELS = "stereo"
DEFAULT_HARD_CUT_DECLICK_MS = 15
DEFAULT_EXACT_OVERLAP_S = 0.040
MAX_AUDIO_OVERLAP_S = 0.30
MORPH_MICRO_AUDIO_MAX_S = 0.22
MORPH_AMBIENT_TAIL_MAX_S = 0.15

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


def black_trim_range(path, width, height, thresh=18.0, frames=None):
    """Диапазон кадров [start, end) без чёрных "голов" и "хвостов".

    Некоторые генераторы добивают ролик чёрными кадрами (padding). Такой хвост
    попадает в финал и даёт чёрный экран на склейке - его надо убрать.

    frames - точное число кадров в ролике. Если декод отдаёт другое число
    кадров, индексы обрезки неверны и резать нельзя - возвращаем ролик целиком.
    """
    means = frame_luma(path, width, height)
    n = len(means)
    if n == 0:
        return 0, 0
    if frames is not None and n != frames:
        return 0, frames
    start = 0
    while start < n and means[start] < thresh:
        start += 1
    end = n
    while end > start and means[end - 1] < thresh:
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


def collect_clips(input_dir, files=None, pattern=None):
    if files:
        paths = list(files)
        for p in paths:
            if not os.path.isfile(p):
                raise SystemExit("файл не найден: %s" % p)
    else:
        paths = []
        for name in os.listdir(input_dir):
            full = os.path.join(input_dir, name)
            if not os.path.isfile(full):
                continue
            if os.path.splitext(name)[1].lower() not in VIDEO_EXT:
                continue
            if pattern and pattern not in name:
                continue
            paths.append(full)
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
    interp      - "dup" (дублирование кадров) или "minterpolate" (интерполяция по
                  векторам движения; применяется только при повышении fps);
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
    if interp == "minterpolate" and src_fps and src_fps < fps - 0.01:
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


def build_morph_bridge_audio(auds, base, seam, zone, fps, out, tail_cap=None, warm_lowpass=False):
    """Audio Crossfade для вставляемого морф-моста (без тишины и без щелчков).

    Для коротких мостов (<= 220 мс) плавно смыкает микро-хвосты A и B.
    Для длинного режима ambient ограничивает длину хвостов (tail_cap <= 150 мс) и смягчает
    тембр (lowpass), чтобы слова и музыка не звучали задом наперёд.
    """
    dur = zone / float(fps)
    if dur <= 0.0:
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "anullsrc=r=%d:cl=%s" % (AUDIO_RATE, AUDIO_CHANNELS),
             "-t", "0.001", "-c:a", "pcm_s16le", out])
        return out
    a_start, a_end = base[seam]
    b_start, b_end = base[seam + 1]
    max_tail = tail_cap if tail_cap is not None else dur
    wa = min(dur, max_tail, max(a_end - a_start, 0.0))
    wb = min(dur, max_tail, max(b_end - b_start, 0.0))
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    if warm_lowpass:
        fmt += ",lowpass=f=2200"
    curve = "exp" if warm_lowpass else "qsin"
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


def build_morph_stretch_audio(aud_a, seg_a_end, aud_b, seg_b_start, win_a, win_b, dur, out, curve="qsin"):
    """Растягивает хвост A и голову B вперёд (WSOLA atempo) без обратного воспроизведения.

    Длина результата строго равна win_a + dur + win_b; начало и конец сфазированы
    с прилегающими сольными сегментами A и B.
    """
    ov = min(MAX_AUDIO_OVERLAP_S, max(0.08, dur * 0.45), win_a + dur * 0.4, win_b + dur * 0.4)
    half_ext = (dur + ov) / 2.0
    out_a = win_a + half_ext
    out_b = win_b + half_ext
    r_a = max(0.25, win_a / (out_a + 0.035))
    r_b = max(0.25, win_b / (out_b + 0.035))
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    declick_tail = min(0.015, win_b * 0.25, out_b * 0.25)
    inputs = [
        "-ss", "%.6f" % max(seg_a_end - win_a, 0.0), "-t", "%.6f" % win_a, "-i", aud_a,
        "-ss", "%.6f" % seg_b_start, "-t", "%.6f" % win_b, "-i", aud_b,
    ]
    parts = [
        "[0:a]%s,%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[sa]"
        % (fmt, _atempo_chain(r_a), out_a, out_a),
    ]
    if declick_tail >= 0.005:
        inputs += [
            "-ss", "%.6f" % (seg_b_start + win_b - declick_tail), "-t", "%.6f" % declick_tail, "-i", aud_b,
        ]
        parts.append(
            "[1:a]%s,%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[sb_raw]"
            % (fmt, _atempo_chain(r_b), out_b, out_b)
        )
        parts.append("[2:a]%s,asetpts=PTS-STARTPTS[sb_end]" % fmt)
        parts.append("[sb_raw][sb_end]acrossfade=d=%.6f:c1=tri:c2=tri[sb]" % declick_tail)
    else:
        parts.append(
            "[1:a]%s,%s,apad=whole_dur=%.6f,atrim=0:%.6f,asetpts=PTS-STARTPTS[sb]"
            % (fmt, _atempo_chain(r_b), out_b, out_b)
        )
    parts.append(
        "[sa][sb]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
        % (ov, curve, curve, win_a + dur + win_b)
    )
    run(["ffmpeg", "-y", "-v", "error"] + inputs + [
        "-filter_complex", ";".join(parts), "-map", "[a]", "-c:a", "pcm_s16le", out
    ])
    return out


def build_exact_overlap_audio(aud_a, a_end, aud_b, b_start, ov, out):
    """Честный audio crossfade (30-40 мс) на exact-стыке за счёт звука отброшенного дубля B.

    Хвост A [a_end - ov .. a_end] перекрёстно сводится (tri) с отброшенным дублем
    головы B [b_start - ov .. b_start]. Итоговая длина строго равна ov, рассинхрона нет.
    """
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    run(["ffmpeg", "-y", "-v", "error",
         "-ss", "%.6f" % max(a_end - ov, 0.0), "-t", "%.6f" % ov, "-i", aud_a,
         "-ss", "%.6f" % max(b_start - ov, 0.0), "-t", "%.6f" % ov, "-i", aud_b,
         "-filter_complex", "[0:a]%s[a0];[1:a]%s[a1];[a0][a1]acrossfade=d=%.6f:c1=tri:c2=tri,atrim=0:%.6f[a]"
         % (fmt, fmt, ov, ov),
         "-map", "[a]", "-c:a", "pcm_s16le", out])
    return out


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
            if "out of memory" in (err_text or "").lower():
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
    print(_msg(
        "ComfyUI: %s | backend: %s%s | %s",
        "ComfyUI: %s | интерполятор: %s%s | %s",
    ) % (comfy_url, backend, q_tag, staging))


def prompt_comfy_cpu_fallback(args, reason):
    """При недоступном ComfyUI предупреждает об ограничениях CPU и предлагает: режим CPU или выход."""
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
        "Continue in CPU mode (FFmpeg) or abort? [c = CPU / Q = quit]: ",
        "Продолжить в режиме CPU (FFmpeg) или завершить скрипт? [c = CPU / Q = завершить]: ",
    )
    try:
        ans = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = ""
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
        return
    raise SystemExit(_msg(
        "Aborted: start ComfyUI, pass the right --comfy-url (or COMFY_URL), or omit --seam-vfi for CPU mode.",
        "Работа завершена. Запустите ComfyUI, укажите нужный --comfy-url (или COMFY_URL), либо уберите --seam-vfi для режима CPU.",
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
    except SystemExit as exc:
        prompt_comfy_cpu_fallback(args, exc)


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
    prompt = copy.deepcopy(wf)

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

    staged_files = []
    remote_a, path_a = comfy_stage_input(local_a, name_a, comfy_input=comfy_input, comfy_url=comfy_url)
    if path_a:
        staged_files.append(path_a)
    remote_b, path_b = comfy_stage_input(local_b, name_b, comfy_input=comfy_input, comfy_url=comfy_url)
    if path_b:
        staged_files.append(path_b)

    # первая нода загрузки - ролик A, вторая - ролик B
    loaders = [nid for nid, s in prompt.items() if s.get("class_type") == "VHS_LoadVideo"]
    loaders.sort(key=lambda x: int(x))
    prompt[loaders[0]]["inputs"]["video"] = remote_a
    prompt[loaders[1]]["inputs"]["video"] = remote_b
    # частоту кадров задаём свою: в воркфлоу стоит 30 fps, а ролики уже
    # приведены к целевой частоте - иначе зона посчиталась бы не с того fps
    if fps:
        for nid in loaders:
            prompt[nid]["inputs"]["force_rate"] = fps

    # длину перехода K берём из узла, который питает TransitionMask ("frames").
    # В режиме морфа (Z = M-1 вставляемых кадров моста) масок нет, поэтому
    # этот блок там ничего не меняет.
    for nid, spec in prompt.items():
        if spec.get("class_type") == "TransitionMask+":
            src = spec["inputs"].get("frames")
            if isinstance(src, list) and len(src) == 2:
                k_node = prompt.get(str(src[0]))
                if k_node and k_node.get("class_type", "").startswith("SimpleMathInt"):
                    k_node["inputs"]["value"] = seam_frames

    try:
        if multiplier:
            if not set_vfi_multiplier(prompt, multiplier):
                raise RuntimeError(_msg(
                    "failed to set VFI multiplier in workflow",
                    "не удалось задать множитель интерполятора в воркфлоу",
                ))

        out_name, out_subfolder, out_type = comfy_submit_and_wait(
            prompt, comfy_url, timeout=timeout, label="seam",
        )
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
        with open(out, "wb") as f:
            f.write(blob)
        if cache_name:
            _cache_store(cache_dir, cache_name, out)
        return out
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
    parts = []
    s = 0
    staged_chunks = []
    try:
      while True:
        e = min(s + chunk_frames - 1, n - 1)          # последний кадр чанка, включительно
        length = e - s + 1
        chunk_file = os.path.join(workdir, "chunk_%05d.mp4" % s)
        trim_video(src, chunk_file, s, length, src_fps)
        name = "%s_chunk_%05d_%05d.mp4" % (backend, s, e)
        remote_name, staged_p = comfy_stage_input(chunk_file, name, comfy_input=comfy_input, comfy_url=comfy_url)
        if staged_p:
            staged_chunks.append(staged_p)
        res = comfy_run_workflow(base_wf, comfy_url, workdir,
                                 {"video": remote_name, "force_rate": src_fps,
                                  "multiplier": multiplier, "frame_rate": out_fps,
                                  "filename_prefix": "%s_fps" % backend},
                                 timeout=timeout, tag="%s_chunk" % backend,
                                 label="%s fps %d..%d/%d" % (backend, s, e, n - 1))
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


def _default_upscale_size(src_w, src_h):
    """Целевое разрешение по умолчанию для отдельной команды upscale."""
    sw = max(16, int(src_w or 720))
    sh = max(16, int(src_h or 1280))
    min_d = min(sw, sh)
    target_min = 1080 if min_d < 1080 else 2160
    scale = float(target_min) / float(min_d)
    tw = max(16, int(round(sw * scale / 2.0)) * 2)
    th = max(16, int(round(sh * scale / 2.0)) * 2)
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
        if scale_up < 1.0:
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
        if replay:
            print(_tr(
                lang,
                "Selected single-clip pipeline: %s" % " ".join(replay),
                "Выбрано для ролика: %s" % " ".join(replay),
            ))
    return width, height, fps


def prompt_target_format(infos, args, here, lang="en"):
    """Интерактивный выбор разрешения, fit (pad/crop), FPS и --interp, если параметры роликов различаются."""
    def_w = int(args.width or infos[0].get("width") or 1280)
    def_h = int(args.height or infos[0].get("height") or 720)
    def_fps = float(pick_fps(infos, args))

    interactive_mode = (
        getattr(args, "mode", "auto") == "manual"
        or getattr(args, "interactive", False)
    )
    if len(infos) == 1:
        has_explicit_cli = (
            getattr(args, "_width_explicit", args.width is not None)
            or getattr(args, "_height_explicit", args.height is not None)
            or getattr(args, "_fps_explicit", args.fps is not None)
            or getattr(args, "_fps_pick_explicit", False)
            or getattr(args, "_interp_explicit", False)
            or getattr(args, "_upscale_explicit", False)
            or getattr(args, "_fit_explicit", False)
            or getattr(args, "_crop_anchor_explicit", False)
            or getattr(args, "_mode_explicit", False)
            or getattr(args, "_seam_vfi_explicit", False)
            or bool(getattr(args, "seam_override", None))
            or bool(getattr(args, "seam_preset", None))
        )
        if not has_explicit_cli:
            return prompt_single_clip_dialog(infos[0], args, here, lang=lang)
        return def_w, def_h, def_fps
    if not interactive_mode and getattr(args, "overwrite", False):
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

    need_res_prompt = (
        len(ordered_sizes) > 1
        and args.width is None
        and args.height is None
    )
    need_fps_prompt = (
        len(ordered_fps) > 1
        and args.fps is None
        and not getattr(args, "_fps_pick_explicit", False)
    )
    if not need_res_prompt and not need_fps_prompt:
        return def_w, def_h, def_fps

    width, height, fps = def_w, def_h, def_fps
    eof_hit = False
    prompted_any = False
    aspect_differs = False

    if need_res_prompt:
        print("")
        print(_tr(
            lang,
            "Clip resolutions differ -> choose target output resolution:",
            "Разрешения роликов различаются -> выберите итоговое разрешение:",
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
        upscale_candidates = [(rw, rh) for (rw, rh) in ordered_sizes if rw < width or rh < height]
        upscale_chosen_in_fit = False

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

        def _apply_upscale_token(tok, allow_short_nums=False):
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
            aspect_differs
            and not eof_hit
            and not getattr(args, "_fit_explicit", False)
            and not getattr(args, "_crop_anchor_explicit", False)
        ):
            def_is_stretch = (max_stretch <= 5.0)
            def_is_crop = (not def_is_stretch) and (max_loss <= 8.0)
            def_is_blur = (not def_is_stretch) and (not def_is_crop)
            def_key = "stretch" if def_is_stretch else ("center" if def_is_crop else "blur")
            show_up_section = (not getattr(args, "_upscale_explicit", False))
            print(_tr(
                lang,
                "Aspect ratios differ (pad bars up to %d px, crop ~%.1f%% / %d px, stretch ~%.1f%%) -> fit into %dx%d:"
                % (max_gap, max_loss, max_cut, max_stretch, width, height),
                "Пропорции различаются (полосы до %d px, обрезка ~%.1f%% / %d px, растяжение ~%.1f%%) -> как вписать в %dx%d:"
                % (max_gap, max_loss, max_cut, max_stretch, width, height),
            ))
            if show_up_section:
                print(_tr(lang, "  [fit - aspect handling]", "  [fit - пропорции / поля / обрезка]"))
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
                "  7) stretch            - stretch frame on CPU to %dx%d (distortion ~%.1f%%, no crop/bars)%s"
                % (width, height, max_stretch, " [default]" if def_is_stretch else ""),
                "  7) stretch            - растянуть кадр на CPU до %dx%d (искажение ~%.1f%%, без обрезки/полос)%s"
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
            upscale_candidates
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
        print(_tr(
            lang,
            "Clip FPS values differ -> choose target output FPS:",
            "Частота кадров (FPS) роликов различается -> выберите итоговый FPS:",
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

        if not eof_hit and not getattr(args, "_interp_explicit", False) and fps > min_f + 0.01:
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

    if prompted_any and not eof_hit:
        replay = []
        if need_res_prompt:
            replay.extend(["--width", str(width), "--height", str(height)])
            if aspect_differs:
                replay.extend(["--fit", args.fit])
                if args.fit == "crop":
                    replay.extend(["--crop-anchor", getattr(args, "crop_anchor", "center")])
            if getattr(args, "upscale", "cpu") != "cpu":
                replay.extend(["--upscale", args.upscale])
        if need_fps_prompt:
            replay.extend(["--fps", _format_fps_token(fps)])
            if fps > min(ordered_fps) + 0.01:
                replay.extend(["--interp", args.interp])
        if replay:
            print(_tr(
                lang,
                "Replay format choices without prompt: %s" % " ".join(replay),
                "Повторить выбор формата без вопроса: %s" % " ".join(replay),
            ))

    return width, height, fps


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
    fade = max(1, int(round(args.fade_ms / 1000.0 * fps)))
    long_fade = max(fade + 2, int(round(fade * 1.5)))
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
                    s["zone"] = long_fade
                    s["reason"] = ("тот же план (ZNCC* %s), но скачок яркости %.0f - "
                                   "растворение %d кадров"
                                   % (zncc_txt, dluma, long_fade))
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
                        cap = {"small": 3, "medium": 5, "large": 6}[jump_level]
                        mult = max(2, min(morph_mult, cap))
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
                        cap_z = {"small": 4, "medium": 8, "large": 12}[jump_level]
                        zone = max(2, min(int(getattr(args, "rife_k", 24)), cap_z))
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
            if tool == "morph":
                if morph_wf and os.path.exists(morph_wf) and comfy_ready and not no_morph:
                    wf, mult = morph_wf, morph_mult
                    zone = mult - 1
            elif tool == "crossfade":
                cf_wf = user_wf or (os.path.join(here, SEAM_WORKFLOWS[("crossfade", backend)])
                                    if backend != "none" else None)
                if cf_wf and os.path.exists(cf_wf) and comfy_ready and not no_morph:
                    wf = cf_wf
                    zone = max(2, int(getattr(args, "rife_k", 24)))
            else:                                   # tool == "auto"
                if morph_wf and os.path.exists(morph_wf) and comfy_ready and not no_morph:
                    wf, mult = morph_wf, morph_mult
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
                s["zone"] = long_fade
                s["reason"] = ("разные планы (ZNCC* %s) - %s, поэтому статичное растворение "
                               "%d кадров" % (zncc_txt, _why_morph_off(), long_fade))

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
    manual_edits = {}  # seam_index (0-based) -> token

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
                "  Controls: [Enter/a]=accept  [-/+]=shorter/longer  [n]=custom  [b]=prev  [A]=accept all  [q]=quit",
                "  Управление: [Enter/a]=принять  [-/+]=короче/длиннее  [n]=число  [b]=назад  [A]=принять все  [q]=выход",
            ))

        _render_card()

        while True:
            try:
                ans = input(_tr(
                    lang,
                    "  Choice [Enter/a, -/+, 1-5, n, b, A, q]: ",
                    "  Выбор [Enter/a, -/+, 1-5, n, b, A, q]: ",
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
    args._manual_edits = ordered_tokens
    if ordered_tokens:
        vfi_hint = ("--seam-vfi %s " % args.seam_vfi) if getattr(args, "_vfi_backend_chosen", False) else ""
        print("")
        print(_tr(lang,
                  'Replay manual choices with: %s--seam-override "%s"' % (vfi_hint, ",".join(ordered_tokens)),
                  'Повтор этих же правок без диалога: %s--seam-override "%s"' % (vfi_hint, ",".join(ordered_tokens))))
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


def build_zone_audio(auds, base, seam, zone, fps, out, seam_class="different"):
    """Звук зоны растворения: адаптивная кривая (tri/qsin) и cap окна на длинных зонах."""
    dur = zone / float(fps)
    a_end = base[seam][1]
    b_start = base[seam + 1][0]
    curve = "tri" if seam_class == "same_plan" else "qsin"
    fmt = "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS)
    if dur <= 0.42:
        run(["ffmpeg", "-y", "-v", "error",
             "-ss", "%.6f" % max(a_end - dur, 0.0), "-t", "%.6f" % dur, "-i", auds[seam],
             "-ss", "%.6f" % b_start, "-t", "%.6f" % dur, "-i", auds[seam + 1],
             "-filter_complex",
             "[0:a]%s[a0];[1:a]%s[a1];[a0][a1]acrossfade=d=%.6f:c1=%s:c2=%s,atrim=0:%.6f[a]"
             % (fmt, fmt, dur, curve, curve, dur),
             "-map", "[a]", "-c:a", "pcm_s16le", out])
        return out
    ov = min(MAX_AUDIO_OVERLAP_S, dur * 0.6)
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


def build_xfade(clips_norm, clips_aud, fps, xfade_ms, tmp, audio_crossfade=True):
    """Кросс-фейд по цепочке одним графом ffmpeg: видео - xfade, звук - acrossfade (или прямой стык)."""
    n = len(clips_norm)
    dur = xfade_ms / 1000.0
    inputs = []
    for c in clips_norm:
        inputs += ["-i", c]
    for c in clips_aud:
        inputs += ["-i", c]
    durs = [ffprobe(c)["duration"] for c in clips_norm]
    parts = []
    cur = "0:v"
    for i in range(1, n):
        offset = sum(durs[:i]) - dur * i
        nxt = "xf%d" % i
        parts.append("[%s][%d:v]xfade=transition=fade:duration=%.3f:offset=%.3f[%s]"
                     % (cur, i, dur, max(offset, 0.0), nxt))
        cur = nxt
    if n == 1:
        parts.append("[0:v]null[vout]")
        cur = "vout"
    if audio_crossfade or n == 1:
        aud_ov = min(MAX_AUDIO_OVERLAP_S, dur) if dur > 0.42 else dur
        pad_trim = max(0.0, (dur - aud_ov) / 2.0)
        for i in range(n):
            st_trim = pad_trim if (i > 0 and pad_trim > 0.0005) else 0.0
            en_trim = max(durs[i] - (pad_trim if (i < n - 1 and pad_trim > 0.0005) else 0.0), st_trim + 0.001)
            if st_trim > 0.0 or en_trim < durs[i]:
                parts.append("[%d:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS,"
                             "aresample=%d,aformat=channel_layouts=%s[a%d]"
                             % (n + i, st_trim, en_trim, AUDIO_RATE, AUDIO_CHANNELS, i))
            else:
                parts.append("[%d:a]aresample=%d,aformat=channel_layouts=%s[a%d]"
                             % (n + i, AUDIO_RATE, AUDIO_CHANNELS, i))
        acur = "a0"
        for i in range(1, n):
            nxt = "af%d" % i
            parts.append("[%s][a%d]acrossfade=d=%.3f:c1=qsin:c2=qsin[%s]" % (acur, i, aud_ov, nxt))
            acur = nxt
        if n == 1:
            parts.append("[a0]anull[aout]")
            acur = "aout"
    else:
        half = dur / 2.0
        achains = []
        for i in range(n):
            st = half if i > 0 else 0.0
            en = max(durs[i] - (half if i < n - 1 else 0.0), st + 0.001)
            parts.append("[%d:a]atrim=start=%.6f:end=%.6f,asetpts=PTS-STARTPTS,"
                         "aresample=%d,aformat=channel_layouts=%s[a%d]"
                         % (n + i, st, en, AUDIO_RATE, AUDIO_CHANNELS, i))
            achains.append("[a%d]" % i)
        parts.append("%sconcat=n=%d:v=0:a=1[aout]" % ("".join(achains), n))
        acur = "aout"
    graph = ";".join(parts)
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
                                 tmp, here, report, seam_multiplier=None, zone_frames=24, out_override=None):
    """Общий конвейер сборки видео-зон и Audio Crossfade для join и smooth."""
    audio_cf = not getattr(args, "no_audio_crossfade", False)
    report["audio_crossfade"] = audio_cf
    if args.mode in ("auto", "manual"):
        plan_seams(seams, args, fps, here)
        if not (getattr(args, "interactive", False) or args.mode == "manual"):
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
    zones = {}
    seam_full = {}
    zone_off = {}
    keep_comfy = bool(getattr(args, "keep_temp", False))
    cache_dir = resolve_cache_dir(args)
    for i in range(len(norm) - 1):
        z = seams[i]["zone"]
        if not z:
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
            continue
        if s["action"] == "vfi_morph":
            a_clip, a_aud, b_clip, b_aud = seam_inputs(norm, auds, frames, keep, i, fps, tmp)
            na = keep[i][1] - keep[i][0]
            nb = keep[i + 1][1] - keep[i + 1][0]
            if na >= z + 1 and nb >= z + 1:
                wf = s.get("workflow") or args.workflow
                mult = s.get("multiplier") or seam_multiplier
                res = run_seam_interpolation(args.comfy_url, wf, args.comfy_input,
                                             a_clip, b_clip, z, tmp,
                                             aud_a=a_aud, aud_b=b_aud, fps=fps,
                                             multiplier=mult, keep_temp=keep_comfy,
                                             cache_dir=cache_dir)
                seam_full[i] = res
                zone_off[i] = na - z
                zv = os.path.join(tmp, "zone_%02d.mp4" % i)
                trim_video(res, zv, max(na - z, 0), z, fps, width=width, height=height)
                zones[i] = zv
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

    segments = build_segments(norm, frames, seams, keep, fps, tmp, zones)
    vid = concat_files(segments, os.path.join(tmp, "video.mp4"), "video")
    report["seams"] = seams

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
    seam_fade_s = [0.0] * len(seams)
    seam_fade_curve = ["qsin"] * len(seams)
    exact_ov = {}
    morph_stretch = {}

    for i, s in enumerate(seams):
        if s["zone"]:
            if not audio_cf:
                s["audio"] = "silence" if s["action"] == "morph" else "hard_cut"
            elif s["action"] == "morph":
                dur = s["zone"] / float(fps)
                if dur <= MORPH_MICRO_AUDIO_MAX_S:
                    s["audio"] = "morph_crossfade"
                else:
                    avail_a = orig_spans[i][1] - orig_spans[i][0]
                    avail_b = orig_spans[i + 1][1] - orig_spans[i + 1][0]
                    chosen_ma = morph_audio_opt
                    if chosen_ma == "auto":
                        chosen_ma = detect_morph_audio_mode(
                            auds[i], orig_spans[i][1],
                            auds[i + 1], orig_spans[i + 1][0],
                            dur, avail_a, avail_b,
                        )
                    if chosen_ma == "stretch":
                        win_a = min(max(dur, 0.55), avail_a * 0.42)
                        win_b = min(max(dur, 0.55), avail_b * 0.42)
                        ov_est = min(MAX_AUDIO_OVERLAP_S, max(0.08, dur * 0.45))
                        half_est = (dur + ov_est) / 2.0
                        if (win_a >= 0.20 and win_b >= 0.20
                                and (win_a / (win_a + half_est)) >= 0.26
                                and (win_b / (win_b + half_est)) >= 0.26):
                            spans[i][1] -= win_a
                            spans[i + 1][0] += win_b
                            morph_stretch[i] = (win_a, win_b, orig_spans[i][1], orig_spans[i + 1][0])
                            s["audio"] = "morph_stretch"
                        else:
                            s["audio"] = "morph_ambient"
                    else:
                        s["audio"] = "morph_ambient"
            continue

        if not audio_cf:
            seam_fade_s[i] = 0.0
            s["audio"] = "hard_cut"
        elif args.mode == "dip":
            ms = custom_fade_ms if custom_fade_ms is not None else dip_ms
            seam_fade_s[i] = max(0.0, ms / 1000.0)
            s["audio"] = "dip_fade" if ms > 0 else "hard_cut"
        elif custom_fade_ms is not None:
            seam_fade_s[i] = max(0.0, custom_fade_ms / 1000.0)
            s["audio"] = "crossfade" if custom_fade_ms > 0 else "hard_cut"
        elif s.get("action") == "drop_duplicate":
            slack_b = base[i + 1][0]
            len_a = orig_spans[i][1] - orig_spans[i][0]
            ov = min(DEFAULT_EXACT_OVERLAP_S, slack_b, len_a * 0.42)
            if s.get("matched") and ov >= 0.008:
                spans[i][1] -= ov
                exact_ov[i] = (ov, orig_spans[i][1], base[i + 1][0])
                s["audio"] = "exact_crossfade"
            else:
                seam_fade_s[i] = DEFAULT_HARD_CUT_DECLICK_MS / 1000.0
                seam_fade_curve[i] = "hsin"
                s["audio"] = "declick_crossfade"
        else:
            ms = dip_ms if dip_ms_explicit else DEFAULT_HARD_CUT_DECLICK_MS
            seam_fade_s[i] = max(0.0, ms / 1000.0)
            seam_fade_curve[i] = "qsin" if dip_ms_explicit else "hsin"
            s["audio"] = "dip_crossfade" if ms > 0 else "hard_cut"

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
                use_curve = curve_in if fi >= fo else curve_out
                for k, (ps, pd, cfi, cfo) in enumerate(dip_segments(start, end, fi, fo)):
                    a = os.path.join(tmp, "aseg_%02d_%d.wav" % (i, k))
                    fade_audio(auds[i], a, ps, pd, cfi, cfo, curve=use_curve)
                    asegs.append(a)
            else:
                a = os.path.join(tmp, "aseg_%02d.wav" % i)
                trim_audio(auds[i], a, start, length)
                asegs.append(a)
        if i < len(norm) - 1 and i in exact_ov:
            ov, a_end_t, b_start_t = exact_ov[i]
            ex_path = os.path.join(tmp, "aexact_%02d.wav" % i)
            build_exact_overlap_audio(auds[i], a_end_t, auds[i + 1], b_start_t, ov, ex_path)
            asegs.append(ex_path)
        elif i < len(norm) - 1 and seams[i]["zone"]:
            zone_audio = os.path.join(tmp, "azone_%02d.wav" % i)
            z = seams[i]["zone"]
            dur = z / float(fps)
            if not audio_cf:
                if seams[i]["action"] == "morph":
                    build_silence_audio(dur, zone_audio)
                    seams[i]["audio"] = "silence"
                else:
                    build_zone_hardcut_audio(auds, base, i, z, fps, zone_audio)
                    seams[i]["audio"] = "hard_cut"
            elif seams[i]["action"] == "morph":
                if seams[i].get("audio") == "morph_stretch" and i in morph_stretch:
                    win_a, win_b, seg_a_end, seg_b_start = morph_stretch[i]
                    curve = "tri" if seams[i].get("class") == "same_plan" else "qsin"
                    build_morph_stretch_audio(
                        auds[i], seg_a_end, auds[i + 1], seg_b_start,
                        win_a, win_b, dur, zone_audio, curve=curve,
                    )
                elif seams[i].get("audio") == "morph_ambient":
                    build_morph_bridge_audio(
                        auds, base, i, z, fps, zone_audio,
                        tail_cap=MORPH_AMBIENT_TAIL_MAX_S, warm_lowpass=True,
                    )
                else:
                    build_morph_bridge_audio(auds, base, i, z, fps, zone_audio)
                    seams[i]["audio"] = "morph_crossfade"
            elif seams[i]["action"] == "vfi_morph" and ffprobe(seam_full[i]).get("has_audio"):
                off = zone_off.get(i, keep[i][1] - z)
                run(["ffmpeg", "-y", "-v", "error",
                     "-ss", "%.6f" % max(off / float(fps), 0.0),
                     "-i", seam_full[i], "-t", "%.6f" % dur, "-vn",
                     "-af", "aresample=%d,aformat=channel_layouts=%s" % (AUDIO_RATE, AUDIO_CHANNELS),
                     "-c:a", "pcm_s16le", zone_audio])
                seams[i]["audio"] = "vfi_crossfade"
            else:
                build_zone_audio(
                    auds, base, i, z, fps, zone_audio,
                    seam_class=seams[i].get("class", "different"),
                )
                seams[i]["audio"] = "crossfade_capped" if dur > 0.42 else "crossfade"
            asegs.append(zone_audio)

    aud = concat_files(asegs, os.path.join(tmp, "audio.wav"), "audio")
    target_out = os.path.abspath(out_override or args.out)
    ensure_parent_dir(target_out)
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
    elif len(infos) == 1:
        print(_msg("  no sharp internal jumps detected (clip looks smooth).",
                   "  резких внутренних скачков не найдено (ролик уже плавный)."))
    return report


def join(args):
    check_ffmpeg_tools()
    here = os.path.dirname(os.path.abspath(__file__))
    paths = collect_clips(args.input_dir, args.input, args.pattern)
    # результат не должен попасть во входные ролики: иначе при следующем прогоне
    # он соберётся в цепочку сам (и поставит лишний стык)
    try:
        out_abs = os.path.abspath(args.out)
        paths = [p for p in paths if os.path.abspath(p) != out_abs]
    except Exception:
        pass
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
    if not infos:
        raise SystemExit(_msg("no clips to join", "нечего собирать"))
    confirm_overwrite(args.out, overwrite=getattr(args, "overwrite", False))
    width, height, fps = prompt_target_format(
        infos, args, here, lang=getattr(args, "lang_resolved", "en"),
    )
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
    src_fps_list = [i.get("fps") or 0.0 for i in infos]
    if len(set(round(f, 3) for f in src_fps_list if f > 0)) > 1:
        print(_msg(
            "warning: clip FPS values differ (%s) -> target %.3f fps",
            "внимание: fps роликов различаются (%s) -> целевой %.3f fps",
        ) % (", ".join("%.3f" % f for f in src_fps_list), fps))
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
            print(_msg("  FPS interpolation method: %s", "  способ приведения fps: %s") % args.interp)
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
                         "interp": args.interp, "mode": args.mode},
              "seam_mode": args.seam_mode, "vfi_backend": args.seam_vfi,
              "clips": [], "seams": []}
    cache_dir = resolve_cache_dir(args)
    try:
        # --- нормализация (в т.ч. приведение fps)
        norm, auds, frames = [], [], []
        for i, info in enumerate(infos):
            src_fps = info.get("fps") or fps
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
                normalize_clip(src_for_norm, pre_fps_clip, eff_src_w, eff_src_h, fps, "pad",
                               frames=expected, interp="dup", src_fps=src_fps,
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
                method = "drop" if (src_fps > fps + 0.01 or fps_dropped_pre) else "keep"
            elif work_fps < fps - 0.01:
                if args.interp in ("rife", "film"):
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
            elif src_fps > fps + 0.01 or fps_dropped_pre:
                method = "drop"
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
                if interp_filter == "minterpolate" and cache_dir:
                    mi_key = json.dumps({
                        "v": 1,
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
                        print(_msg("  cache hit (minterpolate): %s" % mi_cache_name,
                                   "  кэш (minterpolate): %s" % mi_cache_name))
                        mi_hit = True
                if not mi_hit:
                    if interp_filter == "minterpolate":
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
            seams.append({"index": i, "from": infos[i]["name"],
                          "to": infos[i + 1]["name"],
                          "psnr_db": (float(res["psnr_db"]) if res["psnr_db"] is not None else None),
                          "mae": (float(res["mae"]) if res["mae"] is not None else None),
                          "matched": bool(res["matched"]), "shifted": bool(res["shifted"]),
                          "a_index": res["a_index"], "b_index": res["b_index"],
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
            if single_smooth and single_smooth_ready:
                shutil.copyfile(single_smooth_ready, final)
            else:
                final = mux(norm[0], auds[0], final)
            if single_smooth_seams is not None:
                report["seams"] = single_smooth_seams
        elif args.mode == "xfade" and not getattr(args, "interactive", False):
            tmpout = build_xfade(norm, auds, fps, args.xfade_ms, tmp, audio_crossfade=audio_cf)
            ensure_parent_dir(args.out)
            final = os.path.abspath(args.out)
            shutil.copyfile(tmpout, final)
            for s in seams:
                s["action"] = "crossfade"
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
            )
        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final)
        report["output"] = out_info
        rep_path = resolve_report_path(args.report, out_path=final)
        if rep_path:
            ensure_parent_dir(rep_path)
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
            print(_msg("report: %s" % rep_path, "отчёт: %s" % rep_path))
        print(_msg("done: %s" % final, "готово: %s" % final))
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


def smooth(args):
    """Сглаживает внутренние резкие скачки/склейки внутри ОДНОГО видеоролика."""
    check_ffmpeg_tools()
    here = os.path.dirname(os.path.abspath(__file__))
    if not args.input and args.input_dir == "clips":
        raise SystemExit(_msg(
            "smooth requires --input <video.mp4> (or --input-dir with a single clip)",
            "для режима smooth укажите --input <video.mp4> (или --input-dir с одним роликом)",
        ))
    paths = collect_clips(args.input_dir, [args.input] if isinstance(args.input, str) else args.input, args.pattern)
    if len(paths) != 1:
        raise SystemExit(_msg(
            "smooth processes a single video (%d files provided); use 'join' for multiple clips" % len(paths),
            "режим smooth работает с одним роликом (передано %d); для нескольких используйте 'join'" % len(paths),
        ))
    src_path = paths[0]
    confirm_overwrite(args.out, overwrite=getattr(args, "overwrite", False))
    ensure_comfy_ready_or_prompt_cpu(args)

    info = ffprobe(src_path)
    info["frames"] = count_frames(src_path)
    if info.get("fps"):
        info["duration"] = info["frames"] / info["fps"]

    width = getattr(args, "width", None) or info["width"]
    height = getattr(args, "height", None) or info["height"]
    fps = float(args.fps) if getattr(args, "fps", None) else float(info.get("fps") or 24.0)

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
        nv = os.path.join(tmp, "norm_full.mp4")
        sm_stats = _clip_fit_stats(info.get("width") or width, info.get("height") or height, width, height)
        sm_fit = resolve_clip_fit(args.fit, sm_stats, max_stretch=getattr(args, "max_stretch", None))
        if sm_fit == "outpaint":
            sm_fit = "pad"
        normalize_clip(info["path"], nv, width, height, fps, sm_fit,
                       frames=expected, interp="dup", src_fps=src_fps, src_range=src_range,
                       crop_anchor=getattr(args, "crop_anchor", "center"))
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
            "fps": fps, "src_size": [info.get("width"), info.get("height")],
            "src_fps": info.get("fps"), "has_audio": info["has_audio"],
            "black_trim": list(src_range) if src_range else None,
        })

        seams = detect_internal_seams(
            nv, nf, fps, target_size=(width, height), fit=args.fit,
            clip_name=info["name"], min_gap=getattr(args, "min_gap", None),
            crop_anchor=getattr(args, "crop_anchor", "center"),
        )
        print(_msg(
            "smooth scan (%s, %d frames, %.3f fps): detected %d internal jump(s)",
            "анализ ролика (%s, %d кадров, %.3f fps): найдено внутренних скачков: %d",
        ) % (info["name"], nf, fps, len(seams)))

        if not seams:
            report["audio_crossfade"] = not getattr(args, "no_audio_crossfade", False)
            ensure_parent_dir(args.out)
            final = mux(nv, na, os.path.abspath(args.out))
            print(_msg(
                "  no sharp jumps detected — output matches normalized clip.",
                "  резких скачков не обнаружено — сохранён ролик без пересборки стыков.",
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
            )

        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final)
        report["output"] = out_info
        rep_path = resolve_report_path(args.report, out_path=final)
        if rep_path:
            ensure_parent_dir(rep_path)
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
            print(_msg("report: %s" % rep_path, "отчёт: %s" % rep_path))
        print(_msg("done: %s" % final, "готово: %s" % final))
        print(_msg(
            "  %sx%s, %.3f fps, %d frames, %.2f s",
            "  %sx%s, %.3f fps, %d кадров, %.2f с",
        ) % (out_info.get("width"), out_info.get("height"), out_info.get("fps", 0),
             out_info["frames"], out_info.get("duration", 0)))
        return final
    finally:
        if not args.keep_temp:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(_msg("temp directory: %s" % tmp, "временные файлы: %s" % tmp))


def upscale(args):
    """Отдельная команда upscale: повышает разрешение одного видеоролика (SeedVR2 / cpu_cas / cpu)."""
    check_ffmpeg_tools()
    here = os.path.dirname(os.path.abspath(__file__))
    lang = getattr(args, "lang_resolved", "en")
    if not args.input and args.input_dir == "clips":
        raise SystemExit(_msg(
            "upscale requires --input <video.mp4> (or --input-dir with a single clip)",
            "для команды upscale укажите --input <video.mp4> (или --input-dir с одним роликом)",
        ))
    paths = collect_clips(args.input_dir, [args.input] if isinstance(args.input, str) else args.input, args.pattern)
    if len(paths) != 1:
        raise SystemExit(_msg(
            "upscale processes a single video (%d files provided); use 'join' for multiple clips" % len(paths),
            "команда upscale работает с одним роликом (передано %d); для нескольких используйте 'join'" % len(paths),
        ))
    src_path = paths[0]
    confirm_overwrite(args.out, overwrite=getattr(args, "overwrite", False))

    info = ffprobe(src_path)
    info["frames"] = count_frames(src_path)
    if info.get("fps"):
        info["duration"] = info["frames"] / info["fps"]
    src_w = info.get("width") or 720
    src_h = info.get("height") or 1280
    src_fps = float(info.get("fps") or 24.0)
    fps = float(args.fps) if getattr(args, "fps", None) else src_fps

    def_w, def_h = _default_upscale_size(src_w, src_h)
    w_in = getattr(args, "width", None)
    h_in = getattr(args, "height", None)
    if w_in and h_in:
        width = max(16, (int(w_in) // 2) * 2)
        height = max(16, (int(h_in) // 2) * 2)
    elif w_in:
        width = max(16, (int(w_in) // 2) * 2)
        height = max(16, int(round(src_h * (width / float(src_w)) / 2.0)) * 2)
    elif h_in:
        height = max(16, (int(h_in) // 2) * 2)
        width = max(16, int(round(src_w * (height / float(src_h)) / 2.0)) * 2)
    elif getattr(args, "overwrite", False) or not sys.stdin.isatty():
        width, height = def_w, def_h
    else:
        cand_1080 = _default_upscale_size(min(src_w, 720), min(src_h, 1280)) if min(src_w, src_h) < 1080 else (def_w, def_h)
        s1440 = 1440.0 / float(min(src_w, src_h))
        cand_1440 = (max(16, int(round(src_w * s1440 / 2.0)) * 2), max(16, int(round(src_h * s1440 / 2.0)) * 2))
        cand_2x = (max(16, int(round(src_w * 2.0 / 2.0)) * 2), max(16, int(round(src_h * 2.0 / 2.0)) * 2))
        print(_tr(
            lang,
            "Source video: %s (%dx%d, %.3f fps, %d frames) -> choose target resolution:"
            % (info["name"], src_w, src_h, src_fps, info["frames"]),
            "Исходный ролик: %s (%dx%d, %.3f fps, %d кадров) -> выберите целевое разрешение:"
            % (info["name"], src_w, src_h, src_fps, info["frames"]),
        ))
        print("  1) %dx%d (%s)" % (cand_1080[0], cand_1080[1], _tr(lang, "default", "по умолч.")))
        print("  2) %dx%d (1440p)" % cand_1440)
        print("  3) %dx%d (2x)" % cand_2x)
        while True:
            try:
                raw = input(_tr(lang, "Target WxH [1..3 or WxH, Enter=1]: ", "Целевой WxH [1..3 или WxH, Enter=1]: ")).strip()
            except EOFError:
                width, height = cand_1080
                break
            except KeyboardInterrupt:
                raise SystemExit(_tr(lang, "Aborted by user", "Прервано пользователем"))
            if raw in ("", "1"):
                width, height = cand_1080
                break
            if raw == "2":
                width, height = cand_1440
                break
            if raw == "3":
                width, height = cand_2x
                break
            parsed = _parse_wh_text(raw)
            if parsed:
                width, height, _ = parsed
                break
            print(_tr(lang, "  Enter 1..3 or WxH (e.g. 1080x1920).", "  Введите 1..3 или WxH (напр. 1080x1920)."))

    ensure_comfy_ready_or_prompt_cpu(args, needs_upscale=True)
    upscale_mode = getattr(args, "upscale", "seedvr2")
    crop_anchor = getattr(args, "crop_anchor", "center")
    fit_stats = _clip_fit_stats(src_w, src_h, width, height)
    eff_fit = resolve_clip_fit(args.fit, fit_stats, max_stretch=getattr(args, "max_stretch", None))
    if eff_fit == "outpaint" and fit_stats["pad_gap"] < 2:
        eff_fit = "pad"

    wf_upscale = getattr(args, "upscale_workflow", None) or os.path.join(
        here, "seedvr2_upscale_offload_api.json"
    )

    tmp = tempfile.mkdtemp(prefix="upscaleclip_")
    cache_dir = resolve_cache_dir(args)
    try:
        src_range = None
        duration = info.get("duration") or 0.0
        if not args.no_trim_black and src_fps > 0:
            s0, e0 = black_trim_range(info["path"], src_w, src_h, args.black_thresh, frames=info.get("frames"))
            if (s0, e0) != (0, info["frames"]):
                src_range = (s0, e0)
                duration = (e0 - s0) / src_fps
                print(_msg(
                    "  %s: black padding - trimmed %d frames at start, %d at end",
                    "  %s: чёрный padding - обрезано %d кадров в начале и %d в конце",
                ) % (info["name"], s0, info["frames"] - e0))

        rcas_val = resolve_rcas_strength(
            getattr(args, "rcas", "auto"), info["path"],
            src_w, src_h, width, height,
            backend=upscale_mode, src_range=src_range,
        )
        print(_msg(
            "upscale %s: %dx%d -> %dx%d | mode=%s | rcas=%.2f | fit=%s",
            "апскейл %s: %dx%d -> %dx%d | режим=%s | rcas=%.2f | вписывание=%s",
        ) % (info["name"], src_w, src_h, width, height, upscale_mode, rcas_val, eff_fit))

        up_fps = src_fps
        up_vid, up_w, up_h = run_upscale_clip(
            args.comfy_url, upscale_mode, wf_upscale, args.comfy_input,
            info["path"], width, height, src_w, src_h, up_fps, tmp,
            fit=eff_fit, crop_anchor=crop_anchor, rcas_strength=rcas_val,
            src_range=src_range, keep_temp=getattr(args, "keep_temp", False),
            cache_dir=cache_dir,
        )

        norm_vid = up_vid
        need_fps_conv = abs(fps - up_fps) > 0.01
        if (up_w, up_h) != (width, height) or need_fps_conv:
            if eff_fit == "outpaint" and (up_w, up_h) != (width, height):
                wf_op = getattr(args, "outpaint_workflow", None) or os.path.join(here, "propainter_outpaint_offload_api.json")
                if not os.path.exists(wf_op):
                    wf_op = os.path.join(here, "fit_outpaint_api.json")
                norm_vid = run_propainter_outpaint(
                    args.comfy_url, wf_op, args.comfy_input, up_vid,
                    width, height, up_w, up_h, up_fps, tmp,
                    keep_temp=getattr(args, "keep_temp", False), cache_dir=cache_dir,
                )
                if need_fps_conv:
                    norm_fps = os.path.join(tmp, "upscale_fps.mp4")
                    normalize_clip(norm_vid, norm_fps, width, height, fps, "pad", src_fps=up_fps, crop_anchor=crop_anchor)
                    norm_vid = norm_fps
            else:
                norm_vid = os.path.join(tmp, "upscale_fit.mp4")
                normalize_clip(up_vid, norm_vid, width, height, fps, eff_fit, src_fps=up_fps, crop_anchor=crop_anchor)

        na = os.path.join(tmp, "upscale_aud.wav")
        if src_range:
            na_full = os.path.join(tmp, "upscale_aud_raw.wav")
            extract_audio(info["path"], na_full, info.get("duration"))
            trim_audio(na_full, na, src_range[0] / src_fps, duration)
        else:
            extract_audio(info["path"], na, info.get("duration"))

        ensure_parent_dir(args.out)
        final = mux(norm_vid, na, os.path.abspath(args.out))
        out_info = ffprobe(final)
        out_info["frames"] = count_frames(final)

        report = {
            "upscale": True,
            "source": {"name": info["name"], "width": src_w, "height": src_h, "fps": src_fps, "frames": info["frames"]},
            "target": {"width": width, "height": height, "fps": fps, "fit": eff_fit, "upscale": upscale_mode, "rcas": rcas_val},
            "output": out_info,
        }
        rep_path = resolve_report_path(args.report, out_path=final)
        if rep_path:
            ensure_parent_dir(rep_path)
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=json_safe)
            print(_msg("report: %s" % rep_path, "отчёт: %s" % rep_path))
        print(_msg("done: %s" % final, "готово: %s" % final))
        print(_msg(
            "  %sx%s, %.3f fps, %d frames, %.2f s",
            "  %sx%s, %.3f fps, %d кадров, %.2f с",
        ) % (out_info.get("width"), out_info.get("height"), out_info.get("fps", 0),
             out_info["frames"], out_info.get("duration", 0)))
        return final
    finally:
        if not args.keep_temp:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(_msg("temp directory: %s" % tmp, "временные файлы: %s" % tmp))


def main(argv=None):
    # konsol Windows s kirillitsej: ne padat na neraspechatyvaemyh simvolah
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    lang = detect_cli_lang(argv)
    T = lambda en, ru: _tr(lang, en, ru)

    ap = argparse.ArgumentParser(
        description=T(
            "Smart video joining, internal jump-cut smoothing, and seam diagnostics.\n"
            "Works in pure CPU mode (FFmpeg) or with ComfyUI AI interpolation (FILM / RIFE).",
            "Умная склейка цепочки видеороликов, сглаживание скачков внутри одного файла и анализ стыков.\n"
            "Работает как полностью на CPU (FFmpeg), так и с ИИ-интерполяцией в ComfyUI (FILM / RIFE).",
        ),
        epilog=T(
            "SUBCOMMANDS (subcommand 'join' is optional):\n"
            "  join     Join multiple clips into one video (default subcommand)\n"
            "  smooth   Scan a SINGLE video for internal jump cuts and smooth them\n"
            "  upscale  Upscale a single video (SeedVR2 offload / CPU+CAS / CPU)\n"
            "  analyze  Inspect clips / seams and print a transition plan without encoding\n\n"
            "JOIN MODES (--mode):\n"
            "  auto (default)  Per-seam analysis: removes duplicate frame, hard-cuts steady continuation,\n"
            "                  applies adaptive mini-morph (M=3..6) on same-scene jumps, or morph bridge\n"
            "                  on scene cuts (uses static FFmpeg soft_fade when ComfyUI is not enabled)\n"
            "  manual          Semi-auto review (auto plan + named presets + -/+ length steps)\n                  Same as --mode auto -i; prints FPS-independent --seam-override replay\n"
            "  exact | cut | xfade | dip   Force a single fixed transition across all seams\n\n"
            "KEY OPTIONS (run '<subcommand> --help' for the full flag list):\n"
            "  --input-dir DIR | --input F...  Input folder (default: clips) or explicit clip list\n"
            "  --out FILE                      Output video path (asks before overwriting unless -y)\n"
            "  --seam-vfi {none,film,rife}     Seam VFI backend: none (CPU, default), film, or rife\n"
            "  --seam-mode {auto,morph,crossfade}  Bridge type (morph inserts Z=M-1 frames, 0 holes)\n"
            "  --seam-multiplier M             VFI multiplier M (bridge length Z = M - 1 frames)\n"
            "  --comfy-url URL                 ComfyUI address (or COMFY_URL, default: http://127.0.0.1:8188)\n"
            "  --comfy-input DIR               Optional local ComfyUI/input folder (else uploads via HTTP)\n"
            "                                  If ComfyUI is offline, offers CPU mode (with warnings) or quit\n"
            "  --no-audio-crossfade            Disable default audio crossfade across seams\n"
            "  --audio-fade-ms MS / --dip-ms   Override audio fade duration on 0-frame seams\n"
            "  --fps N / --interp {dup,minterpolate,rife,film}  Normalize target FPS\n"
            "  --width W --height H --fit {pad,crop,blur,outpaint,stretch}  Normalize resolution\n"
            "  --upscale {cpu,cpu_cas,seedvr2} [--rcas auto|F]    Upscale smaller clips\n"
            "  --log [FILE]                    Write JSON report (<out>.report.json by default)\n"
            "  --lang {auto,en,ru}             CLI language (default: auto from terminal locale)\n\n"
            "EXAMPLES:\n"
            "  python3 join_clips.py analyze --input-dir clips\n"
            "  python3 join_clips.py join --input-dir clips --out final.mp4\n"
            "  python3 join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film --log -y\n"
            "  python3 join_clips.py smooth --input video.mp4 --out smooth.mp4 --seam-vfi film --comfy-url http://127.0.0.1:8188\n"
            "  python3 join_clips.py join --input-dir clips --out final.mp4 --mode manual --log\n\n"
            "Detailed subcommand help:\n"
            "  python3 join_clips.py join --help\n"
            "  python3 join_clips.py smooth --help\n"
            "  python3 join_clips.py analyze --help",

            "ПОДКОМАНДЫ (слово 'join' можно опускать):\n"
            "  join     Склейка цепочки видеороликов в один файл (по умолчанию)\n"
            "  smooth   Поиск и сглаживание резких скачков/склеек внутри ОДНОГО видеофайла\n"
            "  upscale  Апскейл одного видеоролика (SeedVR2 offload / CPU+CAS / CPU)\n"
            "  analyze  Анализ роликов (или одного видео) и предпросмотр плана стыков без перекодирования\n\n"
            "РЕЖИМЫ СБОРКИ (--mode):\n"
            "  auto (по умолчанию)  Умный разбор каждого стыка: общий кадр удаляется (duplicate),\n"
            "                       ровный стык режется чисто (hard_cut), скачок на одном плане сглаживается\n"
            "                       мини-морфом (M=3..6), разные сцены - морф-мостом (или soft_fade на CPU)\n"
            "  manual               Полуавтомат (авто-план + пресеты + шаги -/+); то же, что --mode auto -i\n                       Печатает FPS-независимую команду повтора --seam-override\n"
            "  exact | cut | xfade | dip   Фиксированный режим для всех стыков\n\n"
            "ОСНОВНЫЕ ПАРАМЕТРЫ (полный список флагов: '<подкоманда> --help'):\n"
            "  --input-dir DIR | --input F...  Папка с роликами (по умолч. clips) или список файлов\n"
            "  --out FILE                      Итоговый файл (при наличии файла спросит перезапись; -y без запроса)\n"
            "  --seam-vfi {none,film,rife}     ИИ-интерполятор стыков: none (CPU, по умолч.), film или rife\n"
            "  --seam-mode {auto,morph,crossfade}  Тип VFI-зоны (morph вставляет мост Z=M-1 без вырезки)\n"
            "  --seam-multiplier M             Множитель интерполятора M (длина моста Z = M - 1 кадров)\n"
            "  --comfy-url URL                 Адрес ComfyUI (или COMFY_URL, по умолч. http://127.0.0.1:8188)\n"
            "  --comfy-input DIR               Опциональная папка ComfyUI/input (иначе загрузка по HTTP)\n"
            "                                  При недоступном ComfyUI предложит CPU-режим (с предупреждением) или выход\n"
            "  --no-audio-crossfade            Выключить автоматический Audio Crossfade на стыках\n"
            "  --audio-fade-ms MS / --dip-ms   Длина аудио-фейда (мс) на прямых стыках\n"
            "  --fps N / --interp {dup,minterpolate,rife,film}  Приведение разного FPS\n"
            "  --width W --height H --fit {pad,crop,blur,outpaint,stretch}  Приведение разного разрешения\n"
            "  --upscale {cpu,cpu_cas,seedvr2} [--rcas auto|F]    Апскейл меньших роликов\n"
            "  --log [FILE]                    Сохранить JSON-отчёт (<out>.report.json по умолчанию)\n"
            "  --lang {auto,en,ru}             Язык справки и диалогов (auto - по локали терминала)\n\n"
            "ПРИМЕРЫ ЗАПУСКА:\n"
            "  python join_clips.py analyze --input-dir clips\n"
            "  python join_clips.py join --input-dir clips --out final.mp4\n"
            "  python join_clips.py join --input-dir clips --out final.mp4 --seam-vfi film --log -y\n"
            "  python join_clips.py smooth --input video.mp4 --out smooth.mp4 --seam-vfi film --comfy-url http://127.0.0.1:8188\n"
            "  python join_clips.py join --input-dir clips --out final.mp4 --mode manual --log\n\n"
            "Подробная справка по конкретной подкоманде:\n"
            "  python join_clips.py join --help\n"
            "  python join_clips.py smooth --help\n"
            "  python join_clips.py analyze --help",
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

    def common(p):
        p.add_argument(
            "--lang",
            choices=["auto", "en", "ru"],
            default="auto",
            help=T(
                "CLI help and interactive prompt language (default: auto from terminal locale)",
                "Язык справки CLI и интерактива (по умолчанию auto - по локали терминала)",
            ),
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
            help=T(
                "Explicit list of clips in join order (alternative to --input-dir)",
                "Явный список роликов в порядке склейки (альтернатива --input-dir)",
            ),
        )
        p.add_argument(
            "--pattern",
            default=None,
            help=T("Substring filter for file names", "Подстрока фильтра в имени файла"),
        )
        p.add_argument(
            "--log",
            dest="report",
            nargs="?",
            const="__AUTO__",
            default=None,
            metavar="PATH",
            help=T(
                "Write JSON report only on demand (no path -> <out>.report.json / analyze.report.json)",
                "Писать JSON-отчёт только по требованию (без пути -> <out>.report.json / analyze.report.json)",
            ),
        )
        p.add_argument(
            "--match-db",
            type=float,
            default=30.0,
            help=T(
                "PSNR threshold (dB) to treat boundary frames as matching",
                "Порог PSNR (дБ), при котором граничные кадры считаются совпадающими",
            ),
        )
        p.add_argument(
            "--no-trim-black",
            action="store_true",
            help=T(
                "Do not trim black padding frames at clip start/end",
                "Не обрезать чёрные кадры в начале и в конце роликов",
            ),
        )
        p.add_argument(
            "--black-thresh",
            type=float,
            default=18.0,
            help=T(
                "Mean luma below this value counts as a black frame",
                "Средняя яркость ниже этого значения считается чёрным кадром",
            ),
        )
        p.add_argument(
            "--seam-search",
            type=int,
            default=12,
            help=T(
                "Search window (frames) for shifted matching seam frames (0 = boundary only)",
                "Окно поиска общей точки склейки в кадрах (0 - только граничные кадры)",
            ),
        )
        p.add_argument(
            "--fade-ms",
            type=int,
            default=400,
            help=T(
                "Static crossfade length in ms (auto/manual); 1.5x longer for different scenes",
                "Длина статичного растворения в мс (auto/manual); для разных планов в 1.5 раза длиннее",
            ),
        )
        p.add_argument(
            "--seam-vfi",
            choices=["none", "rife", "film"],
            default="none",
            help=T(
                "Seam VFI backend: none (no ComfyUI), rife, or film (requires ComfyUI)",
                "Интерполятор зоны стыка: none (ComfyUI не нужен), rife или film (нужен ComfyUI)",
            ),
        )
        p.add_argument(
            "--seam-mode",
            choices=["auto", "crossfade", "morph"],
            default="auto",
            help=T(
                "Seam zone type: auto (per-seam decision), crossfade (VFI crossfade), morph (frame morph)",
                "Устройство зоны стыка: auto (решение по каждому стыку), crossfade (VFI-растворение), morph (морф)",
            ),
        )
        p.add_argument(
            "--seam-multiplier",
            type=int,
            default=None,
            help=T(
                "VFI multiplier M; in morph mode inserted bridge length is Z = M - 1 frames",
                "Множитель интерполятора M; в режиме morph длина вставляемого моста Z = M - 1 кадров",
            ),
        )
        p.add_argument(
            "--no-auto-morph",
            action="store_true",
            help=T(
                "In auto mode, never call ComfyUI: use static crossfade for different scenes",
                "В режиме auto не вызывать ComfyUI: разные планы сводить статичным растворением",
            ),
        )
        p.add_argument(
            "--seam-preset",
            choices=sorted(sp.SEAM_PRESETS.keys()),
            default=None,
            help=T(
                "Apply a named seam preset across all seams by default (e.g. fade_short, fade_medium, morph_long)",
                "Применить именованный пресет ко всем стыкам по умолчанию (напр. fade_short, fade_medium, morph_long)",
            ),
        )
        p.add_argument(
            "--seam-override",
            default=None,
            metavar="SPEC",
            help=T(
                "Manual per-seam override: \"1:cut,2:fade@400ms,3:morph@M12\" or preset name \"1:fade_short\" (legacy frames supported)",
                "Ручная правка стыков: \"1:cut,2:fade@400ms,3:morph@M12\" или имя пресета \"1:fade_short\" (старый формат в кадрах тоже работает)",
            ),
        )
        p.add_argument(
            "--auto-cut",
            choices=["auto", "hard", "fade"],
            default="auto",
            help=T(
                "How to join seams of the same shot: auto (adaptive by metrics), "
                "hard (always a sharp cut), fade (always a smoothing transition)",
                "Как сводить стыки одного плана: auto (адаптивно по метрикам), "
                "hard (всегда резкий стык), fade (всегда сглаживание)",
            ),
        )
        p.add_argument(
            "--width",
            type=int,
            default=None,
            help=T("Target output width (default: first clip width)", "Целевая ширина кадра (по умолчанию как у первого ролика)"),
        )
        p.add_argument(
            "--height",
            type=int,
            default=None,
            help=T("Target output height (default: first clip height)", "Целевая высота кадра (по умолчанию как у первого ролика)"),
        )
        p.add_argument(
            "--fit",
            choices=["pad", "crop", "blur", "outpaint", "stretch"],
            default="pad",
            help=T(
                "Aspect ratio fit: pad (bars), crop (cut), blur (blurred background), outpaint (ProPainterOutpaint), or stretch (CPU Lanczos)",
                "Вписывание пропорций: pad (поля), crop (обрезка), blur (размытый фон), outpaint (ProPainterOutpaint) или stretch (растяжение CPU)",
            ),
        )
        p.add_argument(
            "--max-stretch",
            type=float,
            default=None,
            help=T(
                "Max aspect distortion %% for --fit stretch (e.g. 5.0); larger diffs fall back to crop/blur",
                "Макс. искажение (%%) для --fit stretch (напр. 5.0); при превышении откат на crop/blur",
            ),
        )
        p.add_argument(
            "--crop-anchor",
            choices=["center", "top", "bottom"],
            default="center",
            help=T(
                "Crop anchor when --fit crop: center, top (trim bottom), or bottom (trim top)",
                "Якорь обрезки при --fit crop: center, top (срезать низ) или bottom (срезать верх)",
            ),
        )
        p.add_argument(
            "--outpaint-workflow",
            default=None,
            help=T(
                "API workflow for --fit outpaint (default: propainter_outpaint_offload_api.json / fit_outpaint_api.json)",
                "API-воркфлоу для --fit outpaint (по умолчанию propainter_outpaint_offload_api.json / fit_outpaint_api.json)",
            ),
        )
        p.add_argument(
            "--upscale",
            choices=["cpu", "cpu_cas", "seedvr2"],
            default="cpu",
            help=T(
                "Upscale method for clips smaller than target (default: cpu in join, seedvr2 in upscale)",
                "Апскейл клипов меньше целевого размера (по умолч. cpu в join, seedvr2 в upscale)",
            ),
        )
        p.add_argument(
            "--rcas",
            default="auto",
            help=T(
                "RCAS/CAS sharpen strength: 'auto' (default) or float 0.0..2.0",
                "Сила резкости RCAS/CAS: 'auto' (по умолчанию) или число 0.0..2.0",
            ),
        )
        p.add_argument(
            "--upscale-workflow",
            default=None,
            help=T(
                "API workflow for --upscale seedvr2 (default: seedvr2_upscale_offload_api.json)",
                "API-воркфлоу для --upscale seedvr2 (по умолчанию seedvr2_upscale_offload_api.json)",
            ),
        )
        p.add_argument(
            "--comfy-url",
            default=os.environ.get("COMFY_URL") or "http://127.0.0.1:8188",
            help=T("ComfyUI server URL (or env COMFY_URL, default: http://127.0.0.1:8188)",
                   "Адрес сервера ComfyUI (или COMFY_URL, по умолчанию http://127.0.0.1:8188)"),
        )
        p.add_argument(
            "--comfy-input",
            default=os.environ.get("COMFY_INPUT") or None,
            help=T("Optional local ComfyUI/input path (if omitted, uploads via HTTP)",
                   "Локальная папка ComfyUI/input (необязательна: при пропуске загрузка идёт по HTTP)"),
        )
        p.add_argument(
            "--workflow",
            default=None,
            help=T(
                "Custom ComfyUI API workflow JSON (default: selected by --seam-mode/--seam-vfi)",
                "API-формат воркфлоу (по умолчанию выбирается по --seam-mode/--seam-vfi)",
            ),
        )
        p.add_argument(
            "--rife-k",
            type=int,
            default=24,
            help=T(
                "Seam zone length in frames for VFI crossfade mode (default: 24)",
                "Длина зоны перехода в кадрах для режима crossfade (по умолчанию 24)",
            ),
        )
        p.add_argument(
            "--morph-audio",
            choices=["auto", "ambient", "stretch"],
            default="auto",
            help=T(
                "Audio bridge style on long morphs (>220ms): auto (classify voice/ambient), "
                "ambient (capped soft tail <=150ms), stretch (forward WSOLA atempo)",
                "Озвучка длинных морф-мостов (>220 мс): auto (выбор по сигналу), "
                "ambient (мягкий затухающий хвост <=150 мс), stretch (растяжение вперёд через atempo)",
            ),
        )

    pa = sub.add_parser(
        "analyze",
        help=T("Analyze clips and preview seam decisions without encoding", "Только анализ роликов и предпросмотр плана стыков"),
        description=T("Analyze clips and preview seam decisions", "Анализ роликов и предпросмотр решений по стыкам"),
    )
    common(pa)
    pa.add_argument(
        "--min-gap",
        type=int,
        default=None,
        help=T("Minimum frames between internal jumps when analyzing 1 clip",
               "Минимальный интервал кадров между внутренними скачками (для 1 ролика)"),
    )
    pa.set_defaults(func=analyze)

    pj = sub.add_parser(
        "join",
        help=T("Join clips into final output video", "Собрать итоговый видеофайл"),
        description=T("Normalize and join clips into a single output file", "Нормализация и склейка роликов в один файл"),
    )
    common(pj)
    pj.add_argument(
        "--out",
        required=True,
        help=T("Output video file path", "Путь к итоговому видеофайлу"),
    )
    pj.add_argument(
        "-y", "--overwrite",
        action="store_true",
        help=T("Overwrite output file without asking", "Перезаписать выходной файл без подтверждения"),
    )
    pj.add_argument(
        "--mode",
        choices=["auto", "manual", "exact", "xfade", "cut", "dip"],
        default="auto",
        help=T(
            "Join mode: auto (default, smart per-seam), manual (Q&A), exact, xfade, cut, dip",
            "Режим склейки: auto (по умолчанию, умный по стыкам), manual (вопрос-ответ), exact, xfade, cut, dip",
        ),
    )
    pj.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help=T(
            "Interactive Q&A per seam: propose auto settings and allow switching to manual choices",
            "Интерактивный режим вопрос-ответ на каждом стыке: предлагает свои параметры или ручной выбор",
        ),
    )
    pj.add_argument(
        "--xfade-ms",
        type=int,
        default=120,
        help=T("Crossfade duration in ms for --mode xfade (default: 120)", "Длина кросс-фейда в мс для --mode xfade (по умолчанию 120)"),
    )
    pj.add_argument(
        "--dip-ms",
        type=int,
        default=60,
        help=T("Audio dip fade duration in ms for --mode dip and 0-frame cuts (default: 60)", "Длина провального кросс-фейда звука в мс для --mode dip и прямых стыков (по умолчанию 60)"),
    )
    pj.add_argument(
        "--no-audio-crossfade",
        action="store_true",
        help=T(
            "Disable automatic audio crossfade / boundary smoothing across all modes",
            "Выключить автоматический audio crossfade и сглаживание стыков звука во всех режимах",
        ),
    )
    pj.add_argument(
        "--audio-fade-ms",
        type=int,
        default=None,
        help=T(
            "Override audio fade/de-click length in ms on 0-frame seams (default: 40ms matched exact overlap, 15ms cuts, 60ms --mode dip)",
            "Длина аудио-фейда / де-клика в мс для стыков без зоны (по умолч. 40 мс на exact, 15 мс на срезах, 60 мс в --mode dip)",
        ),
    )
    pj.add_argument(
        "--fps",
        type=float,
        default=None,
        help=T("Target output FPS (default: selected by --fps-pick)", "Целевая частота кадров FPS (по умолчанию по --fps-pick)"),
    )
    pj.add_argument(
        "--keep-temp",
        action="store_true",
        help=T("Keep temporary working directory after completion", "Не удалять временную папку после сборки"),
    )

    pj.add_argument(
        "--interp",
        choices=["dup", "minterpolate", "rife", "film"],
        default="dup",
        help=T(
            "FPS conversion method: dup (frame duplication), minterpolate (CPU), rife or film (ComfyUI)",
            "Приведение fps: dup (дублирование кадров), minterpolate (CPU), rife или film (ComfyUI)",
        ),
    )
    pj.add_argument(
        "--fps-pick",
        choices=["first", "lowest", "highest"],
        default="first",
        help=T(
            "How to pick target FPS when --fps is omitted: first, lowest, highest",
            "Откуда брать целевой fps, если --fps не задан: first, lowest, highest",
        ),
    )
    pj.add_argument(
        "--rife-chunk",
        type=int,
        default=48,
        help=T("Frames per VFI chunk for --interp rife/film (film auto-caps to 32 unless specified)", "Сколько кадров отдавать в VFI за запрос (для film по умолч. 32)"),
    )
    pj.add_argument(
        "--fps-workflow",
        default=None,
        help=T("API workflow for FPS interpolation (default: rife_fps_api.json or film_fps_api.json)", "API-воркфлоу для интерполяции fps (rife_fps_api.json или film_fps_api.json)"),
    )
    pj.add_argument(
        "--cache-dir",
        default=None,
        help=T("Directory for seam & FPS interpolation cache (default: .join_clips_cache next to --out)", "Папка кэша стыков и FPS-интерполяции (по умолчанию .join_clips_cache рядом с --out)"),
    )
    pj.add_argument(
        "--no-cache",
        action="store_true",
        help=T("Disable reading/writing the seam & FPS interpolation cache", "Отключить кэш стыков и FPS-интерполяции"),
    )
    pj.set_defaults(func=join)

    ps = sub.add_parser(
        "smooth",
        help=T("Detect and smooth sharp internal jumps inside a single video",
               "Найти и сгладить резкие скачки/склейки внутри одного ролика"),
        description=T("Analyze a single video for internal jump cuts and insert smooth morph/crossfade transitions",
                      "Поиск внутренних скачков в одном видео и сглаживание их морфом или растворением"),
    )
    common(ps)
    ps.add_argument(
        "--out",
        required=True,
        help=T("Output video file path", "Путь к итоговому видеофайлу"),
    )
    ps.add_argument(
        "-y", "--overwrite",
        action="store_true",
        help=T("Overwrite output file without asking", "Перезаписать выходной файл без подтверждения"),
    )
    ps.add_argument(
        "--mode",
        choices=["auto", "manual"],
        default="auto",
        help=T("Smooth planning mode: auto (default) or manual (interactive Q&A)",
               "Режим сглаживания: auto (по умолчанию) или manual (вопрос-ответ)"),
    )
    ps.add_argument(
        "-i", "--interactive",
        action="store_true",
        help=T("Interactive Q&A for each detected jump", "Интерактивный выбор на каждом найденном скачке"),
    )
    ps.add_argument(
        "--min-gap",
        type=int,
        default=None,
        help=T("Minimum distance in frames between detected internal jumps",
               "Минимальный интервал в кадрах между соседними скачками"),
    )
    ps.add_argument(
        "--dip-ms",
        type=int,
        default=60,
        help=T("Audio dip fade duration in ms for 0-frame cuts (default: 60)",
               "Длина провального аудио-фейда в мс на прямых стыках (по умолчанию 60)"),
    )
    ps.add_argument(
        "--no-audio-crossfade",
        action="store_true",
        help=T("Disable automatic audio crossfade across detected jumps",
               "Выключить автоматический audio crossfade на сглаживаемых стыках"),
    )
    ps.add_argument(
        "--audio-fade-ms",
        type=int,
        default=None,
        help=T("Override audio fade length in ms on 0-frame seams",
               "Длина аудио-фейда в мс для стыков без зоны"),
    )
    ps.add_argument(
        "--fps",
        type=float,
        default=None,
        help=T("Target output FPS (default: keep source FPS)", "Целевой FPS (по умолчанию как у исходника)"),
    )
    ps.add_argument(
        "--keep-temp",
        action="store_true",
        help=T("Keep temporary working directory after completion", "Не удалять временную папку после сборки"),
    )
    ps.add_argument(
        "--cache-dir",
        default=None,
        help=T("Directory for seam cache (default: .join_clips_cache next to --out)", "Папка кэша стыков (по умолчанию .join_clips_cache рядом с --out)"),
    )
    ps.add_argument(
        "--no-cache",
        action="store_true",
        help=T("Disable reading/writing the seam cache", "Отключить кэш стыков"),
    )
    ps.set_defaults(func=smooth)

    pu = sub.add_parser(
        "upscale",
        help=T("Upscale a single video (SeedVR2 offload / CPU+CAS / CPU)",
               "Апскейл одного видеоролика (SeedVR2 offload / CPU+CAS / CPU)"),
        description=T("Upscale a single video with SeedVR2 offload or CPU+CAS and preserve audio",
                      "Повышение разрешения одного видео через SeedVR2 offload или CPU+CAS с сохранением звука"),
    )
    common(pu)
    pu.add_argument(
        "--out",
        required=True,
        help=T("Output video file path", "Путь к итоговому видеофайлу"),
    )
    pu.add_argument(
        "-y", "--overwrite",
        action="store_true",
        help=T("Overwrite output file without asking", "Перезаписать выходной файл без подтверждения"),
    )
    pu.add_argument(
        "--fps",
        type=float,
        default=None,
        help=T("Target output FPS (default: keep source FPS)", "Целевой FPS (по умолчанию как у исходника)"),
    )
    pu.add_argument(
        "--keep-temp",
        action="store_true",
        help=T("Keep temporary working directory after completion", "Не удалять временную папку после сборки"),
    )
    pu.add_argument(
        "--cache-dir",
        default=None,
        help=T("Directory for upscale cache (default: .join_clips_cache next to --out)", "Папка кэша (по умолчанию .join_clips_cache рядом с --out)"),
    )
    pu.add_argument(
        "--no-cache",
        action="store_true",
        help=T("Disable reading/writing the upscale cache", "Отключить кэш апскейла"),
    )
    pu.set_defaults(func=upscale)

    # Определяем подкоманду даже если перед ней указан --lang <val>
    first_pos = None
    skip_next = False
    for a in argv:
        if skip_next:
            skip_next = False
            continue
        if a == "--lang":
            skip_next = True
            continue
        if a.startswith("--lang="):
            continue
        if not a.startswith("-"):
            first_pos = a
            break

    if first_pos in ("analyze", "join", "smooth", "upscale"):
        args = ap.parse_args(argv)
    elif any(a in ("-h", "--help") for a in argv):
        ap.print_help()
        print("\n" + T(
            "Note: 'join' subcommand is optional. Run 'join_clips.py join --help' or 'smooth --help' for details.",
            "Примечание: подкоманда 'join' не обязательна. Подробности: 'join_clips.py join --help' или 'smooth --help'.",
        ))
        return 0
    else:
        # подкоманда не указана - считаем, что нужна сборка
        args = pj.parse_args(argv)
        args.cmd = "join"
    args.lang_resolved = lang
    # --seam-vfi задан явно? иначе в ручном режиме движок можно выбрать в диалоге
    args._seam_vfi_explicit = any(a == "--seam-vfi" or a.startswith("--seam-vfi=")
                                  for a in argv)
    args._dip_ms_explicit = any(a == "--dip-ms" or a.startswith("--dip-ms=")
                               for a in argv)
    args._fps_pick_explicit = any(a == "--fps-pick" or a.startswith("--fps-pick=")
                                  for a in argv)
    args._fit_explicit = any(a == "--fit" or a.startswith("--fit=")
                             for a in argv)
    args._crop_anchor_explicit = any(a == "--crop-anchor" or a.startswith("--crop-anchor=")
                                     for a in argv)
    args._outpaint_workflow_explicit = any(a == "--outpaint-workflow" or a.startswith("--outpaint-workflow=")
                                           for a in argv)
    args._interp_explicit = any(a == "--interp" or a.startswith("--interp=")
                                for a in argv)
    args._rife_chunk_explicit = any(a == "--rife-chunk" or a.startswith("--rife-chunk=")
                                    for a in argv)
    args._width_explicit = any(a == "--width" or a.startswith("--width=")
                               for a in argv)
    args._height_explicit = any(a == "--height" or a.startswith("--height=")
                                for a in argv)
    args._fps_explicit = any(a == "--fps" or a.startswith("--fps=")
                             for a in argv)
    args._mode_explicit = any(a == "--mode" or a.startswith("--mode=")
                              for a in argv)
    args._upscale_explicit = any(a == "--upscale" or a.startswith("--upscale=")
                                 for a in argv)
    args._upscale_workflow_explicit = any(a == "--upscale-workflow" or a.startswith("--upscale-workflow=")
                                          for a in argv)
    if getattr(args, "cmd", None) == "upscale" and not args._upscale_explicit:
        args.upscale = "seedvr2"
    set_runtime_lang(lang)
    args.user_workflow = getattr(args, "workflow", None)
    here = os.path.dirname(os.path.abspath(__file__))
    if args.cmd in ("join", "smooth", "upscale"):
        if args.comfy_input and not os.path.isdir(args.comfy_input):
            raise SystemExit(_msg(
                "--comfy-input directory not found: %s" % args.comfy_input,
                "папка --comfy-input не найдена: %s" % args.comfy_input,
            ))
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
        if args.seam_override:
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
        if args.seam_vfi != "none":
            if args.mode in ("auto", "manual"):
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
    if args.cmd in ("join", "upscale") and getattr(args, "upscale", "cpu") == "seedvr2":
        if not getattr(args, "upscale_workflow", None):
            args.upscale_workflow = os.path.join(here, "seedvr2_upscale_offload_api.json")
        if not os.path.exists(args.upscale_workflow):
            raise SystemExit(_msg(
                "workflow not found: %s" % args.upscale_workflow,
                "не найден воркфлоу: %s" % args.upscale_workflow,
            ))
    if args.cmd in ("join", "upscale") and getattr(args, "fit", "pad") == "outpaint":
        if not getattr(args, "outpaint_workflow", None):
            off_wf = os.path.join(here, "propainter_outpaint_offload_api.json")
            args.outpaint_workflow = off_wf if os.path.exists(off_wf) else os.path.join(here, "fit_outpaint_api.json")
        if not os.path.exists(args.outpaint_workflow):
            raise SystemExit(_msg(
                "workflow not found: %s" % args.outpaint_workflow,
                "не найден воркфлоу: %s" % args.outpaint_workflow,
            ))
    if args.cmd == "join" and args.interp in ("rife", "film"):
        if not args.fps_workflow:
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
