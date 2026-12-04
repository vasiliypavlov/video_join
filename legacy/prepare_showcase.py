#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prepare_showcase.py - автоматическая сборка showcase по материалу пользователя.

Скрипт берёт папку с роликами и папку для результата, прогоняет join_clips.py
в нескольких интересных режимах ("most wanted"), в конце - режим smooth, и
кладёт рядом с каждым итоговым файлом текстовый отчёт с ОДНОЙ командой,
которой этот результат воспроизводится.

Запуск:
  python prepare_showcase.py -i ./clips -o ./showcase \
      --comfy-url http://127.0.0.1:8188 --comfy-input /path/ComfyUI/input

Что получается в папке -o:
  auto.mp4 / auto.txt          - умная склейка (эталон)
  auto_hard.mp4 / auto_hard.txt
  auto_fade.mp4 / auto_fade.txt
  cut.mp4 / cut.txt
  xfade.mp4 / xfade.txt
  dip.mp4 / dip.txt
  exact.mp4 / exact.txt
  morph_all.mp4 / morph_all.txt    (только если ComfyUI доступен)
  smooth.mp4 / smooth.txt          (сглаживание собранного ролика)
  showcase_summary.md              - индекс для README репозитория
  reports/<вариант>.report.json    - подробный JSON-отчёт join_clips.py
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
JOIN_CLIPS = os.path.join(HERE, "join_clips.py")
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".wmv", ".flv",
             ".ts", ".mp4v", ".mpeg", ".mpg"}
try:
    import seam_presets as _sp
    MORPH_M = _sp.SHOWCASE_MORPH_M
    XFADE_MS = _sp.SHOWCASE_XFADE_MS
except ImportError:
    MORPH_M = 12          # множитель морфа для варианта morph_all (Z = M-1 кадров)
    XFADE_MS = 120
RUN_TIMEOUT = 3600   # секунд на один вариант
PROBE_TIMEOUT = 6    # секунд на проверку доступности ComfyUI
BT = chr(96)         # обратная кавычка для markdown в отчётах
PY_CMD = "python"   # как показывать команду в отчёте (копипаст для пользователя)

# id, описание, аргументы join, нужен ли ComfyUI-бэкенд
JOIN_VARIANTS = [
    ("auto", "Умная склейка: решение по каждому стыку по метрикам "
             "(ZNCC/SSIM/скачок яркости). Главный режим.",
     ["--mode", "auto"], True),
    ("auto_hard", "Та же умная склейка, но стыки одного плана режутся резко "
                  "(--auto-cut hard).",
     ["--mode", "auto", "--auto-cut", "hard"], True),
    ("auto_fade", "Та же умная склейка, но стыки одного плана всегда "
                  "сглаживаются (--auto-cut fade).",
     ["--mode", "auto", "--auto-cut", "fade"], True),
    ("cut", "Чистый резкий стык, без переходных зон (baseline).",
     ["--mode", "cut"], False),
    ("xfade", "Кросс-фейд фиксированной длины (%d мс) на каждом стыке." % XFADE_MS,
     ["--mode", "xfade", "--xfade-ms", str(XFADE_MS)], False),
    ("dip", "Резкие стыки по видео + провальный аудио-кросс-фейд 60 мс "
            "(звук без наложения, длина звука = длина видео).",
     ["--mode", "dip"], False),
    ("exact", "Склейка кадр-в-кадр там, где общий граничный кадр найден.",
     ["--mode", "exact"], False),
]


def parse_args():
    ap = argparse.ArgumentParser(
        description="Собрать showcase: прогнать join_clips.py в нескольких "
                    "режимах и положить рядом с результатом отчёт с одной "
                    "командой воспроизведения.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-i", "--input-dir", required=True,
                    help="Папка с исходными роликами / folder with source clips")
    ap.add_argument("-o", "--output-dir", required=True,
                    help="Папка для результатов showcase / output folder")
    ap.add_argument("--comfy-url", default=None,
                    help="Адрес ComfyUI (http://127.0.0.1:8188). Без него "
                         "GPU-варианты пропускаются")
    ap.add_argument("--comfy-input", default=None,
                    help="Локальная папка ComfyUI/input для стейджинга роликов")
    return ap.parse_args()


def log(msg):
    print(msg, flush=True)


def cmd_str(argv):
    """Копипастимая строка команды."""
    return " ".join(shlex.quote(a) for a in argv)


def probe_node(comfy_url, node_type):
    """Есть ли в ComfyUI нода интерполятора (так же, как проверяет join_clips.py)."""
    url = comfy_url.rstrip("/") + "/object_info/" + urllib.parse.quote(node_type)
    try:
        with urllib.request.urlopen(url, timeout=PROBE_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None
    if isinstance(data, dict) and data.get(node_type):
        return data
    return None


def detect_backend(comfy_url):
    """Какой движок интерполяции доступен в ComfyUI: 'film', 'rife' или None."""
    if not comfy_url:
        return None, "не задан --comfy-url"
    if probe_node(comfy_url, "FILM VFI"):
        return "film", "ComfyUI доступен, движок FILM"
    if probe_node(comfy_url, "RIFE VFI"):
        return "rife", "ComfyUI доступен, движок RIFE"
    try:
        urllib.request.urlopen(comfy_url.rstrip("/") + "/object_info", timeout=PROBE_TIMEOUT).close()
    except Exception as exc:
        return None, "ComfyUI недоступен (%s)" % (exc,)
    return None, "ComfyUI доступен, но нет ноды интерполятора (FILM/RIFE)"


def run_variant(argv, timeout=RUN_TIMEOUT):
    cmd = [sys.executable, JOIN_CLIPS] + argv
    log("  $ " + cmd_str([PY_CMD, JOIN_CLIPS] + argv))
    started = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=timeout)
        rc, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        rc, out, err = None, "", "timeout after %d s" % timeout
    took = time.time() - started
    tail = [ln for ln in ((out or "") + "\n" + (err or "")).splitlines() if ln.strip()]
    log("    -> rc=%s, %.1f s%s" % (rc, took, "" if rc == 0 else " (ошибка)"))
    return {"rc": rc, "stdout": out, "stderr": err, "tail": tail[-6:], "seconds": took}


def read_report(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def fmt_size(nbytes):
    """Размер файла для отчёта: КБ или МБ."""
    if nbytes >= 1048576:
        return "%.1f МБ" % (nbytes / 1048576.0)
    return "%d КБ" % int(round(nbytes / 1024.0))


def fmt_output(rep):
    """Строка с кадрами/длительностью/размером из JSON-отчёта."""
    out = (rep or {}).get("output") or {}
    if not out:
        return "?"
    frames = out.get("frames")
    dur = out.get("duration")
    fps = out.get("fps")
    bits = []
    if frames is not None:
        bits.append("%s кадров" % frames)
    if dur is not None:
        bits.append("%.2f с" % dur)
    if fps is not None:
        bits.append("%.3f fps" % fps)
    bits.append("%sx%s" % (out.get("width"), out.get("height")))
    return ", ".join(bits)


def fmt_seams(rep, limit=12):
    seams = (rep or {}).get("seams") or []
    if not seams:
        return []
    lines = []
    for s in seams[:limit]:
        audio = s.get("audio")
        lines.append("    %s -> %s: %s (зона %s%s)" % (
            s.get("from"), s.get("to"), s.get("action"), s.get("zone"),
            ", звук: %s" % audio if audio else ""))
    if len(seams) > limit:
        lines.append("    ... и ещё %d стыков" % (len(seams) - limit))
    return lines


def write_variant_report(path, title, purpose, out_file, cmd_line, run, rep):
    """Текстовый отчёт рядом с видео: ровно одна команда воспроизведения."""
    ok = run.get("rc") == 0
    lines = []
    lines.append("Showcase / showcase")
    lines.append("=" * 40)
    lines.append("")
    lines.append("Вариант: %s" % title)
    lines.append("Что показывает: %s" % purpose)
    lines.append("Файл: %s" % out_file)
    if ok:
        lines.append("Результат: OK - %s" % fmt_output(rep))
    else:
        lines.append("Результат: ОШИБКА (код возврата %s)" % run.get("rc"))
    seam_lines = fmt_seams(rep)
    if seam_lines:
        lines.append("Стыки:")
        lines.extend(seam_lines)
    lines.append("")
    lines.append("ОДНА КОМАНДА / ONE COMMAND")
    lines.append("-" * 40)
    lines.append(cmd_line)
    lines.append("")
    if not ok and run.get("tail"):
        lines.append("Последние строки вывода:")
        lines.extend(run["tail"])
        lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return ok


def build_summary(path, in_dir, out_dir, backend_note, rows):
    now = time.strftime("%Y-%m-%d %H:%M")
    lines = []
    lines.append("# Showcase")
    lines.append("")
    lines.append("Источник: %s%s%s  " % (BT, in_dir, BT))
    lines.append("Собрано: %s  " % now)
    lines.append("ComfyUI: %s" % backend_note)
    lines.append("")
    lines.append("| Вариант | Файл | Кадров | Длительность | Размер | Статус |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        out = (r.get("report") or {}).get("output") or {}
        lines.append("| %s | %s%s%s | %s | %s | %s | %s |" % (
            r["id"], BT, os.path.basename(r["out_file"]), BT,
            out.get("frames", "-"),
            ("%.2f s" % out["duration"]) if out.get("duration") is not None else "-",
            r.get("size", "-"),
            "OK" if r["ok"] else "ошибка"))
    lines.append("")
    lines.append("## Команды")
    lines.append("")
    for r in rows:
        lines.append("### %s" % r["id"])
        lines.append("")
        lines.append("%s%s%s" % (BT, r["cmd_line"], BT))
        lines.append("")
        if r.get("report_path"):
            lines.append("Подробности сборки: %s%s%s" % (
                BT, os.path.relpath(r["report_path"], out_dir), BT))
            lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    args = parse_args()
    in_dir = os.path.abspath(args.input_dir)
    out_dir = os.path.abspath(args.output_dir)

    if not os.path.isdir(in_dir):
        raise SystemExit("Папка с роликами не найдена: %s" % in_dir)
    clips = [os.path.join(in_dir, n) for n in sorted(os.listdir(in_dir))
             if os.path.isfile(os.path.join(in_dir, n))
             and os.path.splitext(n)[1].lower() in VIDEO_EXT]
    if not clips:
        raise SystemExit("В папке нет видеофайлов: %s" % in_dir)
    # результат не должен оказаться среди исходников - иначе он попадёт
    # во входные ролики следующего прогона и соберётся в цепочку сам
    if os.path.commonpath([in_dir, out_dir]) == in_dir:
        raise SystemExit("Папка результатов (%s) не должна быть внутри папки "
                         "исходников (%s)" % (out_dir, in_dir))
    if args.comfy_input and not os.path.isdir(args.comfy_input):
        raise SystemExit("Папка --comfy-input не найдена: %s" % args.comfy_input)
    os.makedirs(out_dir, exist_ok=True)
    reports_dir = os.path.join(out_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    backend, backend_note = detect_backend(args.comfy_url)
    log("Исходники: %s (%d роликов)" % (in_dir, len(clips)))
    log("Результаты: %s" % out_dir)
    log("ComfyUI: %s" % backend_note)

    comfy_args = []
    if args.comfy_url:
        comfy_args += ["--comfy-url", args.comfy_url]
    if args.comfy_input:
        comfy_args += ["--comfy-input", args.comfy_input]

    rows = []
    auto_out = None
    seam_count = None

    def add(vid, purpose, argv):
        out_file = os.path.join(out_dir, vid + ".mp4")
        report_path = os.path.join(reports_dir, vid + ".report.json")
        full = list(argv) + ["-y", "--log", report_path]
        cmd_line = cmd_str([PY_CMD, JOIN_CLIPS] + full)
        run = run_variant(full)
        rep = read_report(report_path)
        ok = run.get("rc") == 0 and os.path.isfile(out_file)
        write_variant_report(os.path.join(out_dir, vid + ".txt"), vid, purpose,
                             out_file, cmd_line, run, rep)
        size = "-"
        if ok:
            try:
                size = fmt_size(os.path.getsize(out_file))
            except OSError:
                size = "-"
        rows.append({"id": vid, "purpose": purpose, "out_file": out_file,
                     "cmd_line": cmd_line, "run": run, "report": rep, "ok": ok,
                     "size": size, "report_path": report_path})
        log("    %s: %s" % (vid, "OK" if ok else "ошибка"))
        return ok, out_file, rep

    # --- 1. умная склейка и её варианты
    for vid, purpose, vargs, need_backend in JOIN_VARIANTS:
        extra = list(vargs)
        if need_backend and backend:
            extra += ["--seam-vfi", backend]
        argv = ["join", "--input-dir", in_dir, "--out", os.path.join(out_dir, vid + ".mp4")]
        argv += extra + comfy_args
        ok, out_file, rep = add(vid, purpose, argv)
        if vid == "auto":
            auto_out = out_file if ok else None
            if rep:
                seam_count = len(rep.get("seams") or [])

    # --- 2. все стыки через AI-морф (нужен ComfyUI)
    if backend and seam_count:
        spec = ",".join("%d:morph:%d" % (i + 1, MORPH_M) for i in range(seam_count))
        purpose = ("Все %d стыков через AI-морф (%s): между последним кадром A "
                   "и первым кадром B вставляется мост, исходные кадры не "
                   "вырезаются." % (seam_count, backend))
        argv = ["join", "--input-dir", in_dir,
                "--out", os.path.join(out_dir, "morph_all.mp4"),
                "--mode", "auto", "--seam-vfi", backend,
                "--seam-override", spec] + comfy_args
        add("morph_all", purpose, argv)
    elif not backend:
        log("morph_all: пропущен (%s)" % backend_note)

    # --- 3. в конце - smooth по собранному ролику
    smooth_src = auto_out or clips[0]
    if auto_out:
        purpose = ("Сглаживание внутренних резких скачков уже собранного ролика "
                   "(тот же материал, второй проход).")
    else:
        purpose = ("Сглаживание внутренних резких скачков внутри одного ролика "
                   "(эталонная сборка не удалась, взят первый исходник).")
    argv = ["smooth", "--input", smooth_src,
            "--out", os.path.join(out_dir, "smooth.mp4")]
    if backend:
        argv += ["--seam-vfi", backend]
    argv += comfy_args
    add("smooth", purpose, argv)

    build_summary(os.path.join(out_dir, "showcase_summary.md"),
                  in_dir, out_dir, backend_note, rows)

    ok_count = sum(1 for r in rows if r["ok"])
    log("")
    log("Готово: %d/%d вариантов собрано, отчёты в %s" % (ok_count, len(rows), out_dir))
    log("Индекс: %s" % os.path.join(out_dir, "showcase_summary.md"))
    return 0 if ok_count else 1


if __name__ == "__main__":
    sys.exit(main())
