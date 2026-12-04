#!/usr/bin/env python3
"""Отбирает эталонные примеры из media/ и генерирует сравнительные GIF в docs/ для README.md."""
import argparse
import os
import shlex
import shutil
import subprocess
import sys


def _setup_console_utf8():
    """Настройка UTF-8 вывода в консоли Windows без падения на cp1251/cp866."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _find_project_root():
    """Ищет корень репозитория с папкой media/ при запуске из корня или вложенной папки."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cwd = os.path.abspath(os.getcwd())
    for cand in (cwd, script_dir, os.path.dirname(script_dir), os.path.dirname(cwd)):
        if cand and os.path.isdir(os.path.join(cand, "media")):
            return cand
    if os.path.isfile(os.path.join(cwd, "join_clips.py")):
        return cwd
    return script_dir


def _clean_docs_dir(docs_dir):
    """Очищает содержимое docs/ без удаления самой папки (безопасно для Windows Explorer)."""
    if not os.path.isdir(docs_dir):
        return
    for entry in os.listdir(docs_dir):
        path = os.path.join(docs_dir, entry)
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.unlink(path)
        except PermissionError as exc:
            raise SystemExit(
                f"Не удалось удалить {path}: файл открыт в другой программе ({exc}). "
                "Закройте предпросмотр/плеер и повторите запуск."
            )


def _format_smooth_cmd(comfy_url, comfy_input=None, py_exe="python"):
    parts = [
        py_exe,
        "join_clips.py",
        "smooth",
        "--input", "media/OutA/out_auto_film.mp4",
        "--out", "media/OutSmooth/out_smooth.mp4",
        "--seam-vfi", "film",
        "--comfy-url", comfy_url,
    ]
    if comfy_input:
        parts.extend(["--comfy-input", comfy_input])
    parts.extend(["--log", "-y"])
    if os.name == "nt":
        return " ".join(f'"{p}"' if (" " in p or "\\" in p) else p for p in parts)
    return " ".join(shlex.quote(p) for p in parts)


# Отобранные пары и результаты (исходник относительно media/ -> имя в docs/, описание)
SELECTED_VIDEOS = [
    # Кейс A: разные разрешения (720x1310 + 720x1280) и заметный скачок движения на стыке
    ("VideoA/VideoA_1.mp4", "case_a_clip1.mp4", "Исходный клип A1 (720x1310)"),
    ("VideoA/VideoA_2.mp4", "case_a_clip2.mp4", "Исходный клип A2 (720x1280)"),
    ("OutA/out_auto_film.mp4", "case_a_before_cut.mp4", "До: резкий стык со скачком"),
    ("OutA/out_auto_smooth.mp4", "case_a_after_auto.mp4", "После: auto (адаптивный мини-морф M=6 + звук)"),
    ("OutA/out_morph_audio_crossfade.mp4", "case_a_morph_full.mp4", "Ручной длинный морф M=24 с audio crossfade"),

    # Кейс B: сдвиг камеры и низкий SSIM (мыльное растворение -> чёткий мини-морф)
    ("VideoB/VideoB_1.mp4", "case_b_clip1.mp4", "Исходный клип B1"),
    ("VideoB/VideoB_2.mp4", "case_b_clip2.mp4", "Исходный клип B2"),
    ("OutB/out_auto_film.mp4", "case_b_before_fade.mp4", "До: статичное растворение с двоением"),
    ("OutB/out_auto_smooth.mp4", "case_b_after_auto.mp4", "После: auto (адаптивный мини-морф M=6 + звук)"),

    # Кейс C: микро-дёрганье (1 px) на продолжении того же плана
    ("VideoC/VideoC_1.mp4", "case_c_clip1.mp4", "Исходный клип C1"),
    ("VideoC/VideoC_2.mp4", "case_c_clip2.mp4", "Исходный клип C2"),
    ("OutC/out_auto_film.mp4", "case_c_before_cut.mp4", "До: микро-рывок на стыке"),
    ("OutC/out_auto_smooth.mp4", "case_c_after_auto.mp4", "После: auto (мини-морф M=3, 2 кадра моста)"),

    # Кейс D: общий граничный кадр (удаление дубликата, склейка кадр в кадр)
    ("VideoD/VideoD_1.mp4", "case_d_clip1.mp4", "Исходный клип D1"),
    ("VideoD/VideoD_2.mp4", "case_d_clip2.mp4", "Исходный клип D2"),
    ("OutD/out_auto_smooth.mp4", "case_d_exact_match.mp4", "Результат: точная склейка duplicate кадр-в-кадр"),
]

# Необязательная демонстрация режима smooth (единый ролик со скрытым внутренним скачком -> плавный ролик)
OPTIONAL_SMOOTH_VIDEOS = [
    ("OutSmooth/out_smooth.mp4", "case_smooth_after.mp4", "После smooth: внутренний скачок в одном файле убран мини-морфом"),
]

# Парные GIF-превью "До | После" вокруг стыка (рендерятся прямо в GitHub README.md)
COMPARE_GIFS = [
    # (before_rel, after_rel, gif_name, start_sec, duration_sec, after_label)
    ("OutA/out_auto_film.mp4", "OutA/out_auto_smooth.mp4", "case_a_seam_compare.gif", 1.25, 1.8, "AFTER (auto)"),
    ("OutB/out_auto_film.mp4", "OutB/out_auto_smooth.mp4", "case_b_seam_compare.gif", 1.00, 1.8, "AFTER (auto)"),
    ("OutC/out_auto_film.mp4", "OutC/out_auto_smooth.mp4", "case_c_seam_compare.gif", 1.50, 1.6, "AFTER (auto)"),
]

OPTIONAL_SMOOTH_GIFS = [
    ("OutA/out_auto_film.mp4", "OutSmooth/out_smooth.mp4", "case_smooth_compare.gif", 1.25, 1.8, "AFTER (smooth)"),
]


def make_compare_gif(before_path, after_path, out_gif, start_sec, dur_sec, after_label="AFTER (auto)"):
    """Собирает компактный side-by-side GIF (слева До, справа После) в области стыка."""
    fc = (
        f"[0:v]trim=start={start_sec:.2f}:duration={dur_sec:.2f},setpts=PTS-STARTPTS,"
        f"scale=-2:360,pad=iw:ih+28:0:28:color=black,"
        f"drawtext=text='BEFORE':x=(w-text_w)/2:y=6:fontsize=16:fontcolor=white[l];"
        f"[1:v]trim=start={start_sec:.2f}:duration={dur_sec:.2f},setpts=PTS-STARTPTS,"
        f"scale=-2:360,pad=iw:ih+28:0:28:color=black,"
        f"drawtext=text='{after_label}':x=(w-text_w)/2:y=6:fontsize=16:fontcolor=#34d399[r];"
        f"[l][r]hstack=inputs=2,fps=15,split[s0][s1];"
        f"[s0]palettegen=max_colors=128:stats_mode=diff[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=3"
    )
    fc_nodraw = (
        f"[0:v]trim=start={start_sec:.2f}:duration={dur_sec:.2f},setpts=PTS-STARTPTS,scale=-2:360[l];"
        f"[1:v]trim=start={start_sec:.2f}:duration={dur_sec:.2f},setpts=PTS-STARTPTS,scale=-2:360[r];"
        f"[l][r]hstack=inputs=2,fps=15,split[s0][s1];"
        f"[s0]palettegen=max_colors=128:stats_mode=diff[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=3"
    )
    for graph in (fc, fc_nodraw):
        res = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", before_path, "-i", after_path,
             "-filter_complex", graph, out_gif],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if res.returncode == 0 and os.path.exists(out_gif) and os.path.getsize(out_gif) > 0:
            return True
    return False


def main():
    _setup_console_utf8()
    root = _find_project_root()
    ap = argparse.ArgumentParser(
        description="Наполнение папки docs/ отобранными примерами из media/ и генерация GIF-сравнений.",
        epilog=(
            "Примеры запуска из корня проекта:\n"
            "  python prepare_docs_media.py --clean\n"
            "  python prepare_docs_media.py --clean --generate-smooth --comfy-url http://127.0.0.1:8188\n"
            "  python prepare_docs_media.py --clean --generate-smooth --comfy-url http://127.0.0.1:8188 "
            r"--comfy-input D:\ComfyUI_Windows_portable\ComfyUI\input"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--media-dir", default=os.path.join(root, "media"), help="Путь к папке media/")
    ap.add_argument("--docs-dir", default=os.path.join(root, "docs"), help="Путь к целевой папке docs/")
    ap.add_argument(
        "--comfy-url",
        default=os.environ.get("COMFY_URL") or "http://127.0.0.1:8188",
        help="Адрес сервера ComfyUI (или env COMFY_URL, по умолчанию http://127.0.0.1:8188)",
    )
    ap.add_argument(
        "--comfy-input",
        default=os.environ.get("COMFY_INPUT") or None,
        help="Опциональная локальная папка ComfyUI/input (если не задана, загрузка идёт по HTTP)",
    )
    ap.add_argument(
        "--generate-smooth",
        action="store_true",
        help="Если media/OutSmooth/out_smooth.mp4 отсутствует, сгенерировать его через join_clips.py smooth",
    )
    ap.add_argument("--clean", action="store_true", help="Удалить прежние файлы из docs/ перед копированием")
    ap.add_argument("--no-gifs", action="store_true", help="Не создавать GIF-превью До/После")
    args = ap.parse_args()

    media_dir = os.path.abspath(args.media_dir)
    docs_dir = os.path.abspath(args.docs_dir)
    comfy_input = os.path.abspath(args.comfy_input) if args.comfy_input else None

    if comfy_input and not os.path.isdir(comfy_input):
        raise SystemExit(f"Папка --comfy-input не найдена: {comfy_input}")

    if not os.path.isdir(media_dir):
        raise SystemExit(
            f"Папка media не найдена: {media_dir}\n"
            "Запускайте скрипт из корня репозитория (где лежат join_clips.py и media/) "
            "или укажите путь вручную через --media-dir <путь>."
        )

    smooth_src = os.path.join(media_dir, "OutA", "out_auto_film.mp4")
    smooth_out = os.path.join(media_dir, "OutSmooth", "out_smooth.mp4")
    if args.generate_smooth and not os.path.isfile(smooth_out):
        join_script = os.path.join(root, "join_clips.py")
        if not os.path.isfile(join_script):
            raise SystemExit(f"Не найден join_clips.py рядом с корнем проекта: {join_script}")
        if not os.path.isfile(smooth_src):
            raise SystemExit(f"Для генерации smooth не найден исходный ролик: {smooth_src}")
        cmd = [
            sys.executable,
            join_script,
            "smooth",
            "--input", smooth_src,
            "--out", smooth_out,
            "--seam-vfi", "film",
            "--comfy-url", args.comfy_url,
        ]
        if comfy_input:
            cmd.extend(["--comfy-input", comfy_input])
        cmd.extend(["--log", "-y"])
        print("Генерация демо для smooth через ComfyUI...")
        res = subprocess.run(cmd, cwd=root)
        if res.returncode != 0:
            raise SystemExit(res.returncode)

    if args.clean:
        _clean_docs_dir(docs_dir)
    os.makedirs(docs_dir, exist_ok=True)

    print(f"Корень проекта: {root}")
    print(f"Источник media: {media_dir}")
    print(f"Папка docs:     {docs_dir}")
    print(f"ComfyUI URL:    {args.comfy_url}" + (f" | input: {comfy_input}" if comfy_input else " | HTTP /upload/image") + "\n")

    copied = []
    missing = []
    for src_rel, dst_name, desc in SELECTED_VIDEOS:
        src_path = os.path.join(media_dir, src_rel.replace("/", os.sep))
        dst_path = os.path.join(docs_dir, dst_name)
        if not os.path.isfile(src_path):
            missing.append(src_rel)
            continue
        shutil.copy2(src_path, dst_path)
        size_mb = os.path.getsize(dst_path) / (1024 * 1024)
        copied.append((dst_name, size_mb, desc))
        print(f"  + {dst_name:28s} ({size_mb:4.2f} MB) <- {src_rel}  [{desc}]")

    smooth_present = False
    for src_rel, dst_name, desc in OPTIONAL_SMOOTH_VIDEOS:
        src_path = os.path.join(media_dir, src_rel.replace("/", os.sep))
        dst_path = os.path.join(docs_dir, dst_name)
        if os.path.isfile(src_path):
            shutil.copy2(src_path, dst_path)
            size_mb = os.path.getsize(dst_path) / (1024 * 1024)
            copied.append((dst_name, size_mb, desc))
            smooth_present = True
            print(f"  + {dst_name:28s} ({size_mb:4.2f} MB) <- {src_rel}  [{desc}]")

    gifs_ok = []
    if not args.no_gifs and shutil.which("ffmpeg"):
        print("\nГенерация GIF-сравнений До / После:")
        all_gifs = list(COMPARE_GIFS)
        if smooth_present:
            all_gifs.extend(OPTIONAL_SMOOTH_GIFS)
        for b_rel, a_rel, gif_name, st, dur, label in all_gifs:
            bp = os.path.join(media_dir, b_rel.replace("/", os.sep))
            ap_file = os.path.join(media_dir, a_rel.replace("/", os.sep))
            out_gif = os.path.join(docs_dir, gif_name)
            if os.path.isfile(bp) and os.path.isfile(ap_file):
                if make_compare_gif(bp, ap_file, out_gif, st, dur, after_label=label):
                    kb = os.path.getsize(out_gif) / 1024.0
                    gifs_ok.append((gif_name, kb))
                    print(f"  + {gif_name:28s} ({kb:5.0f} KB)")
                else:
                    print(f"  ! не удалось собрать {gif_name}")
    elif not args.no_gifs:
        print("\nffmpeg не найден - GIF-превью пропущены.")

    if not smooth_present:
        hint_cmd = _format_smooth_cmd(args.comfy_url, comfy_input)
        print("\n[Совет] Демо для режима smooth (media/OutSmooth/out_smooth.mp4) ещё не сгенерировано.")
        print("  Выполните в терминале (при запущенном ComfyUI):")
        print(f"    {hint_cmd}")
        print("  Или запустите prepare_docs_media.py с флагом --generate-smooth.")

    total_mb = sum(s for _, s, _ in copied) + sum(kb / 1024.0 for _, kb in gifs_ok)
    print(f"\nГотово: {docs_dir} ({len(copied)} видео, {len(gifs_ok)} GIF, всего {total_mb:.2f} MB)")
    if missing:
        print("Отсутствуют в media/:", ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
