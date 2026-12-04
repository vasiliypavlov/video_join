#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Тест патча RIFE VFI.

Часть 1 (всегда выполняется, нужен только numpy)
    Сравнивается инкрементальная сборка из rife_assembly.py с точной копией
    алгоритма штатной ноды: список промежуточных кадров + склейка в один ряд.
    Кадры должны совпасть побайтово - и по порядку, и по значениям.

Часть 2 (если найден каталог с ComfyUI-Frame-Interpolation)
    Патч применяется к копии ноды, проверяется компиляция, наличие маркера,
    идемпотентность и откат.

Запуск:
    python3 test_patch_rife.py
    python3 test_patch_rife.py --node-dir /путь/к/ComfyUI-Frame-Interpolation
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

from rife_assembly import Assembler, build_plan, buffer_shape, expected_frame_count

PATCHER = os.path.join(HERE, "patch_rife_node.py")
MODULE = os.path.join(HERE, "rife_assembly.py")

errors = []


def check(cond, msg):
    if cond:
        print("  OK   %s" % msg)
    else:
        print("  FAIL %s" % msg)
        errors.append(msg)


# --------------------------------------------------------------------------
# Эталон: алгоритм штатной ноды (список промежуточных кадров + склейка)
# --------------------------------------------------------------------------
def mid_frame(pair_idx, step, h, w):
    """Детерминированный "промежуточный" кадр: в нём закодированы пара и шаг."""
    val = np.zeros((h, w, 3), dtype=np.float32)
    val[..., 0] = pair_idx + 1
    val[..., 1] = step + 1
    val[..., 2] = (pair_idx * 10 + step) % 251
    return val


def original_frame(idx, h, w):
    val = np.zeros((h, w, 3), dtype=np.float32)
    val[..., 0] = 100 + idx
    val[..., 1] = 200 + idx
    return val


def upstream_assemble(frames, multipliers, skipped, h, w):
    """Сборка так, как она сделана в штатной ноде RIFE VFI."""
    n_pairs = len(frames) - 1
    results = {i: [] for i in range(n_pairs)}
    for i in range(n_pairs):
        if i in skipped:
            continue
        m = multipliers[i]
        for step in range(1, m):
            results[i].append(mid_frame(i, step, h, w))
    output = []
    for i in range(n_pairs):
        output.append(frames[i])
        output.extend(results[i])
    output.append(frames[-1])
    return np.stack(output)


def patched_assemble(frames, multipliers, skipped, h, w):
    """Сборка патчем: один ряд, заполняется по мере расчёта."""
    n_pairs = len(frames) - 1
    plan = build_plan(n_pairs, multipliers, skipped)
    buf = np.zeros(buffer_shape(plan, h, w, 3), dtype=np.float32)
    asm = Assembler(buf, plan)
    # порядок задач ноды: пары по порядку, шаги по порядку
    for pair_idx in range(n_pairs):
        if pair_idx in skipped:
            continue
        for step in range(1, multipliers[pair_idx]):
            asm.ensure_originals(pair_idx + 1, frames)
            asm.write_middle(pair_idx, step, mid_frame(pair_idx, step, h, w))
    asm.finish(frames)
    return buf


def part1():
    print("=== часть 1: сборка кадров (numpy, без torch) ===")
    h, w = 4, 6
    cases = [
        ("5 кадров, множитель 2", 5, [2], set()),
        ("7 кадров, множитель 3", 7, [3], set()),
        ("4 кадра, множитель 1", 4, [1], set()),
        ("6 кадров, множитель 2, пропущены пары 1 и 3", 6, [2], {1, 3}),
        ("4 кадра, разные множители 2/3/2", 4, [2, 3, 2], set()),
        ("10 кадров, множитель 4, пропущена последняя пара", 10, [4], {8}),
    ]
    for title, n, mult, skipped in cases:
        frames = [original_frame(i, h, w) for i in range(n)]
        multipliers = [mult[i % len(mult)] for i in range(n - 1)]
        ref = upstream_assemble(frames, multipliers, skipped, h, w)
        got = patched_assemble(frames, multipliers, skipped, h, w)
        same = ref.shape == got.shape and np.array_equal(ref, got)
        check(same, "%s: ряды совпадают (%d кадров)" % (title, got.shape[0]))

    # контракт числа кадров
    for n, m in ((5, 2), (7, 3), (48, 2), (300, 2)):
        frames = [original_frame(i, h, w) for i in range(n)]
        multipliers = [m] * (n - 1)
        got = patched_assemble(frames, multipliers, set(), h, w)
        check(got.shape[0] == expected_frame_count(n, m),
              "контракт: из %d кадров при M=%d получается %d (ожидалось %d)"
              % (n, m, got.shape[0], expected_frame_count(n, m)))

    # раскладка: исходный кадр i стоит на позиции i*M, промежуточный - на i*M+шаг
    n, m = 6, 3
    frames = [original_frame(i, h, w) for i in range(n)]
    got = patched_assemble(frames, [m] * (n - 1), set(), h, w)
    ok = True
    for i in range(n - 1):
        ok = ok and np.array_equal(got[i * m], frames[i])
        for step in range(1, m):
            ok = ok and np.array_equal(got[i * m + step], mid_frame(i, step, h, w))
    ok = ok and np.array_equal(got[(n - 1) * m], frames[-1])
    check(ok, "раскладка: f(i) на позиции i*M, промежуточный на i*M+шаг")

    # все промежуточные кадры на месте и ничего лишнего
    ok = True
    for pos in range(got.shape[0]):
        r, g, b = got[pos, 0, 0]
        if r == 100 + pos // m and g == 200 + pos // m:
            ok = ok and (pos % m == 0)      # исходный кадр
        else:
            ok = ok and (b < 251)          # промежуточный
    check(ok, "все позиции ряда заполнены осмысленными кадрами")


def find_node_dir(explicit):
    cands = []
    if explicit:
        cands.append(explicit)
    env = os.environ.get("COMFYUI_FRAME_INTERPOLATION_DIR")
    if env:
        cands.append(env)
    cands += [
        os.path.expanduser("~/ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation"),
        os.path.expanduser("~/ComfyUI_Windows_portable/ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation"),
    ]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "vfi_models", "rife", "__init__.py")):
            return os.path.abspath(c)
    return None


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def part2(node_dir):
    print()
    print("=== часть 2: патч ноды (%s) ===" % node_dir)
    tmp = tempfile.mkdtemp(prefix="rife_patch_")
    try:
        dst = os.path.join(tmp, "ComfyUI-Frame-Interpolation")
        shutil.copytree(node_dir, dst)
        target = os.path.join(dst, "vfi_models", "rife", "__init__.py")
        # копию приводим к исходному виду: нода в каталоге могла быть уже пропатчена
        subprocess.run([sys.executable, PATCHER, "--revert", dst],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        check("PATCH(video_join)" not in open(target, encoding="utf-8").read(),
              "исходная копия ноды без патча")
        orig_md5 = md5(target)

        r = subprocess.run([sys.executable, PATCHER, dst], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        check(r.returncode == 0, "патч применён без ошибок")
        check("патч применён" in r.stdout.decode("utf-8", "replace"),
              "патчер отчитался об успехе")

        text = open(target, encoding="utf-8").read()
        check("PATCH(video_join)" in text, "маркер патча в файле ноды")
        check("out_dtype" in text, "виджет out_dtype добавлен")
        check('"out_dtype": (["float32", "float16"]' in text, "out_dtype: float32/float16")
        check("from .rife_assembly import" in text, "импорт модуля сборки")
        for keep in ("torch.inference_mode()", "soft_empty_cache()", "interpolation_model(",
                     "tasks_remaining_per_pair", "clear_cache_after_n_frames",
                     "_model_cache", "batch_size", "scale_list"):
            check(keep in text, "сохранено: %s" % keep)
        check("torch.cat(output_frames)" not in text, "убрана склейка через torch.cat")
        check("results[pair_idx]" not in text, "убран словарь промежуточных кадров")

        module_dst = os.path.join(dst, "vfi_models", "rife", "rife_assembly.py")
        check(os.path.isfile(module_dst), "модуль rife_assembly.py скопирован в ноду")
        if os.path.isfile(module_dst):
            check(md5(module_dst) == md5(MODULE),
                  "модуль в ноде идентичен модулю из пакета")

        r = subprocess.run([sys.executable, "-m", "py_compile", target],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        check(r.returncode == 0, "пропатченная нода компилируется")

        patched_md5 = md5(target)
        r = subprocess.run([sys.executable, PATCHER, dst], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        check(r.returncode == 0 and md5(target) == patched_md5,
              "повторный запуск ничего не меняет (идемпотентность)")

        r = subprocess.run([sys.executable, PATCHER, "--check", dst],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        check(r.returncode == 0 and "патч применён" in r.stdout.decode("utf-8", "replace"),
              "--check сообщает, что патч применён")

        r = subprocess.run([sys.executable, PATCHER, "--revert", dst],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        check(r.returncode == 0 and md5(target) == orig_md5,
              "--revert возвращает исходный файл ноды")
        check(not os.path.isfile(os.path.join(dst, "vfi_models", "rife", "rife_assembly.py")),
              "--revert убирает добавленный модуль")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-dir", help="каталог ComfyUI-Frame-Interpolation")
    args = ap.parse_args()

    part1()
    node_dir = find_node_dir(args.node_dir)
    if node_dir:
        part2(node_dir)
    else:
        print()
        print("=== часть 2: пропущена - не найден ComfyUI-Frame-Interpolation ===")
        print("  укажите каталог: python3 test_patch_rife.py --node-dir <путь>")

    print()
    if errors:
        print("ОШИБОК: %d" % len(errors))
        for e in errors:
            print("  - %s" % e)
        return 1
    print("все проверки пройдены")
    return 0


if __name__ == "__main__":
    sys.exit(main())
