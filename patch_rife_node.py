#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_rife_node.py - патч ноды RIFE VFI (ComfyUI-Frame-Interpolation).

Что делает патч
---------------
1. Инкрементальная сборка кадров. Штатная нода держала в RAM сразу четыре
   полных копии: nchw-копию входа, список всех промежуточных кадров, результат
   torch.cat и ещё одну копию при переводе nchw -> nhwc. Для 600 кадров 1080p
   это около 19 ГБ, и ComfyUI падал с OOM. Патч выделяет готовый ряд один раз
   и заполняет его по мере расчёта - промежуточный кадр сразу попадает на своё
   место. Порядок и число кадров на выходе не меняются: тот же контракт
   (n-1)*M+1 и та же раскладка кадров.
2. Виджет out_dtype: float32 (по умолчанию, совместимо со всеми нодами) или
   float16 - готовый ряд занимает вдвое меньше RAM.

Использование
-------------
    python3 patch_rife_node.py /путь/к/ComfyUI
    python3 patch_rife_node.py --check /путь/к/ComfyUI
    python3 patch_rife_node.py --revert /путь/к/ComfyUI

Патч идемпотентен: повторный запуск ничего не меняет. Исходный файл ноды
сохраняется рядом как __init__.py.orig, откат - через --revert.

Ноды сторонние, поэтому патч применяется к их копии в custom_nodes и никогда
не меняет файлы пакета ComfyUI-Frame-Interpolation в исходном виде.
"""
import argparse
import os
import py_compile
import shutil
import sys

MARKER = "PATCH(video_join)"
HERE = os.path.dirname(os.path.abspath(__file__))
NODE_REL = os.path.join("vfi_models", "rife")
TARGET_NAME = "__init__.py"
MODULE_NAME = "rife_assembly.py"
BACKUP_NAME = "__init__.py.orig"

NEW_BODY = '''        # === PATCH(video_join): инкрементальная сборка кадров ==================
        # Штатная реализация держала в RAM сразу четыре полных ряда: копию входа
        # (nchw), список всех промежуточных кадров, копию готового ряда (torch.cat)
        # и ещё одну копию при переводе nchw -> nhwc. Для 600 кадров 1080p это
        # около 19 ГБ, и ComfyUI падал с OOM.
        # Здесь ряд выделяется один раз и заполняется по мере расчёта: очередной
        # промежуточный кадр сразу попадает на своё место.
        src_frames = frames[..., :3]              # (N,H,W,3) - вид, без копии
        n_frames = int(src_frames.shape[0])
        if n_frames < 2:
            return (postprocess_frames(preprocess_frames(src_frames)),)
        height = int(src_frames.shape[1])
        width = int(src_frames.shape[2])
        # =======================================================================

        # Normalise multiplier to a per-pair list
        n_pairs = n_frames - 1
        if isinstance(multiplier, int):
            multipliers = [int(multiplier)] * n_pairs
        else:
            multipliers = list(map(int, multiplier))
            multipliers += [2] * (n_pairs - len(multipliers))

         #  4.26 scale_list
        if arch_ver == "4.26":
            scale_list = [16 / scale_factor, 8 / scale_factor, 4 / scale_factor, 2 / scale_factor, 1 / scale_factor]
        else:
            scale_list = [8 / scale_factor, 4 / scale_factor, 2 / scale_factor, 1 / scale_factor]

        # Build a flat list of all (pair_idx, timestep) tasks, skipping excluded pairs.
        # Each task produces exactly one intermediate frame.
        tasks = []
        tasks_remaining_per_pair = {}
        skipped_pairs = set()
        for pair_idx in range(n_pairs):
            if optional_interpolation_states is not None and optional_interpolation_states.is_frame_skipped(pair_idx):
                tasks_remaining_per_pair[pair_idx] = 0
                skipped_pairs.add(pair_idx)
                continue
            m = multipliers[pair_idx]
            n_steps = max(m - 1, 0)
            tasks_remaining_per_pair[pair_idx] = n_steps
            for step in range(1, m):
                tasks.append((pair_idx, step / m, step))

        # PATCH(video_join): план раскладки кадров и один буфер на весь результат
        plan = build_plan(n_pairs, multipliers, skipped_pairs)
        out_tensor = torch.empty(buffer_shape(plan, height, width, 3),
                                 dtype=OUT_DTYPE_MAP.get(out_dtype, torch.float32),
                                 device="cpu")
        assembler = Assembler(out_tensor, plan)

        frames_processed_since_cache_clear = 0
        pos = 0

        # Opt 5: inference_mode disables autograd tracking entirely - lower overhead than no_grad().
        # Opt 7: process batch_size tasks per GPU call. IFNet supports batched tensor timesteps,
        #         so multiple (pair, timestep) combinations can be inferred in a single forward pass.
        with torch.inference_mode():
            while pos < len(tasks):
                batch_tasks = tasks[pos : pos + batch_size]

                frame0_list, frame1_list, timestep_list = [], [], []
                for pair_idx, dt, _step in batch_tasks:
                    frame0_list.append(_frame_to_nchw(src_frames[pair_idx]))
                    frame1_list.append(_frame_to_nchw(src_frames[pair_idx + 1]))
                    timestep_list.append(dt)

                frame0_batch = torch.cat(frame0_list, dim=0).to(device, dtype=torch_dtype)
                frame1_batch = torch.cat(frame1_list, dim=0).to(device, dtype=torch_dtype)
                # Batched timestep tensor: shape [B, 1, 1, 1] - IFNet expands it internally
                timestep_tensor = torch.tensor(timestep_list, dtype=torch_dtype, device=device).view(-1, 1, 1, 1)

                middle_frames = interpolation_model(
                    frame0_batch,
                    frame1_batch,
                    timestep_tensor,
                    scale_list,
                    fast_mode,
                    ensemble,
                ).clamp(0, 1).detach().cpu()

                for idx, (pair_idx, _dt, step) in enumerate(batch_tasks):
                    # исходный кадр этой пары ставим на место перед её промежуточными
                    assembler.ensure_originals(pair_idx + 1, src_frames)
                    mid = middle_frames[idx].permute(1, 2, 0)      # (3,H,W) -> (H,W,3)
                    assembler.write_middle(pair_idx, step, mid)
                    tasks_remaining_per_pair[pair_idx] -= 1
                    # Clear cache after finishing each pair's worth of tasks
                    if tasks_remaining_per_pair[pair_idx] == 0:
                        frames_processed_since_cache_clear += 1
                        if frames_processed_since_cache_clear >= clear_cache_after_n_frames:
                            print("Comfy-VFI: Clearing cache...", end=' ')
                            soft_empty_cache()
                            gc.collect()
                            frames_processed_since_cache_clear = 0
                            print("Done cache clearing")

                del middle_frames
                pos += len(batch_tasks)

        # PATCH(video_join): последний исходный кадр - в конец ряда
        assembler.finish(src_frames)

        print("Comfy-VFI: Final clearing cache...", end=' ')
        soft_empty_cache()
        print("Done cache clearing")
        print(f"Comfy-VFI done! {plan['total']} frames generated")

        return (out_tensor,)
'''

REPLACEMENTS = [
    (
        "импорт модуля сборки",
        "from vfi_utils import load_file_from_github_release, preprocess_frames, "
        "postprocess_frames, InterpolationStateList\n",
        "from vfi_utils import load_file_from_github_release, preprocess_frames, "
        "postprocess_frames, InterpolationStateList\n"
        "\n"
        "# PATCH(video_join): инкрементальная сборка кадров\n"
        "from .rife_assembly import Assembler, build_plan, buffer_shape\n",
    ),
    (
        "карта dtype готового ряда",
        'DTYPE_MAP = {\n'
        '    "float32": torch.float32,\n'
        '    "float16": torch.float16,\n'
        '    "bfloat16": torch.bfloat16,\n'
        '}\n',
        'DTYPE_MAP = {\n'
        '    "float32": torch.float32,\n'
        '    "float16": torch.float16,\n'
        '    "bfloat16": torch.bfloat16,\n'
        '}\n'
        '\n'
        '# PATCH(video_join): dtype готового ряда\n'
        'OUT_DTYPE_MAP = {\n'
        '    "float32": torch.float32,\n'
        '    "float16": torch.float16,\n'
        '}\n'
        '\n'
        '\n'
        'def _frame_to_nchw(frame_hwc):\n'
        '    """(H,W,3) -> (1,3,H,W) непрерывный тензор. Копия одного кадра."""\n'
        '    return frame_hwc.permute(2, 0, 1).unsqueeze(0).contiguous()\n',
    ),
    (
        "виджет out_dtype",
        '                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64,\n'
        '                                       "tooltip": "Number of interpolation tasks per GPU call. "\n'
        '                                                  "Higher values improve throughput but use more VRAM. "\n'
        '                                                  "Set to 1 for the most conservative behaviour."}),\n',
        '                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64,\n'
        '                                       "tooltip": "Number of interpolation tasks per GPU call. "\n'
        '                                                  "Higher values improve throughput but use more VRAM. "\n'
        '                                                  "Set to 1 for the most conservative behaviour."}),\n'
        '                # PATCH(video_join): dtype готового ряда. float32 совместим со всеми\n'
        '                # нодами, float16 вдвое сокращает RAM под результат.\n'
        '                "out_dtype": (["float32", "float16"], {"default": "float32",\n'
        '                                                       "tooltip": "Precision of the assembled output row. "\n'
        '                                                                  "float32 is compatible with every node; "\n'
        '                                                                  "float16 halves the RAM of the result."}),\n',
    ),
    (
        "параметр out_dtype в сигнатуре",
        "        batch_size: int = 1,\n"
        "        optional_interpolation_states: InterpolationStateList = None,\n",
        "        batch_size: int = 1,\n"
        "        out_dtype: str = \"float32\",   # PATCH(video_join)\n"
        "        optional_interpolation_states: InterpolationStateList = None,\n",
    ),
]

BODY_START = "        frames = preprocess_frames(frames)\n"
BODY_END = "        return (postprocess_frames(out_tensor),)\n"


class PatchError(Exception):
    pass


def find_node_dir(root):
    """Ищет каталог с установленной нодой RIFE."""
    candidates = [
        os.path.join(root, "custom_nodes", "ComfyUI-Frame-Interpolation"),
        os.path.join(root, "ComfyUI-Frame-Interpolation"),
        os.path.join(root, "custom_nodes", "comfyui-frame-interpolation"),
        root,
    ]
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, NODE_REL, TARGET_NAME)):
            return cand
    return None


def is_patched(text):
    return MARKER in text


def apply_to_text(text):
    """Применяет правки к тексту __init__.py. Бросает PatchError, если якоря нет."""
    for name, old, new in REPLACEMENTS:
        if text.count(old) != 1:
            raise PatchError(
                "якорь «%s» найден %d раз (ожидался 1) - нода в другой версии, "
                "патч не применён" % (name, text.count(old)))
        text = text.replace(old, new, 1)

    i = text.find(BODY_START)
    if i < 0:
        raise PatchError("не найдено начало тела vfi()")
    j = text.find(BODY_END, i)
    if j < 0:
        raise PatchError("не найден конец тела vfi()")
    j += len(BODY_END)
    return text[:i] + NEW_BODY + text[j:]


def compile_check(path):
    try:
        py_compile.compile(path, doraise=True)
    except py_compile.PyCompileError as exc:
        raise PatchError("файл не компилируется: %s" % exc)


def patch(node_dir, check_only=False, revert=False):
    target = os.path.join(node_dir, NODE_REL, TARGET_NAME)
    module = os.path.join(node_dir, NODE_REL, MODULE_NAME)
    backup = os.path.join(node_dir, NODE_REL, BACKUP_NAME)
    src_module = os.path.join(HERE, MODULE_NAME)

    if not os.path.isfile(target):
        raise PatchError("не найден файл ноды: %s" % target)

    text = open(target, encoding="utf-8").read()
    patched = is_patched(text)

    if revert:
        if not os.path.isfile(backup):
            raise PatchError("нет резервной копии: %s" % backup)
        shutil.copyfile(backup, target)
        if os.path.isfile(module):
            os.remove(module)
        print("патч отменён, нода возвращена к исходной")
        return True

    if check_only:
        state = "применён" if patched else "не применён"
        print("RIFE VFI: патч %s" % state)
        if not patched:
            print("  файлы: %s" % target)
        return patched

    if patched:
        print("RIFE VFI: патч уже применён, ничего не меняю")
        if not os.path.isfile(module):
            shutil.copyfile(src_module, module)
            print("  добавлен модуль %s" % MODULE_NAME)
        return False

    if not os.path.isfile(src_module):
        raise PatchError("не найден модуль %s рядом с патчером" % src_module)

    new_text = apply_to_text(text)
    if not os.path.isfile(backup):
        shutil.copyfile(target, backup)

    with open(target, "w", encoding="utf-8") as f:
        f.write(new_text)
    try:
        compile_check(target)
        shutil.copyfile(src_module, module)
        compile_check(module)
    except PatchError:
        shutil.copyfile(backup, target)
        raise

    print("RIFE VFI: патч применён")
    print("  - инкрементальная сборка кадров (пик RAM ниже в несколько раз)")
    print("  - виджет out_dtype: float32 / float16")
    print("  резервная копия: %s" % backup)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="Патч ноды RIFE VFI (сборка кадров + float16)")
    ap.add_argument("comfy_dir", nargs="?", help="каталог ComfyUI")
    ap.add_argument("--check", action="store_true", help="только проверить, применён ли патч")
    ap.add_argument("--revert", action="store_true", help="откатить патч")
    args = ap.parse_args(argv)

    if not args.comfy_dir:
        ap.print_help()
        return 2
    root = os.path.abspath(args.comfy_dir)
    if not os.path.isdir(root):
        print("каталог не найден: %s" % root, file=sys.stderr)
        return 2

    node_dir = find_node_dir(root)
    if node_dir is None:
        print("не нашёл ComfyUI-Frame-Interpolation в %s" % root, file=sys.stderr)
        print("укажите каталог ComfyUI (где лежит custom_nodes)", file=sys.stderr)
        return 2

    try:
        patch(node_dir, check_only=args.check, revert=args.revert)
    except PatchError as exc:
        print("ОШИБКА: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
