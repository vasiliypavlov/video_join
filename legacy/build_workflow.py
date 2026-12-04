#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generator of the ComfyUI workflows "video_join_v2 / v3 / v4".

  build_workflow.py --mode full  -> video_join_v2.json
        RIFE VFI по всему кадровому ряду, выход fps*M (60 fps при 30 fps исходника).
        Требует много RAM: узел RIFE держит все кадры в списке и дополнительно
        копирует их в один float32-тензор (пик ~ размер выхода + размер списка).

  build_workflow.py --mode seam  -> video_join_v3.json
        RIFE VFI работает только в зоне стыка (K кадров), промежуточные кадры
        прореживаются обратно до K, поэтому таймлайн и аудио остаются
        идентичными v2, но RAM и время обработки падают в разы.

  build_workflow.py --mode seam --vfi film -> video_join_v3_film.json
        То же, но интерполятор - FILM (Frame Interpolation for Large Motion).
        Договорённость о числе кадров у RIFE и FILM одинаковая: (n-1)*M+1,
        поэтому прореживание и таймлайн работают без изменений.

  build_workflow.py --mode morph --vfi film -> video_join_v4.json
        Морф стыка (чистый мост без дыр): интерполятор строит M+1 кадров между
        последним кадром A и первым кадром B; внутренние Z = M-1 кадров моста
        вставляются МЕЖДУ полным A и полным B (ни один кадр исходников не вырезается).
        Таймлайн удлиняется на Z = M-1 кадров, на длину моста идёт аудио-кроссфейд (A_tail x B_head).

Общая часть пайплайна v2/v3:
  A_head (0..n-K-1) + ПЕРЕХОД(K кадров кросс-фейда A_tail x B_head) + B_tail (K..m-1)
  аудио: A(до стыка) + кросс-фейд(A-хвост, B-начало) + B(остаток)

Каждый GUI-воркфлоу содержит текстовый узел MarkdownNote с картой нод: пак,
версия на момент сборки, отображаемое имя ноды и её роль в пайплайне.
Узел статичен (список собран при генерации) и не уходит в API-очередь ComfyUI:
фронтенд помечает его как виртуальный (isVirtualNode) и не отправляет на сервер.
"""
import json, uuid, os, argparse, datetime

VHS_VER = "4ee72c065db22c9d96c2427954dc69e7b908444b"
ESS_VER = "9d9f4bedfc9f0321c19faf71855e228c93bd0dc9"
FI_VER = "26545cc2dd95bc3d27f056016300673bdeee78f5"

PROPS = {
    "VHS": {"cnr_id": "comfyui-videohelpersuite", "ver": VHS_VER},
    "ESS": {"cnr_id": "comfyui_essentials", "ver": ESS_VER},
    "FI": {"cnr_id": "comfyui-frame-interpolation", "ver": FI_VER},
    "CORE": {"cnr_id": "comfyui"},
}

# Версии паков на момент сборки воркфлоу. Читаются из pyproject.toml
# закреплённых коммитов; в шпаргалке показываются именно они.
PACK_VERSIONS = {
    "VHS": "1.7.9",
    "ESS": "1.1.0",
    "FI": "1.0.11",
    "CORE": "версия вашей сборки ComfyUI",
}

PACK_LABELS = {
    "VHS": "ComfyUI-VideoHelperSuite",
    "ESS": "ComfyUI-essentials",
    "FI": "ComfyUI-Frame-Interpolation",
    "CORE": "ComfyUI (ядро)",
}

# Отображаемые имена нод берём из NODE_DISPLAY_NAME_MAPPINGS установленных
# исходников, а не выдумываем: в GUI нода называется именно так.
DISPLAY_NAMES = {
    "VHS_LoadVideo": "Load Video (Upload) 🎥🅥🅗🅢",
    "VHS_VideoInfoLoaded": "Video Info (Loaded) 🎥🅥🅗🅢",
    "VHS_VideoCombine": "Video Combine 🎥🅥🅗🅢",
    "VHS_SelectEveryNthImage": "Select Every Nth Image 🎥🅥🅗🅢",
    "SimpleMath+": "🔧 Simple Math",
    "SimpleMathInt+": "🔧 Simple Math Int",
    "ImageFromBatch+": "🔧 Image From Batch",
    "ImageBatchMultiple+": "🔧 Images Batch Multiple",
    "ImageCompositeFromMaskBatch+": "🔧 Image Composite From Mask Batch",
    "TransitionMask+": "🔧 Transition Mask",
    "RIFE VFI": "RIFE VFI (recommend rife4.25+)",
    "FILM VFI": "FILM VFI",
    "TrimAudioDuration": "Trim Audio Duration",
    "AudioMerge": "Merge Audio",
    "AudioConcat": "Concatenate Audio",
}

WIDGET_TYPES = {
    "SimpleMathInt+": {"value": "INT"},
    "SimpleMath+": {"value": "STRING"},
    "ImageFromBatch+": {"start": "INT", "length": "INT"},
    "ImageBatchMultiple+": {"method": "COMBO"},
    "TransitionMask+": {"width": "INT", "height": "INT", "frames": "INT", "start_frame": "INT",
                        "end_frame": "INT", "transition_type": "COMBO", "timing_function": "COMBO"},
    "ImageCompositeFromMaskBatch+": {},
    "VHS_SelectEveryNthImage": {"select_every_nth": "INT", "skip_first_images": "INT"},
    "RIFE VFI": {"ckpt_name": "COMBO", "clear_cache_after_n_frames": "INT", "multiplier": "INT",
                 "fast_mode": "BOOLEAN", "ensemble": "BOOLEAN", "scale_factor": "COMBO",
                 "dtype": "COMBO", "torch_compile": "BOOLEAN", "batch_size": "INT",
                 "out_dtype": "COMBO"},
    "FILM VFI": {"ckpt_name": "COMBO", "clear_cache_after_n_frames": "INT", "multiplier": "INT"},
    "TrimAudioDuration": {"start_index": "FLOAT", "duration": "FLOAT"},
    "AudioMerge": {"merge_method": "COMBO"},
    "AudioConcat": {"direction": "COMBO"},
    "VHS_VideoCombine": {"frame_rate": "FLOAT", "loop_count": "INT", "filename_prefix": "STRING",
                         "format": "COMBO", "pingpong": "BOOLEAN", "save_output": "BOOLEAN"},
    "VHS_LoadVideo": {"video": "COMBO", "force_rate": "FLOAT", "custom_width": "INT",
                      "custom_height": "INT", "frame_load_cap": "INT", "skip_first_frames": "INT",
                      "select_every_nth": "INT", "format": "COMBO"},
}

OPTIONAL_SOCKETS = {
    ("VHS_LoadVideo", "meta_batch"), ("VHS_LoadVideo", "vae"),
    ("VHS_VideoCombine", "audio"), ("VHS_VideoCombine", "meta_batch"), ("VHS_VideoCombine", "vae"),
    ("ImageBatchMultiple+", "image_2"), ("ImageBatchMultiple+", "image_3"),
    ("ImageBatchMultiple+", "image_4"), ("ImageBatchMultiple+", "image_5"),
    ("SimpleMath+", "a"), ("SimpleMath+", "b"), ("SimpleMath+", "c"),
}

N = {}
LINKS = []
_link_id = [0]


def node(nid, type_, pos, size, sockets=(), widgets=(), outputs=(), props="CORE", title=""):
    N[nid] = dict(id=nid, type=type_, pos=pos, size=list(size), sockets=list(sockets),
                  widgets=list(widgets), outputs=list(outputs), props=props, title=title)


def vfi_node_type(backend):
    return "RIFE VFI" if backend == "rife" else "FILM VFI"


def vfi_widgets(backend, mult_link, multiplier=2):
    """Виджеты интерполятора. У RIFE их больше на 7 (их и добавляет патч video_join)."""
    if backend == "rife":
        return [("ckpt_name", "rife49.pth", None), ("clear_cache_after_n_frames", 10, None),
                ("multiplier", multiplier, mult_link), ("fast_mode", True, None),
                ("ensemble", True, None), ("scale_factor", 1.0, None), ("dtype", "float32", None),
                ("torch_compile", False, None), ("batch_size", 1, None),
                ("out_dtype", "float32", None)]
    return [("ckpt_name", "film_net_fp32.pt", None),
            ("clear_cache_after_n_frames", 10, None),
            ("multiplier", multiplier, mult_link)]


def vfi_title(backend, where):
    if backend == "rife":
        return "RIFE VFI (rife49.pth) - %s" % where
    return "FILM VFI (film_net_fp32.pt) - %s" % where


def build(mode="full", vfi="rife", build_date=None, build_rev=None):
    N.clear()
    LINKS.clear()
    _link_id[0] = 0
    seam = (mode == "seam")

    # ---------- 1. Источники ----------
    node(1, "VHS_LoadVideo", [-1720, -560], [270, 780],
         sockets=[("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
         widgets=[("video", "\u0428\u0430\u0445\u0442\u0451\u0440 \u0441 \u0434\u043e\u0441\u043a\u043e\u0439 \u043d\u0430 \u043a\u0430\u0441\u043a\u0435.mp4", None),
                  ("force_rate", 30, None), ("custom_width", 0, None), ("custom_height", 0, None),
                  ("frame_load_cap", 0, None), ("skip_first_frames", 0, None),
                  ("select_every_nth", 1, None), ("format", "None", None)],
         outputs=[("IMAGE", "IMAGE"), ("frame_count", "INT"), ("audio", "AUDIO"), ("video_info", "VHS_VIDEOINFO")],
         props="VHS", title="Video A (first)")

    node(2, "VHS_LoadVideo", [-1720, 380], [270, 780],
         sockets=[("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
         widgets=[("video", "\u041f\u043e\u0435\u0437\u0434-8-\u0428\u0430\u0445\u0442\u0435\u0440.mp4", None),
                  ("force_rate", 30, None), ("custom_width", 0, None), ("custom_height", 0, None),
                  ("frame_load_cap", 0, None), ("skip_first_frames", 0, None),
                  ("select_every_nth", 1, None), ("format", "None", None)],
         outputs=[("IMAGE", "IMAGE"), ("frame_count", "INT"), ("audio", "AUDIO"), ("video_info", "VHS_VIDEOINFO")],
         props="VHS", title="Video B (second)")

    node(3, "VHS_VideoInfoLoaded", [-1400, -520], [240, 130],
         sockets=[("video_info", "VHS_VIDEOINFO", (1, 3))], widgets=[],
         outputs=[("fps", "FLOAT"), ("frame_count", "INT"), ("duration", "FLOAT"),
                  ("width", "INT"), ("height", "INT")],
         props="VHS", title="fps / size / frames (A)")

    # ---------- 2. Константы ----------
    node(4, "SimpleMathInt+", [-1400, -300], [230, 60],
         sockets=[], widgets=[("value", 24, None)], outputs=[("INT", "INT")],
         props="ESS", title="K = transition length (frames)")
    node(5, "SimpleMathInt+", [-1400, -180], [230, 60],
         sockets=[], widgets=[("value", 2, None)], outputs=[("INT", "INT")],
         props="ESS", title="M = %s multiplier" % vfi)

    # ---------- 3. Арифметика ----------
    node(6, "SimpleMath+", [-1120, -560], [240, 110],
         sockets=[("a", "INT,FLOAT", (1, 1)), ("b", "INT,FLOAT", None), ("c", "INT,FLOAT", (4, 0))],
         widgets=[("value", "max(a - c, 0)", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="n - K")
    node(7, "SimpleMath+", [-1120, -400], [240, 110],
         sockets=[("a", "INT,FLOAT", (1, 1)), ("b", "INT,FLOAT", (3, 0)), ("c", "INT,FLOAT", (4, 0))],
         widgets=[("value", "a/b - c/b", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="D1 = (n-K)/fps, sec")
    node(8, "SimpleMath+", [-1120, -240], [240, 110],
         sockets=[("a", "INT,FLOAT", (4, 0)), ("b", "INT,FLOAT", (3, 0)), ("c", "INT,FLOAT", None)],
         widgets=[("value", "a/b", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="W = K/fps, sec")
    if not seam:
        node(9, "SimpleMath+", [-1120, -80], [240, 110],
             sockets=[("a", "INT,FLOAT", (3, 0)), ("b", "INT,FLOAT", (5, 0)), ("c", "INT,FLOAT", None)],
             widgets=[("value", "a*b", None)],
             outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="out fps = fps * M")
    else:
        node(9, "SimpleMath+", [-1120, -80], [240, 110],
             sockets=[("a", "INT,FLOAT", (3, 0)), ("b", "INT,FLOAT", None), ("c", "INT,FLOAT", None)],
             widgets=[("value", "a", None)],
             outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="out fps = fps")

    # ---------- 4. Нарезка кадров ----------
    node(10, "ImageFromBatch+", [-820, -700], [260, 90],
         sockets=[("image", "IMAGE", (1, 0))],
         widgets=[("start", 0, None), ("length", 0, (6, 0))],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="A: head (0..n-K-1)")
    node(11, "ImageFromBatch+", [-820, -560], [260, 90],
         sockets=[("image", "IMAGE", (1, 0))],
         widgets=[("start", 0, (6, 0)), ("length", 0, (4, 0))],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="A: tail (n-K..n-1)")
    node(12, "ImageFromBatch+", [-820, -420], [260, 90],
         sockets=[("image", "IMAGE", (2, 0))],
         widgets=[("start", 0, None), ("length", 0, (4, 0))],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="B: head (0..K-1)")
    node(13, "ImageFromBatch+", [-820, -280], [260, 90],
         sockets=[("image", "IMAGE", (2, 0))],
         widgets=[("start", 0, (4, 0)), ("length", -1, None)],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="B: tail (K..m-1)")

    # ---------- 5. Переход ----------
    node(14, "TransitionMask+", [-520, -700], [280, 200], sockets=[],
         widgets=[("width", 0, (3, 3)), ("height", 0, (3, 4)),
                  ("frames", 0, (4, 0)), ("start_frame", 0, None), ("end_frame", 0, (4, 0)),
                  ("transition_type", "fade", None), ("timing_function", "in-out", None)],
         outputs=[("MASK", "MASK")], props="ESS", title="Crossfade mask (fade)")
    node(15, "ImageCompositeFromMaskBatch+", [-220, -560], [280, 120],
         sockets=[("image_from", "IMAGE", (11, 0)), ("image_to", "IMAGE", (12, 0)), ("mask", "MASK", (14, 0))],
         widgets=[], outputs=[("IMAGE", "IMAGE")], props="ESS", title="Transition = A_tail x B_head")

    if seam:
        # Интерполятор работает только в зоне стыка, затем прореживание обратно до K кадров
        node(17, vfi_node_type(vfi), [120, -760], [300, 320],
             sockets=[("frames", "IMAGE", (15, 0))],
             widgets=vfi_widgets(vfi, (5, 0)),
             outputs=[("IMAGE", "IMAGE")], props="FI", title=vfi_title(vfi, "zone only"))
        node(28, "SimpleMath+", [120, -380], [240, 110],
             sockets=[("a", "INT,FLOAT", (4, 0)), ("b", "INT,FLOAT", (5, 0)), ("c", "INT,FLOAT", None)],
             widgets=[("value", "a*b - b", None)],
             outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="last index = (K-1)*M")
        node(26, "VHS_SelectEveryNthImage", [470, -780], [280, 110],
             sockets=[("images", "IMAGE", (17, 0))],
             widgets=[("select_every_nth", 2, (5, 0)), ("skip_first_images", 1, None)],
             outputs=[("IMAGE", "IMAGE"), ("count", "INT")], props="VHS", title="keep interpolated frames")
        node(27, "ImageFromBatch+", [470, -600], [260, 90],
             sockets=[("image", "IMAGE", (17, 0))],
             widgets=[("start", 0, (28, 0)), ("length", 1, None)],
             outputs=[("IMAGE", "IMAGE")], props="ESS", title="last transition frame")
        node(29, "ImageBatchMultiple+", [790, -700], [280, 160],
             sockets=[("image_1", "IMAGE", (26, 0)), ("image_2", "IMAGE", (27, 0)),
                      ("image_3", "IMAGE", None), ("image_4", "IMAGE", None), ("image_5", "IMAGE", None)],
             widgets=[("method", "lanczos", None)],
             outputs=[("IMAGE", "IMAGE")], props="ESS", title="transition zone = K frames")
        node(16, "ImageBatchMultiple+", [1110, -700], [280, 200],
             sockets=[("image_1", "IMAGE", (10, 0)), ("image_2", "IMAGE", (29, 0)),
                      ("image_3", "IMAGE", (13, 0)), ("image_4", "IMAGE", None), ("image_5", "IMAGE", None)],
             widgets=[("method", "lanczos", None)],
             outputs=[("IMAGE", "IMAGE")], props="ESS", title="A_head + transition + B_tail")
        node(25, "VHS_VideoCombine", [1440, -700], [340, 480],
             sockets=[("images", "IMAGE", (16, 0)), ("audio", "AUDIO", (24, 0)),
                      ("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
             widgets=[("frame_rate", 30.0, (9, 1)), ("loop_count", 0, None),
                      ("filename_prefix", "video_join_v3", None), ("format", "video/h264-mp4", None),
                      ("pingpong", False, None), ("save_output", True, None)],
             outputs=[("Filenames", "VHS_FILENAMES")], props="VHS", title="Encode video + audio")
    else:
        node(17, vfi_node_type(vfi), [460, -560], [300, 320],
             sockets=[("frames", "IMAGE", (16, 0))],
             widgets=vfi_widgets(vfi, (5, 0)),
             outputs=[("IMAGE", "IMAGE")], props="FI", title=vfi_title(vfi, "whole clip"))
        node(16, "ImageBatchMultiple+", [120, -560], [280, 200],
             sockets=[("image_1", "IMAGE", (10, 0)), ("image_2", "IMAGE", (15, 0)),
                      ("image_3", "IMAGE", (13, 0)), ("image_4", "IMAGE", None), ("image_5", "IMAGE", None)],
             widgets=[("method", "lanczos", None)],
             outputs=[("IMAGE", "IMAGE")], props="ESS", title="A_head + transition + B_tail")
        node(25, "VHS_VideoCombine", [860, -560], [340, 480],
             sockets=[("images", "IMAGE", (17, 0)), ("audio", "AUDIO", (24, 0)),
                      ("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
             widgets=[("frame_rate", 60.0, (9, 1)), ("loop_count", 0, None),
                      ("filename_prefix", "video_join_v2", None), ("format", "video/h264-mp4", None),
                      ("pingpong", False, None), ("save_output", True, None)],
             outputs=[("Filenames", "VHS_FILENAMES")], props="VHS", title="Encode video + audio")

    # ---------- 6. Аудио (одинаково для обоих режимов) ----------
    node(18, "TrimAudioDuration", [-820, 180], [260, 110],
         sockets=[("audio", "AUDIO", (1, 2))],
         widgets=[("start_index", 0.0, None), ("duration", 0.0, (7, 1))],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="A: audio up to seam")
    node(19, "TrimAudioDuration", [-820, 340], [260, 110],
         sockets=[("audio", "AUDIO", (1, 2))],
         widgets=[("start_index", 0.0, (7, 1)), ("duration", 0.0, (8, 1))],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="A: audio tail (transition zone)")
    node(20, "TrimAudioDuration", [-820, 500], [260, 110],
         sockets=[("audio", "AUDIO", (2, 2))],
         widgets=[("start_index", 0.0, None), ("duration", 0.0, (8, 1))],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="B: audio head (transition zone)")
    node(21, "TrimAudioDuration", [-820, 660], [260, 110],
         sockets=[("audio", "AUDIO", (2, 2))],
         widgets=[("start_index", 0.0, (8, 1)), ("duration", 9999.0, None)],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="B: audio after transition zone")
    node(22, "AudioMerge", [-480, 420], [260, 90],
         sockets=[("audio1", "AUDIO", (19, 0)), ("audio2", "AUDIO", (20, 0))],
         widgets=[("merge_method", "mean", None)],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="Audio crossfade")
    node(23, "AudioConcat", [-160, 300], [260, 90],
         sockets=[("audio1", "AUDIO", (18, 0)), ("audio2", "AUDIO", (22, 0))],
         widgets=[("direction", "after", None)],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="A + crossfade")
    node(24, "AudioConcat", [160, 300], [260, 90],
         sockets=[("audio1", "AUDIO", (23, 0)), ("audio2", "AUDIO", (21, 0))],
         widgets=[("direction", "after", None)],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="Final audio track")

    label = mode_label(mode, vfi)
    return assemble(_groups(seam), label, cheatsheet(label, mode, build_date, build_rev))


def build_morph(vfi="film", build_date=None, build_rev=None):
    """Морф стыка (чистый мост): интерполятор строит переход между последним кадром A и первым B.

    Ролики A (n кадров) и B (m кадров) сохраняются ЦЕЛИКОМ — ни один кадр не вырезается.
    Интерполятор по паре [A_last, B_first] при множителе M строит M+1 кадров:
      кадр 0 = A_last, кадры 1..M-1 = чистый морф, кадр M = B_first.
    Срез 1..M-1 даёт Z = M-1 вставляемых кадров моста: A + bridge(Z) + B = n + Z + m кадров.
    Аудио: полный звук A + аудио-кроссфейд (A_tail x B_head) длительностью W = Z/fps + полный звук B.
    """
    N.clear()
    LINKS.clear()
    _link_id[0] = 0

    # ---------- 1. Источники ----------
    node(1, "VHS_LoadVideo", [-1720, -560], [270, 780],
         sockets=[("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
         widgets=[("video", "\u0428\u0430\u0445\u0442\u0451\u0440 \u0441 \u0434\u043e\u0441\u043a\u043e\u0439 \u043d\u0430 \u043a\u0430\u0441\u043a\u0435.mp4", None),
                  ("force_rate", 30, None), ("custom_width", 0, None), ("custom_height", 0, None),
                  ("frame_load_cap", 0, None), ("skip_first_frames", 0, None),
                  ("select_every_nth", 1, None), ("format", "None", None)],
         outputs=[("IMAGE", "IMAGE"), ("frame_count", "INT"), ("audio", "AUDIO"), ("video_info", "VHS_VIDEOINFO")],
         props="VHS", title="Video A (first)")
    node(2, "VHS_LoadVideo", [-1720, 380], [270, 780],
         sockets=[("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
         widgets=[("video", "\u041f\u043e\u0435\u0437\u0434-8-\u0428\u0430\u0445\u0442\u0435\u0440.mp4", None),
                  ("force_rate", 30, None), ("custom_width", 0, None), ("custom_height", 0, None),
                  ("frame_load_cap", 0, None), ("skip_first_frames", 0, None),
                  ("select_every_nth", 1, None), ("format", "None", None)],
         outputs=[("IMAGE", "IMAGE"), ("frame_count", "INT"), ("audio", "AUDIO"), ("video_info", "VHS_VIDEOINFO")],
         props="VHS", title="Video B (second)")
    node(3, "VHS_VideoInfoLoaded", [-1400, -520], [240, 130],
         sockets=[("video_info", "VHS_VIDEOINFO", (1, 3))], widgets=[],
         outputs=[("fps", "FLOAT"), ("frame_count", "INT"), ("duration", "FLOAT"),
                  ("width", "INT"), ("height", "INT")],
         props="VHS", title="fps / size / frames (A)")

    # ---------- 2. Константы и арифметика ----------
    node(4, "SimpleMathInt+", [-1400, -300], [230, 60],
         sockets=[], widgets=[("value", 12, None)], outputs=[("INT", "INT")],
         props="ESS", title="M = %s multiplier" % vfi)
    node(5, "SimpleMathInt+", [-1400, -180], [230, 60],
         sockets=[], widgets=[("value", 1, None)], outputs=[("INT", "INT")],
         props="ESS", title="ONE")
    node(6, "SimpleMath+", [-1120, -560], [240, 110],
         sockets=[("a", "INT,FLOAT", (4, 0)), ("b", "INT,FLOAT", (5, 0)), ("c", "INT,FLOAT", None)],
         widgets=[("value", "a-b", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="Z = M-1 (bridge frames)")
    node(7, "SimpleMath+", [-1120, -400], [240, 110],
         sockets=[("a", "INT,FLOAT", (1, 1)), ("b", "INT,FLOAT", (5, 0)), ("c", "INT,FLOAT", None)],
         widgets=[("value", "a-b", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="n - 1 (last frame of A)")
    node(8, "SimpleMath+", [-1120, -240], [240, 110],
         sockets=[("a", "INT,FLOAT", (1, 1)), ("b", "INT,FLOAT", (3, 0)), ("c", "INT,FLOAT", None)],
         widgets=[("value", "a/b", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="D_A = n/fps, sec")
    node(9, "SimpleMath+", [-1120, -80], [240, 110],
         sockets=[("a", "INT,FLOAT", (6, 0)), ("b", "INT,FLOAT", (3, 0)), ("c", "INT,FLOAT", None)],
         widgets=[("value", "a/b", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="W = Z/fps, sec")
    node(10, "SimpleMath+", [-1120, 80], [240, 110],
         sockets=[("a", "INT,FLOAT", (2, 1)), ("b", "INT,FLOAT", (3, 0)), ("c", "INT,FLOAT", None)],
         widgets=[("value", "a/b", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="D_B = m/fps, sec")
    node(11, "SimpleMath+", [-1120, 240], [240, 110],
         sockets=[("a", "INT,FLOAT", (3, 0)), ("b", "INT,FLOAT", None), ("c", "INT,FLOAT", None)],
         widgets=[("value", "a", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="out fps = fps")
    node(25, "SimpleMath+", [-1120, 380], [240, 110],
         sockets=[("a", "INT,FLOAT", (1, 1)), ("b", "INT,FLOAT", (6, 0)), ("c", "INT,FLOAT", (3, 0))],
         widgets=[("value", "max(a-b, 0)/c", None)],
         outputs=[("INT", "INT"), ("FLOAT", "FLOAT")], props="ESS", title="T_tail = max(n-Z, 0)/fps, sec")

    # ---------- 3. Опорные кадры и мост ----------
    node(12, "ImageFromBatch+", [-820, -560], [260, 90],
         sockets=[("image", "IMAGE", (1, 0))],
         widgets=[("start", 0, (7, 0)), ("length", 1, None)],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="A: last frame (morph source)")
    node(13, "ImageFromBatch+", [-820, -400], [260, 90],
         sockets=[("image", "IMAGE", (2, 0))],
         widgets=[("start", 0, None), ("length", 1, None)],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="B: first frame (morph source)")
    node(14, "ImageBatchMultiple+", [-520, -520], [280, 140],
         sockets=[("image_1", "IMAGE", (12, 0)), ("image_2", "IMAGE", (13, 0)),
                  ("image_3", "IMAGE", None), ("image_4", "IMAGE", None), ("image_5", "IMAGE", None)],
         widgets=[("method", "lanczos", None)],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="pair for morph (2 frames)")

    # ---------- 4. Морф и склейка без вырезания кадров ----------
    node(15, vfi_node_type(vfi), [-200, -560], [300, 300],
         sockets=[("frames", "IMAGE", (14, 0))],
         widgets=vfi_widgets(vfi, (4, 0)),
         outputs=[("IMAGE", "IMAGE")], props="FI", title=vfi_title(vfi, "morph A_last -> B_first"))
    node(16, "ImageFromBatch+", [160, -560], [260, 90],
         sockets=[("image", "IMAGE", (15, 0))],
         widgets=[("start", 1, None), ("length", 0, (6, 0))],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="Morph bridge (Z = M-1 frames)")
    node(17, "ImageBatchMultiple+", [480, -560], [280, 200],
         sockets=[("image_1", "IMAGE", (1, 0)), ("image_2", "IMAGE", (16, 0)),
                  ("image_3", "IMAGE", (2, 0)), ("image_4", "IMAGE", None), ("image_5", "IMAGE", None)],
         widgets=[("method", "lanczos", None)],
         outputs=[("IMAGE", "IMAGE")], props="ESS", title="A + morph bridge + B")

    # ---------- 5. Аудио (полный A + кроссфейд W + полный B) ----------
    node(18, "TrimAudioDuration", [-820, 300], [260, 110],
         sockets=[("audio", "AUDIO", (1, 2))],
         widgets=[("start_index", 0.0, None), ("duration", 0.0, (8, 1))],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="A: full audio (D_A)")
    node(19, "TrimAudioDuration", [-820, 460], [260, 110],
         sockets=[("audio", "AUDIO", (1, 2))],
         widgets=[("start_index", 0.0, (25, 1)), ("duration", 0.0, (9, 1))],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="A: audio tail (W sec)")
    node(26, "TrimAudioDuration", [-820, 620], [260, 110],
         sockets=[("audio", "AUDIO", (2, 2))],
         widgets=[("start_index", 0.0, None), ("duration", 0.0, (9, 1))],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="B: audio head (W sec)")
    node(20, "AudioMerge", [-480, 520], [260, 90],
         sockets=[("audio1", "AUDIO", (19, 0)), ("audio2", "AUDIO", (26, 0))],
         widgets=[("merge_method", "mean", None)],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="Audio crossfade (W sec)")
    node(21, "TrimAudioDuration", [-820, 780], [260, 110],
         sockets=[("audio", "AUDIO", (2, 2))],
         widgets=[("start_index", 0.0, None), ("duration", 0.0, (10, 1))],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="B: full audio (D_B)")
    node(22, "AudioConcat", [-160, 400], [260, 90],
         sockets=[("audio1", "AUDIO", (18, 0)), ("audio2", "AUDIO", (20, 0))],
         widgets=[("direction", "after", None)],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="A + audio crossfade")
    node(23, "AudioConcat", [160, 400], [260, 90],
         sockets=[("audio1", "AUDIO", (22, 0)), ("audio2", "AUDIO", (21, 0))],
         widgets=[("direction", "after", None)],
         outputs=[("AUDIO", "AUDIO")], props="CORE", title="Final audio track")

    node(24, "VHS_VideoCombine", [840, -560], [340, 480],
         sockets=[("images", "IMAGE", (17, 0)), ("audio", "AUDIO", (23, 0)),
                  ("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
         widgets=[("frame_rate", 30.0, (11, 1)), ("loop_count", 0, None),
                  ("filename_prefix", "video_join_v4", None), ("format", "video/h264-mp4", None),
                  ("pingpong", False, None), ("save_output", True, None)],
         outputs=[("Filenames", "VHS_FILENAMES")], props="VHS", title="Encode video + audio")

    label = mode_label("morph", vfi)
    return assemble(_groups_morph(), label, cheatsheet(label, "morph", build_date, build_rev))


def _groups(seam):
    groups = [
        {"id": 1, "title": "Sources and parameters", "bounding": [-1760, -800, 640, 2000],
         "color": "#3f789e", "font_size": 24, "flags": {}},
        {"id": 2, "title": "Math (frames / seconds)", "bounding": [-1160, -620, 320, 560],
         "color": "#88A", "font_size": 24, "flags": {}},
        {"id": 3, "title": "Frame slicing", "bounding": [-860, -760, 340, 600],
         "color": "#a1309b", "font_size": 24, "flags": {}},
        {"id": 4, "title": "Transition (crossfade)", "bounding": [-560, -760, 660, 380],
         "color": "#8A8", "font_size": 24, "flags": {}},
        {"id": 6, "title": "Audio", "bounding": [-860, 120, 1300, 700],
         "color": "#574", "font_size": 24, "flags": {}},
    ]
    if seam:
        groups.append({"id": 5, "title": "Interpolation in the seam zone + encode",
                       "bounding": [80, -830, 1720, 520], "color": "#192",
                       "font_size": 24, "flags": {}})
    else:
        groups.append({"id": 5, "title": "Interpolation and encode", "bounding": [100, -800, 1120, 420],
                       "color": "#192", "font_size": 24, "flags": {}})
    return groups


def _groups_morph():
    return [
        {"id": 1, "title": "Sources and parameters", "bounding": [-1760, -800, 640, 2000],
         "color": "#3f789e", "font_size": 24, "flags": {}},
        {"id": 2, "title": "Math (Z = M-1, seconds)", "bounding": [-1160, -620, 320, 1040],
         "color": "#88A", "font_size": 24, "flags": {}},
        {"id": 3, "title": "Boundary frames (no cuts)", "bounding": [-860, -620, 640, 380],
         "color": "#a1309b", "font_size": 24, "flags": {}},
        {"id": 4, "title": "Morph bridge (A + Z + B) + encode", "bounding": [-240, -620, 1460, 560],
         "color": "#192", "font_size": 24, "flags": {}},
        {"id": 6, "title": "Audio (A + crossfade W + B)", "bounding": [-860, 260, 1300, 680],
         "color": "#574", "font_size": 24, "flags": {}},
    ]


def mode_label(mode, vfi):
    if mode == "full":
        return "video_join_v2 (RIFE по всему клипу)"
    if mode == "seam":
        return "video_join_v3%s (интерполяция зоны стыка)" % ("" if vfi == "rife" else "_film")
    return "video_join_v4%s (морф стыка)" % ("" if vfi == "film" else "_rife")


MODE_HINT = {
    "full": "RIFE интерполирует весь клип: выходной fps = M * fps исходника, "
            "кадров в разы больше, RAM тоже.",
    "seam": "Интерполятор работает только в зоне стыка (K кадров), промежуточные кадры "
            "прореживаются обратно до K - таймлайн и звук не меняются.",
    "morph": "Интерполятор строит морф-мост между последним кадром A и первым кадром B. "
             "Вставляется Z = M-1 промежуточных кадров (1..M-1), кадры A и B не вырезаются. "
             "Таймлайн удлиняется на Z кадров, на время моста идёт аудио-кроссфейд.",
    "fps": "RIFE интерполирует кадры до нужной частоты: выходной fps = M * fps исходника.",
}


def cheatsheet(label, mode=None, build_date=None, build_rev=None):
    """Текст узла-шпаргалки: пак, версия, отображаемое имя ноды и её роль.

    Список собирается из того же описания графа, из которого строится воркфлоу,
    поэтому разойтись с ним он не может.
    """
    date = build_date or datetime.date.today().isoformat()
    rev = build_rev if build_rev is not None else 0
    lines = ["### %s" % label, "",
             "Сборка: %s · #%d. Версии паков - на момент сборки воркфлоу." % (date, rev), ""]
    by_pack = {}
    for nid in sorted(N):
        n = N[nid]
        by_pack.setdefault(n["props"], []).append(n)
    for pack in ("VHS", "ESS", "FI", "CORE"):
        items = by_pack.get(pack)
        if not items:
            continue
        lines.append("**%s [%s]**" % (PACK_LABELS[pack], PACK_VERSIONS[pack]))
        for n in items:
            disp = DISPLAY_NAMES.get(n["type"], n["type"])
            role = n["title"] or n["type"]
            extra = ""
            if n["type"] == "RIFE VFI":
                extra = "  [ПАТЧ video_join: нужен виджет out_dtype]"
            elif n["type"] == "FILM VFI":
                extra = "  [веса film_net_fp32.pt, скачиваются при первом запуске]"
            lines.append("- %s -> %s%s" % (disp, role, extra))
        lines.append("")
    if mode in MODE_HINT:
        lines.append("")
        lines.append(MODE_HINT[mode])
    lines.append("")
    lines.append("Порядок: источники -> математика -> нарезка кадров -> переход -> звук -> сборка.")
    lines.append('Зона стыка и её длина задаются нодами "K" и "M"; в API-формате '
                 'воркфлоу (video_join_*_api.json) шпаргалки нет - она нужна только в GUI.')
    return "\n".join(lines)


def assemble(groups, label=None, note_text=None):
    """Сборка GUI- и API-формата из глобальных N / LINKS."""
    workflow_nodes, api = [], {}
    for nid in sorted(N):
        n = N[nid]
        inputs, widgets_values = [], []
        for (name, typ, src) in n["sockets"]:
            link = None
            if src is not None:
                _link_id[0] += 1
                link = _link_id[0]
                LINKS.append([link, src[0], src[1], nid, len(inputs), typ])
            entry = {"name": name, "type": typ, "link": link}
            if (n["type"], name) in OPTIONAL_SOCKETS:
                entry["shape"] = 7
            inputs.append(entry)
        for (name, val, src) in n["widgets"]:
            if src is not None:
                _link_id[0] += 1
                link = _link_id[0]
                LINKS.append([link, src[0], src[1], nid, len(inputs),
                              WIDGET_TYPES.get(n["type"], {}).get(name, "INT")])
                inputs.append({"name": name, "type": WIDGET_TYPES.get(n["type"], {}).get(name, "INT"),
                               "link": link, "widget": {"name": name}})
            widgets_values.append(val)
        p = dict(PROPS[n["props"]])
        p["Node name for S&R"] = n["type"]
        workflow_nodes.append({
            "id": nid, "type": n["type"], "pos": n["pos"], "size": n["size"],
            "flags": {}, "order": nid - 1, "mode": 0, "title": n["title"],
            "inputs": inputs, "outputs": [], "properties": p,
            "widgets_values": widgets_values,
        })
        api_in = {}
        for (name, typ, src) in n["sockets"]:
            if src is not None:
                api_in[name] = [str(src[0]), src[1]]
        for (name, val, src) in n["widgets"]:
            if src is not None:
                api_in[name] = [str(src[0]), src[1]]
            else:
                api_in[name] = val
        api[str(nid)] = {"class_type": n["type"], "inputs": api_in,
                         "_meta": {"title": n["title"]}}

    for wf_node in workflow_nodes:
        nid = wf_node["id"]
        wf_node["outputs"] = [
            {"name": name, "type": typ,
             "links": [l[0] for l in LINKS if l[1] == nid and l[2] == i] or None,
             "slot_index": i, "shape": 3}
            for i, (name, typ) in enumerate(N[nid]["outputs"])
        ]

    last_node_id = len(N)
    if note_text:
        # Узел-шпаргалка: статический текст, виртуальный для фронтенда
        # (isVirtualNode), поэтому в API-очередь не уходит и работу не ломает.
        last_node_id += 1
        workflow_nodes.append({
            "id": last_node_id, "type": "MarkdownNote", "pos": [1980, -900], "size": [640, 900],
            "flags": {}, "order": len(N), "mode": 0,
            "title": "Карта нод · %s" % (label or ""),
            "inputs": [], "outputs": [],
            "properties": {"text": note_text, "Node name for S&R": "MarkdownNote"},
            "widgets_values": [note_text],
        })

    wf = {
        "id": str(uuid.uuid4()), "revision": 0,
        "last_node_id": last_node_id, "last_link_id": _link_id[0],
        "nodes": workflow_nodes, "links": LINKS,
        "groups": groups,
        "config": {},
        "extra": {"ds": {"scale": 0.55, "offset": [1900, 900]}, "frontendVersion": "1.45.21"},
        "version": 0.4,
    }
    return wf, api


def build_fps(build_date=None, build_rev=None):
    """Минимальный воркфлоу: видео -> RIFE VFI -> сохранение.

    Используется join_clips.py --interp rife: интерполяция кадров до нужного fps.
    Контракт RIFE: из n кадров при multiplier M получается (n-1)*M + 1 кадров.
    Выходной fps = M * fps исходника (узел заполняет multiplier и frame_rate)."""
    N.clear()
    LINKS.clear()
    _link_id[0] = 0

    node(1, "VHS_LoadVideo", [-820, -220], [300, 780],
         sockets=[("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
         widgets=[("video", "clip.mp4", None), ("force_rate", 0, None),
                  ("custom_width", 0, None), ("custom_height", 0, None),
                  ("frame_load_cap", 0, None), ("skip_first_frames", 0, None),
                  ("select_every_nth", 1, None), ("format", "None", None)],
         outputs=[("IMAGE", "IMAGE"), ("frame_count", "INT"), ("audio", "AUDIO"), ("video_info", "VHS_VIDEOINFO")],
         props="VHS", title="Video in")

    node(2, "RIFE VFI", [-380, -220], [320, 320],
         sockets=[("frames", "IMAGE", (1, 0))],
         widgets=vfi_widgets("rife", None, multiplier=2),
         outputs=[("IMAGE", "IMAGE")], props="FI", title="RIFE VFI (interpolation)")

    node(3, "VHS_VideoCombine", [120, -220], [360, 480],
         sockets=[("images", "IMAGE", (2, 0)), ("audio", "AUDIO", None),
                  ("meta_batch", "VHS_BatchManager", None), ("vae", "VAE", None)],
         widgets=[("frame_rate", 60.0, None), ("loop_count", 0, None),
                  ("filename_prefix", "rife_fps", None), ("format", "video/h264-mp4", None),
                  ("pingpong", False, None), ("save_output", True, None)],
         outputs=[("Filenames", "VHS_FILENAMES")], props="VHS", title="Encode interpolated video")

    groups = [
        {"id": 1, "title": "RIFE interpolation of frames", "bounding": [-880, -300, 1420, 500],
         "color": "#192", "font_size": 24, "flags": {}},
    ]
    label = "rife_fps (интерполяция fps)"
    return assemble(groups, label, cheatsheet(label, "fps", build_date, build_rev))


def read_rev(path):
    try:
        with open(path, encoding="utf-8") as f:
            return int(f.read().strip() or 0)
    except Exception:
        return 0


def bump_rev(path, value=None):
    if value is None:
        value = read_rev(path) + 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("%d\n" % value)
    return value


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "seam", "morph", "fps", "all"], default="all")
    ap.add_argument("--vfi", choices=["rife", "film"], default="rife",
                    help="интерполятор в зоне стыка")
    ap.add_argument("--build-number", type=int, default=None,
                    help="номер сборки в шпаргалке (по умолчанию - следующий свободный)")
    args = ap.parse_args()

    out = os.path.dirname(os.path.abspath(__file__))
    rev_path = os.path.join(out, ".build_rev")
    rev = bump_rev(rev_path, args.build_number)
    date = datetime.date.today().isoformat()

    jobs = []
    if args.mode in ("all", "full"):
        jobs.append(("full", "rife", "video_join_v2"))
    if args.mode in ("all", "seam"):
        jobs.append(("seam", "rife", "video_join_v3"))
        jobs.append(("seam", "film", "video_join_v3_film"))
    if args.mode in ("all", "morph"):
        jobs.append(("morph", "film", "video_join_v4"))
        jobs.append(("morph", "rife", "video_join_v4_rife"))
    if args.mode in ("all", "fps"):
        jobs.append(("fps", "rife", "rife_fps"))

    for mode, vfi, name in jobs:
        if mode == "fps":
            wf, api = build_fps(date, rev)
        elif mode == "morph":
            wf, api = build_morph(vfi, date, rev)
        else:
            wf, api = build(mode, vfi, date, rev)
        with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(wf, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out, name + "_api.json"), "w", encoding="utf-8") as f:
            json.dump(api, f, ensure_ascii=False, indent=2)
        print("%-12s -> %s.json  nodes=%d links=%d" % (mode + ":" + vfi, name,
                                                       len(wf["nodes"]), len(wf["links"])))
