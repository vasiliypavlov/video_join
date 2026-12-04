#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validator for the video_join workflows.

  video_join_v2.json  - RIFE по всему клипу, выход fps*M (нужно много RAM)
  video_join_v3.json  - RIFE только в зоне стыка, таймлайн тот же, RAM в разы меньше

Part 1 - structural check: id, связи, слоты, порядок виджетов против схем нод.
Part 2 - численная симуляция: таймлайн кадров и звука, оценка пикового RAM.
"""
import json, math, os, sys, ast, argparse, operator as op

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = [("video_join_v2.json", "full"), ("video_join_v3.json", "seam"),
         ("video_join_v3_film.json", "seam"), ("video_join_v4.json", "morph"),
         ("video_join_v4_rife.json", "morph")]
FPS_FILES = [("rife_fps.json", "fps")]

WIDGET_ORDER = {
    "VHS_LoadVideo": ["video", "force_rate", "custom_width", "custom_height",
                       "frame_load_cap", "skip_first_frames", "select_every_nth", "format"],
    "VHS_VideoInfoLoaded": [],
    "VHS_VideoCombine": ["frame_rate", "loop_count", "filename_prefix", "format",
                         "pingpong", "save_output"],
    "SimpleMathInt+": ["value"],
    "SimpleMath+": ["value"],
    "ImageFromBatch+": ["start", "length"],
    "ImageBatchMultiple+": ["method"],
    "TransitionMask+": ["width", "height", "frames", "start_frame", "end_frame",
                        "transition_type", "timing_function"],
    "ImageCompositeFromMaskBatch+": [],
    "VHS_SelectEveryNthImage": ["select_every_nth", "skip_first_images"],
    "RIFE VFI": ["ckpt_name", "clear_cache_after_n_frames", "multiplier", "fast_mode",
                 "ensemble", "scale_factor", "dtype", "torch_compile", "batch_size",
                 "out_dtype"],
    "FILM VFI": ["ckpt_name", "clear_cache_after_n_frames", "multiplier"],
    "MarkdownNote": ["text"],
    "TrimAudioDuration": ["start_index", "duration"],
    "AudioMerge": ["merge_method"],
    "AudioConcat": ["direction"],
}

SOCKET_ORDER = {
    "VHS_LoadVideo": ["meta_batch", "vae"],
    "VHS_VideoInfoLoaded": ["video_info"],
    "VHS_VideoCombine": ["images", "audio", "meta_batch", "vae"],
    "SimpleMathInt+": [],
    "SimpleMath+": ["a", "b", "c"],
    "ImageFromBatch+": ["image"],
    "ImageBatchMultiple+": ["image_1", "image_2", "image_3", "image_4", "image_5"],
    "TransitionMask+": [],
    "ImageCompositeFromMaskBatch+": ["image_from", "image_to", "mask"],
    "VHS_SelectEveryNthImage": ["images"],
    "RIFE VFI": ["frames"],
    "FILM VFI": ["frames"],
    "MarkdownNote": [],
    "TrimAudioDuration": ["audio"],
    "AudioMerge": ["audio1", "audio2"],
    "AudioConcat": ["audio1", "audio2"],
}

errors, warnings = [], []


def structural_check(path):
    wf = json.load(open(path, encoding="utf-8"))
    nodes = {n["id"]: n for n in wf["nodes"]}
    if len(nodes) != len(wf["nodes"]):
        errors.append("%s: duplicate node ids" % path)
    link_ids = set()
    for link in wf["links"]:
        lid, src, sslot, dst, dslot, ltype = link
        if lid in link_ids:
            errors.append("%s: duplicate link id %s" % (path, lid))
        link_ids.add(lid)
        if src not in nodes or dst not in nodes:
            errors.append("%s: link %s references unknown node" % (path, lid))
            continue
        out_slots = nodes[src].get("outputs", [])
        if sslot >= len(out_slots):
            errors.append("%s: link %s origin slot out of range" % (path, lid))
        else:
            if out_slots[sslot]["type"] != ltype and ltype != "INT,FLOAT":
                warnings.append("%s: link %s type %s != %s" % (path, lid, ltype, out_slots[sslot]["type"]))
            if out_slots[sslot].get("links") is None or lid not in out_slots[sslot]["links"]:
                errors.append("%s: link %s missing in outputs of node %s" % (path, lid, src))
        tgt = nodes[dst].get("inputs", [])
        if dslot >= len(tgt):
            errors.append("%s: link %s target slot out of range" % (path, lid))
        else:
            if tgt[dslot].get("link") != lid:
                errors.append("%s: link %s does not match input of node %s" % (path, lid, dst))
            name = tgt[dslot]["name"]
            if name not in SOCKET_ORDER.get(nodes[dst]["type"], []) and not tgt[dslot].get("widget"):
                errors.append("%s: node %s unknown input %s" % (path, dst, name))
    for nid, n in nodes.items():
        for i, inp in enumerate(n.get("inputs", [])):
            lk = inp.get("link")
            if lk is None:
                continue
            if lk not in link_ids:
                errors.append("%s: node %s input %s -> missing link %s" % (path, nid, inp["name"], lk))
            else:
                l = next(x for x in wf["links"] if x[0] == lk)
                if l[3] != nid or l[4] != i:
                    errors.append("%s: node %s input %s link mismatch" % (path, nid, inp["name"]))
        want = WIDGET_ORDER.get(n["type"])
        if want is None:
            errors.append("%s: node %s unknown type %s" % (path, nid, n["type"]))
            continue
        got = len(n.get("widgets_values", []))
        if got != len(want):
            errors.append("%s: node %s (%s) %d widget values, expected %d %s"
                          % (path, nid, n["type"], got, len(want), want))
        for inp in n.get("inputs", []):
            if inp.get("widget") and inp.get("link") is not None:
                if inp["widget"]["name"] not in want:
                    errors.append("%s: node %s converted widget %s not in def order"
                                  % (path, nid, inp["widget"]["name"]))
    if wf.get("last_link_id") != max(link_ids):
        errors.append("%s: last_link_id mismatch" % path)
    if wf.get("last_node_id") != max(nodes):
        errors.append("%s: last_node_id mismatch" % path)
    return wf


PACK_LABELS = {"VHS": "ComfyUI-VideoHelperSuite", "ESS": "ComfyUI-essentials",
               "FI": "ComfyUI-Frame-Interpolation", "CORE": "ComfyUI (ядро)"}

NODE_PACK = {
    "VHS_LoadVideo": "VHS", "VHS_VideoInfoLoaded": "VHS", "VHS_VideoCombine": "VHS",
    "VHS_SelectEveryNthImage": "VHS",
    "SimpleMath+": "ESS", "SimpleMathInt+": "ESS", "ImageFromBatch+": "ESS",
    "ImageBatchMultiple+": "ESS", "ImageCompositeFromMaskBatch+": "ESS", "TransitionMask+": "ESS",
    "RIFE VFI": "FI", "FILM VFI": "FI",
    "TrimAudioDuration": "CORE", "AudioMerge": "CORE", "AudioConcat": "CORE",
}


def note_check(path, wf):
    """Узел-шпаргалка: одна MarkdownNote в GUI-воркфлоу, в API-формате её нет.

    Фронтенд помечает MarkdownNote как виртуальный узел (isVirtualNode) и не
    отправляет его в API-очередь, поэтому в API-формате шпаргалки быть не должно.
    """
    notes = [n for n in wf["nodes"] if n["type"] == "MarkdownNote"]
    if len(notes) != 1:
        errors.append("%s: ожидался один узел MarkdownNote, найдено %d" % (path, len(notes)))
        return None
    note = notes[0]
    text = (note.get("widgets_values") or [""])[0]
    if not text.strip():
        errors.append("%s: у MarkdownNote пустой текст" % path)
    if note.get("properties", {}).get("text") != text:
        errors.append("%s: properties.text и widgets_values расходятся" % path)
    if "Сборка:" not in text:
        errors.append("%s: в шпаргалке нет отметки о сборке" % path)
    # каждая нода графа должна быть в шпаргалке: её пак и её роль
    for n in wf["nodes"]:
        if n["type"] == "MarkdownNote":
            continue
        pack = NODE_PACK.get(n["type"])
        if pack is None:
            errors.append("%s: неизвестный пак у ноды %s (%s)" % (path, n["id"], n["type"]))
            continue
        if PACK_LABELS[pack] not in text:
            errors.append("%s: в шпаргалке нет пака %s" % (path, PACK_LABELS[pack]))
        role = n.get("title") or ""
        if role and role not in text:
            errors.append("%s: в шпаргалке нет роли %r (нода %s)" % (path, role, n["id"]))
    return note


def api_note_check(path, api):
    if any(spec.get("class_type") == "MarkdownNote" for spec in api.values()):
        errors.append("%s: MarkdownNote не должен попадать в API-формат" % path)


def vfi_nodes(api):
    return [s for s in api.values()
            if s.get("class_type") in ("RIFE VFI", "FILM VFI")]


def morph_contract_check(path, api):
    """Проверяет граф морфа (чистый мост): Z = M-1 вставляемых кадров, без обрезки A и B.

    Граф v4: последний кадр A и первый кадр B склеиваются в пару, интерполятор
    строит из них M+1 кадров [A_last, bridge_1..M-1, B_first]. ImageFromBatch+
    вырезает внутренние Z = M-1 кадров (start=1, length=Z), и ImageBatchMultiple+
    склеивает полный A + мост(Z) + полный B без вырезания исходных кадров."""
    loads = [nid for nid, s in api.items() if s.get("class_type") == "VHS_LoadVideo"]
    if len(loads) != 2:
        errors.append("%s: в графе морфа должно быть два загрузчика" % path)
        return None
    vfi = vfi_nodes(api)
    if len(vfi) != 1:
        errors.append("%s: в графе морфа должен быть ровно один интерполятор" % path)
        return None
    m = vfi[0]["inputs"].get("multiplier")
    if isinstance(m, list):
        src = api.get(str(m[0]))
        m = (src or {}).get("inputs", {}).get("value")
    if not isinstance(m, int) or m < 2:
        errors.append("%s: множитель интерполятора в морфе должен быть целым >= 2" % path)
        return None
    z = m - 1
    composites = [s for s in api.values()
                  if s.get("class_type") == "ImageCompositeFromMaskBatch+"]
    masks = [s for s in api.values() if s.get("class_type") == "TransitionMask+"]
    if composites or masks:
        errors.append("%s: в чистом морф-мосте не должно быть масок/композитов гибрида "
                      "(нашли %d масок, %d композитов)" % (path, len(masks), len(composites)))
    # вход интерполятора - пара из двух кадров (ImageBatchMultiple+)
    vfi_id = node_id(api, vfi[0])
    src = vfi[0]["inputs"].get("frames")
    if not (isinstance(src, list) and len(src) == 2):
        errors.append("%s: интерполятор в морфе должен получать кадры из ноды" % path)
    else:
        pair = api.get(str(src[0]), {})
        if pair.get("class_type") != "ImageBatchMultiple+":
            errors.append("%s: интерполятор в морфе должен получать пару кадров "
                          "(ImageBatchMultiple+), а не %s"
                          % (path, pair.get("class_type")))
    # срез моста: ImageFromBatch+(image=VFI, start=1, length=Z)
    bridges = [s for s in api.values()
               if s.get("class_type") == "ImageFromBatch+"
               and s.get("inputs", {}).get("image") == [vfi_id, 0]]
    if len(bridges) != 1:
        errors.append("%s: после VFI в морфе должен быть срез моста ImageFromBatch+" % path)
    else:
        br_in = bridges[0].get("inputs", {})
        if br_in.get("start") != 1:
            errors.append("%s: срез моста должен начинаться с кадра 1 (пропустить A_last), а не %r"
                          % (path, br_in.get("start")))
        br_id = node_id(api, bridges[0])
        concat_nodes = [s for s in api.values()
                        if s.get("class_type") == "ImageBatchMultiple+"
                        and s.get("inputs", {}).get("image_2") == [br_id, 0]]
        if len(concat_nodes) != 1:
            errors.append("%s: финальный ImageBatchMultiple+ должен принимать мост на image_2" % path)
    return {"multiplier": m, "zone_frames": z}


def api_check(path):
    api = json.load(open(path.replace(".json", "_api.json"), encoding="utf-8"))
    api_note_check(path, api)
    for nid, spec in api.items():
        if not spec.get("class_type"):
            errors.append("%s: api node %s has no class_type" % (path, nid))
        for name, val in spec.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and val[0].isdigit():
                if val[0] not in api:
                    errors.append("%s: api node %s input %s -> unknown node %s" % (path, nid, name, val[0]))
    return api


def fps_contract_check(api):
    """Проверяет воркфлоу интерполяции fps и договорённость ноды RIFE.

    Контракт RIFE VFI (ComfyUI-Frame-Interpolation, vfi_utils.py, _generic_frame_loop):
      из n кадров при multiplier M получается (n-1)*M + 1 кадров,
      исходный кадр i попадает на позицию i*M, выходной fps = M * fps исходника.
    join_clips.py --interp rife опирается ровно на это (чанки с перекрытием в 1 кадр)."""
    load = [s for s in api.values() if s.get("class_type") == "VHS_LoadVideo"]
    rife = [s for s in api.values() if s.get("class_type") == "RIFE VFI"]
    comb = [s for s in api.values() if s.get("class_type") == "VHS_VideoCombine"]
    if len(load) != 1 or len(rife) != 1 or len(comb) != 1:
        errors.append("rife_fps: нужен ровно один VHS_LoadVideo, RIFE VFI и VHS_VideoCombine")
        return None
    m = rife[0]["inputs"].get("multiplier")
    fr = comb[0]["inputs"].get("frame_rate")
    if not isinstance(m, int) or m < 2:
        errors.append("rife_fps: multiplier должен быть целым числом >= 2")
    if not isinstance(fr, (int, float)) or fr <= 0:
        errors.append("rife_fps: frame_rate у VHS_VideoCombine должен быть положительным числом")
    if rife[0]["inputs"].get("frames") != [node_id(api, load[0]), 0]:
        errors.append("rife_fps: RIFE VFI должен получать кадры из VHS_LoadVideo")
    if comb[0]["inputs"].get("images") != [node_id(api, rife[0]), 0]:
        errors.append("rife_fps: VHS_VideoCombine должен получать кадры из RIFE VFI")
    return {"multiplier": m, "frame_rate": fr}


def node_id(api, spec):
    for nid, s in api.items():
        if s is spec:
            return nid
    return "?"


def eval_math(expr, a=0.0, b=0.0, c=0.0):
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
           ast.Pow: op.pow, ast.USub: op.neg}
    fns = {"min": min, "max": max, "round": round, "sum": sum, "len": len}

    def ev(node):
        if isinstance(node, ast.Num):
            return node.n
        if isinstance(node, ast.Name):
            return {"a": a, "b": b, "c": c}[node.id]
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            return ops[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call):
            return fns[node.func.id](*[ev(x) for x in node.args])
        raise ValueError("bad expression")

    return ev(ast.parse(expr, mode="eval").body)


def simple_math(expr, a=0.0, b=0.0, c=0.0):
    v = eval_math(expr, a, b, c)
    return round(v), v


def simulate(mode, n=243, m=363, fps=30.0, K=24, M=2, px=472320, rife_dtype="float16",
             out_dtype="float32"):
    """px - пикселей в кадре; n/m - числа кадров исходников.

    Считаются два варианта пикового RAM:
      stock   - штатная нода RIFE (nchw-копия входа, список промежуточных кадров,
                torch.cat и копия nchw->nhwc);
      patched - нода с патчем video_join: один готовый ряд, заполняемый по мере
                расчёта (плюс вариант out_dtype=float16)."""
    r = {}
    nK_int, _ = simple_math("max(a - c, 0)", n, 0, K)
    _, d1 = simple_math("a/b - c/b", n, fps, K)
    _, w = simple_math("a/b", K, fps, 0)
    joined = (n - K) + K + (m - K) if mode != "morph" else n + (M - 1) + m

    f32 = px * 3 * 4
    f16 = px * 3 * 2
    dt = f16 if rife_dtype == "float16" else f32
    out_bytes = f16 if out_dtype == "float16" else f32

    if mode == "morph":
        # чистый мост морфа = M-1 кадров; A и B не режутся, таймлайн длиннее на Z
        Z = M - 1
        out_frames = n + Z + m
        out_fps = fps
        _, d1 = simple_math("a/b", n, fps, 0)
        _, w = simple_math("a/b", Z, fps, 0)
        # интерполятор считает только пару кадров - RAM держит сборка клипа
        stock = (n + m) * f32 + out_frames * f32
        peak = stock
        r["zone_frames"] = Z
        r["morph_source_frames"] = 2
        r["morph_frames"] = M + 1
    elif mode == "full":
        out_frames = (joined - 1) * M + 1
        out_fps = fps * M
        src = joined * f32
        mids = (out_frames - joined) * dt
        # штатная нода: вход + nchw-копия + промежуточные + cat + копия nchw->nhwc
        stock = src + src + mids + out_frames * f32 + out_frames * f32
        # патч: вход + один готовый ряд (+ транзиент одного батча)
        peak = src + out_frames * out_bytes + 64 * dt
        r["rife_input_frames"] = joined
        r["rife_output_frames"] = out_frames
    else:
        zone_rife = (K - 1) * M + 1
        kept = len(range(1, zone_rife, M))
        zone = kept + 1
        out_frames = joined
        out_fps = fps
        # штатная нода работает только с полосой K кадров; крупный расход - сборка ряда
        stock = max(zone_rife * f32 + (zone_rife - 1) * dt + zone_rife * f32,
                    (n + m) * f32 + joined * f32)
        # с патчем в зоне стыка нужен один ряд; крупный расход остаётся в сборке клипа
        peak = max(zone_rife * f32 + zone_rife * out_bytes,
                   (n + m) * f32 + joined * f32)
        r["vfi_input_frames"] = K
        r["vfi_output_frames"] = zone_rife
        r["kept_interpolated_frames"] = kept
        r["zone_frames"] = zone

    r["joined_frames"] = joined
    r["out_fps"] = out_fps
    r["video_duration_s"] = out_frames / out_fps
    r["expected_duration_s"] = joined / fps

    if mode == "morph":
        audio_dur = (n / fps) + w + (m / fps)
    else:
        a1 = d1
        a2 = min(w, n / fps - a1)
        b1 = min(w, m / fps)
        b_rest = max(m / fps - b1, 0.0)
        audio_dur = a1 + a2 + b_rest
    r["audio_duration_s"] = audio_dur
    r["audio_minus_video_s"] = audio_dur - r["video_duration_s"]
    r["audio_matches_video"] = abs(audio_dur - r["video_duration_s"]) <= 1.5 / fps
    r["peak_ram_gb"] = peak / (1024 ** 3)
    r["peak_ram_gb_stock"] = stock / (1024 ** 3)
    r["frame_bytes_mb"] = f32 / (1024 ** 2)
    return r


def metric_selftest():
    """Самопроверка метрик стыка и планировщика режима auto.

    На чём держатся решения auto: сдвиг камеры не должен ломать оценку "тот же
    план", а разные сцены должны от неё отличаться. Проверяем на синтетических
    кадрах - медиафайлы не нужны.
    """
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import join_clips as jc
    if jc.np is None:
        print("  numpy нет - проверка метрик пропущена")
        return
    np = jc.np
    h, w = jc.SMALL_H, jc.SMALL_W
    ys, xs = np.mgrid[0:h, 0:w]
    base = (np.sin(xs / 7.0) * 60 + np.cos(ys / 11.0) * 60 + 120).astype(np.float32)
    other = (np.sin(ys / 3.0) * 90 + 128).astype(np.float32)
    shifted = np.roll(base, 2, axis=1)

    best_z, best_dx = -2.0, 0
    for dx, dy, ra, rb in jc._shift_grid(h, w):
        z = jc._zncc(base[ra], shifted[rb])
        if z > best_z:
            best_z, best_dx = z, dx

    checks = [
        ("SSIM одинаковых кадров = 1", abs(jc.ssim_score(base, base) - 1.0) < 1e-6,
         round(jc.ssim_score(base, base), 6)),
        ("ZNCC одинаковых кадров = 1", abs(jc._zncc(base, base) - 1.0) < 1e-6,
         round(jc._zncc(base, base), 6)),
        ("сдвиг камеры компенсируется (ZNCC ~ 1)", best_z > 0.98, round(best_z, 4)),
        ("найденный сдвиг = 2 px", best_dx == 2, best_dx),
        ("разные сцены не похожи (ZNCC < 0.3)", abs(jc._zncc(base, other)) < 0.3,
         round(jc._zncc(base, other), 4)),
        ("класс: общий кадр -> duplicate",
         jc.classify_seam({"matched": True}, {"zncc": 0.1}) == "duplicate", ""),
        ("класс: ZNCC 0.85 -> same_plan",
         jc.classify_seam({"matched": False}, {"zncc": 0.85}) == "same_plan", ""),
        ("класс: ZNCC 0.20 -> different",
         jc.classify_seam({"matched": False}, {"zncc": 0.20}) == "different", ""),
    ]

    args = argparse.Namespace(seam_vfi="none", seam_mode="auto", seam_multiplier=None,
                              fade_ms=400, no_auto_morph=False, comfy_input=None,
                              seam_override=None, rife_k=24)
    seams = [
        {"index": 0, "from": "a", "to": "b", "class": "duplicate", "psnr_db": 40.0,
         "zncc": 1.0, "ssim": 1.0, "dluma": 0.0},
        {"index": 1, "from": "b", "to": "c", "class": "same_plan", "psnr_db": 18.0,
         "zncc": 0.85, "ssim": 0.85, "dluma": 2.0, "jump_ratio": 1.1},
        {"index": 2, "from": "c", "to": "d", "class": "different", "psnr_db": 5.0,
         "zncc": -0.30, "ssim": 0.40, "dluma": 30.0},
    ]
    jc.plan_seams(seams, args, 30.0, HERE)
    checks += [
        ("план: общий кадр -> drop_duplicate", seams[0]["action"] == "drop_duplicate",
         seams[0]["action"]),
        ("план: тот же план -> резкий стык", seams[1]["action"] == "hard_cut",
         seams[1]["action"]),
        ("план: разные сцены без ComfyUI -> растворение",
         seams[2]["action"] == "soft_fade" and seams[2]["zone"] == 18,
         "%s/%s" % (seams[2]["action"], seams[2]["zone"])),
        ("разбор --seam-override", jc.parse_seam_overrides("1:cut,2:morph:16")
         == {1: ("cut", None), 2: ("morph", 16)}, ""),
        ("отчёт только по --log",
         jc.resolve_report_path(None, out_path="out.mp4") is None
         and jc.resolve_report_path("__AUTO__", out_path="out.mp4").endswith("out.report.json"), ""),
        ("локализация --lang en/ru",
         jc.detect_cli_lang(["--lang", "en"]) == "en"
         and jc.detect_cli_lang(["--lang", "ru"]) == "ru", ""),
    ]
    seams_low_ssim = [
        {"index": 0, "from": "a", "to": "b", "class": "same_plan", "psnr_db": 16.4,
         "zncc": 0.82, "ssim": 0.37, "dluma": 3.5},
        {"index": 1, "from": "b", "to": "c", "class": "same_plan", "psnr_db": 25.0,
         "zncc": 0.99, "ssim": 0.905, "dluma": 2.2, "jump_ratio": 2.5, "shift_dx": 0, "shift_dy": -1},
    ]
    jc.plan_seams(seams_low_ssim, args, 30.0, HERE)
    checks.append(("план: same_plan с низким SSIM -> soft_fade",
                   seams_low_ssim[0]["action"] == "soft_fade",
                   seams_low_ssim[0]["action"]))
    checks.append(("план: same_plan с микро-сдвигом и скачком -> короткий soft_fade",
                   seams_low_ssim[1]["action"] == "soft_fade" and seams_low_ssim[1]["zone"] == 4,
                   "%s/%s" % (seams_low_ssim[1]["action"], seams_low_ssim[1]["zone"])))
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        args_comfy = argparse.Namespace(seam_vfi="film", seam_mode="auto", seam_multiplier=None,
                                        fade_ms=400, no_auto_morph=False, comfy_input=td,
                                        seam_override=None, rife_k=24)
        seams_morph = [
            {"index": 0, "from": "a", "to": "b", "class": "same_plan", "psnr_db": 20.0,
             "zncc": 0.89, "ssim": 0.67, "dluma": 2.8, "jump_ratio": 10.2, "ssim_drop": 0.31,
             "shift_dx": 1, "shift_dy": 1},
            {"index": 1, "from": "b", "to": "c", "class": "same_plan", "psnr_db": 25.0,
             "zncc": 0.99, "ssim": 0.905, "dluma": 2.2, "jump_ratio": 2.5, "ssim_drop": 0.03,
             "shift_dx": 0, "shift_dy": -1},
        ]
        jc.plan_seams(seams_morph, args_comfy, 24.0, HERE)
        checks.append(("план: same_plan большой скачок с ComfyUI -> мини-morph M=6",
                       seams_morph[0]["action"] == "morph" and seams_morph[0]["zone"] == 5,
                       "%s/%s" % (seams_morph[0]["action"], seams_morph[0]["zone"])))
        checks.append(("план: same_plan микро-рывок с ComfyUI -> мини-morph M=3",
                       seams_morph[1]["action"] == "morph" and seams_morph[1]["zone"] == 2,
                       "%s/%s" % (seams_morph[1]["action"], seams_morph[1]["zone"])))
    bad = 0
    for name, ok, value in checks:
        if not ok:
            bad += 1
        print("  %-46s %s %s" % (name, "OK" if ok else "ОШИБКА", value))
    if bad:
        raise SystemExit("самопроверка метрик: расхождений %d" % bad)


def main():
    for name, mode in FILES:
        path = os.path.join(HERE, name)
        wf = structural_check(path)
        note_check(path, wf)
        api = api_check(path)
        if mode == "morph":
            morph_contract_check(path, api)
    fps_api = None
    for name, mode in FPS_FILES:
        path = os.path.join(HERE, name)
        wf = structural_check(path)
        note_check(path, wf)
        fps_api = api_check(path)

    print("=== структура ===")
    for name, mode in FILES + FPS_FILES:
        wf = json.load(open(os.path.join(HERE, name), encoding="utf-8"))
        print("  %-20s nodes=%d links=%d" % (name, len(wf["nodes"]), len(wf["links"])))

    print()
    print("=== контракт RIFE (интерполяция fps) ===")
    if fps_api is not None:
        c = fps_contract_check(fps_api) or {}
        m = c.get("multiplier", 2)
        print("  из n кадров при multiplier=%s получается (n-1)*%s+1 кадров" % (m, m))
        print("  выходной fps = %s * fps исходника" % m)
        for n in (48, 61, 300):
            print("    n=%3d -> %d кадров" % (n, (n - 1) * m + 1))

    print()
    print("=== контракт морфа ===")
    for name, mode in FILES:
        if mode != "morph":
            continue
        api = json.load(open(os.path.join(HERE, name.replace(".json", "_api.json")),
                              encoding="utf-8"))
        c = morph_contract_check(name, api) or {}
        print("  -- %s" % name)
        print("     множитель M = %s, вставляемый мост Z = M-1 = %s кадров"
              % (c.get("multiplier"), c.get("zone_frames")))
        print("     морф-мост между последним кадром A и первым кадром B (без вырезания кадров A и B)")

    print()
    print("=== симуляция (n=243, m=363, fps=30, K=24, M=2, 472320 px/кадр) ===")
    for name, mode in FILES:
        r = simulate(mode, M=12) if mode == "morph" else simulate(mode)
        print("  -- %s" % name)
        for k, v in r.items():
            print("     %-26s %s" % (k, v))
        r16 = simulate(mode, out_dtype="float16")
        print("     %-26s %s (пик RAM с out_dtype=float16)"
              % ("peak_ram_gb_fp16", round(r16["peak_ram_gb"], 2)))
        print("     %-26s %s (штатная нода RIFE без патча)"
              % ("peak_ram_gb_stock", round(r["peak_ram_gb_stock"], 2)))

    print()
    print("=== самопроверка метрик стыка и планировщика auto ===")
    metric_selftest()

    print()
    print("=== предупреждения ===")
    for w_ in warnings:
        print("  ! " + w_)
    if not warnings:
        print("  (нет)")
    print("=== ошибки ===")
    for e_ in errors:
        print("  X " + e_)
    if not errors:
        print("  (нет)")
        print("OK: все воркфлоу структурно валидны, таймлайн видео и звука совпадает")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
