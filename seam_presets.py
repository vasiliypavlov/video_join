#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seam_presets.py - единый каталог именованных пресетов и шагов подстройки стыков.

Используется одновременно в join_clips.py (полуавтоматический диалог,
--seam-preset, --seam-override, JSON-отчёт) и prepare_showcase.py (витрина).
"""

SEAM_PRESETS = {
    "exact": {
        "family": "exact",
        "kind": "none",
        "value": None,
        "action": "drop_duplicate",
        "label_en": "exact (frame-to-frame)",
        "label_ru": "точно (кадр в кадр)",
    },
    "cut": {
        "family": "cut",
        "kind": "none",
        "value": None,
        "action": "hard_cut",
        "label_en": "hard cut (0f)",
        "label_ru": "резкий стык (0 к.)",
    },
    "fade_short": {
        "family": "fade",
        "kind": "ms",
        "value": 120,
        "action": "soft_fade",
        "label_en": "short",
        "label_ru": "короткое",
    },
    "fade_medium": {
        "family": "fade",
        "kind": "ms",
        "value": 400,
        "action": "soft_fade",
        "label_en": "medium",
        "label_ru": "среднее",
    },
    "fade_long": {
        "family": "fade",
        "kind": "ms",
        "value": 600,
        "action": "soft_fade",
        "label_en": "long",
        "label_ru": "длинное",
    },
    "crossfade_short": {
        "family": "crossfade",
        "kind": "frames",
        "value": 8,
        "action": "vfi_morph",
        "label_en": "short",
        "label_ru": "короткий",
    },
    "crossfade_medium": {
        "family": "crossfade",
        "kind": "frames",
        "value": 16,
        "action": "vfi_morph",
        "label_en": "medium",
        "label_ru": "средний",
    },
    "crossfade_long": {
        "family": "crossfade",
        "kind": "frames",
        "value": 24,
        "action": "vfi_morph",
        "label_en": "long",
        "label_ru": "длинный",
    },
    "morph_short": {
        "family": "morph",
        "kind": "mult",
        "value": 3,
        "action": "morph",
        "label_en": "short",
        "label_ru": "короткий",
    },
    "morph_medium": {
        "family": "morph",
        "kind": "mult",
        "value": 5,
        "action": "morph",
        "label_en": "medium",
        "label_ru": "средний",
    },
    "morph_large": {
        "family": "morph",
        "kind": "mult",
        "value": 6,
        "action": "morph",
        "label_en": "large",
        "label_ru": "крупный",
    },
    "morph_long": {
        "family": "morph",
        "kind": "mult",
        "value": 12,
        "action": "morph",
        "label_en": "long",
        "label_ru": "длинный",
    },
}

FAMILY_PRESETS = {
    "fade": ("fade_short", "fade_medium", "fade_long"),
    "crossfade": ("crossfade_short", "crossfade_medium", "crossfade_long"),
    "morph": ("morph_short", "morph_medium", "morph_large", "morph_long"),
}

STEP_LADDERS = {
    "fade": (120, 250, 400, 600, 900, 1200),
    "crossfade": (4, 8, 12, 16, 24, 36, 48),
    "morph": (2, 3, 4, 5, 6, 8, 12, 16, 24),
}

ACTION_TO_FAMILY = {
    "drop_duplicate": "exact",
    "exact": "exact",
    "hard_cut": "cut",
    "cut": "cut",
    "soft_fade": "fade",
    "fade": "fade",
    "vfi_morph": "crossfade",
    "crossfade": "crossfade",
    "morph": "morph",
}

SHOWCASE_MORPH_M = SEAM_PRESETS["morph_long"]["value"]
SHOWCASE_XFADE_MS = SEAM_PRESETS["fade_short"]["value"]


def ms_to_frames(ms, fps):
    """Пересчитывает миллисекунды растворения в кадры для данного fps (>= 1)."""
    return max(1, int(round(float(ms) / 1000.0 * float(fps or 24.0))))


def frames_to_ms(frames, fps):
    """Пересчитывает кадры растворения в целые миллисекунды для данного fps."""
    return max(1, int(round(float(frames) * 1000.0 / float(fps or 24.0))))


def preset_to_choice(name, fps=24.0):
    """Преобразует имя пресета в (action_key, value, meta) для _apply_seam_choice."""
    key = (name or "").strip().lower()
    if key not in SEAM_PRESETS:
        raise KeyError("unknown preset: %s" % name)
    p = SEAM_PRESETS[key]
    fam = p["family"]
    if p["kind"] == "ms":
        return fam, ms_to_frames(p["value"], fps), {"preset": key, "fade_ms": int(p["value"])}
    if p["kind"] in ("frames", "mult"):
        return fam, int(p["value"]), {"preset": key}
    return fam, None, {"preset": key}


def preset_option_label(name, fps=24.0, lang="en"):
    """Короткая подпись пресета для экрана 2 диалога."""
    p = SEAM_PRESETS[name]
    lbl = p["label_en"] if lang != "ru" else p["label_ru"]
    if p["kind"] == "ms":
        f = ms_to_frames(p["value"], fps)
        unit = "f" if lang != "ru" else "к."
        ms_u = "ms" if lang != "ru" else "мс"
        return "%s (%d %s, %d%s)" % (lbl, p["value"], ms_u, f, unit)
    if p["kind"] == "frames":
        return "%s (K=%d)" % (lbl, p["value"])
    if p["kind"] == "mult":
        m = p["value"]
        bridge = m - 1
        unit = "bridge +%df" if lang != "ru" else "мост +%d к."
        return "%s (M=%d, %s)" % (lbl, m, unit % bridge)
    return lbl


def nearest_preset_for_seam(seam, fps=24.0):
    """Возвращает имя ближайшего канонического пресета для записи стыка."""
    explicit = seam.get("preset")
    if explicit in SEAM_PRESETS and seam.get("preset_explicit_match"):
        return explicit
    act = seam.get("action")
    if act == "drop_duplicate":
        return "exact"
    if act == "hard_cut":
        return "cut"
    if act == "soft_fade":
        ms = seam.get("fade_ms")
        if ms is None:
            ms = frames_to_ms(max(1, int(seam.get("zone") or 1)), fps)
        return min(FAMILY_PRESETS["fade"], key=lambda k: abs(SEAM_PRESETS[k]["value"] - ms))
    if act == "vfi_morph":
        z = max(2, int(seam.get("zone") or 24))
        return min(FAMILY_PRESETS["crossfade"], key=lambda k: abs(SEAM_PRESETS[k]["value"] - z))
    if act == "morph":
        m = int(seam.get("multiplier") or (max(1, int(seam.get("zone") or 11)) + 1))
        return min(FAMILY_PRESETS["morph"], key=lambda k: abs(SEAM_PRESETS[k]["value"] - m))
    return "cut"


def step_seam_value(seam, direction, fps=24.0, lang="en"):
    """Шаг длительности [-1 / +1] внутри текущего семейства стыка.

    Возвращает (action_key, new_value, meta_dict, warning_msg_or_None).
    Для cut/exact (0 кадров) ничего не меняет и возвращает пояснение.
    """
    fam = ACTION_TO_FAMILY.get(seam.get("action"), "cut")
    if fam not in STEP_LADDERS:
        msg = (
            "step applies to transitions with length (fade / crossfade / morph)"
            if lang != "ru"
            else "шаг работает только для переходов с длиной (fade / crossfade / morph)"
        )
        return fam, None, {}, msg

    ladder = STEP_LADDERS[fam]
    if fam == "fade":
        cur = seam.get("fade_ms")
        if cur is None:
            cur = frames_to_ms(max(1, int(seam.get("zone") or 1)), fps)
        # Приближение к ближайшей ступени в пределах ~0.65 кадра, чтобы "-" с 625мс сразу вёл на 400мс
        frame_ms = 1000.0 / float(fps or 24.0)
        nearest_r = min(ladder, key=lambda v: abs(v - cur))
        if abs(nearest_r - cur) <= 0.65 * frame_ms:
            cur = nearest_r
    elif fam == "crossfade":
        cur = max(2, int(seam.get("zone") or 24))
    else:
        cur = int(seam.get("multiplier") or (max(1, int(seam.get("zone") or 11)) + 1))

    if direction < 0:
        smaller = [v for v in ladder if v < cur]
        if not smaller:
            msg = (
                "already at minimum step (%s)" % ladder[0]
                if lang != "ru"
                else "уже минимальный шаг (%s)" % ladder[0]
            )
            return fam, None, {}, msg
        nxt = smaller[-1]
    else:
        bigger = [v for v in ladder if v > cur]
        if not bigger:
            msg = (
                "already at maximum step (%s)" % ladder[-1]
                if lang != "ru"
                else "уже максимальный шаг (%s)" % ladder[-1]
            )
            return fam, None, {}, msg
        nxt = bigger[0]

    # Точное имя пресета, если попали на опорную ступень
    matched_preset = None
    for p_name in FAMILY_PRESETS[fam]:
        if SEAM_PRESETS[p_name]["value"] == nxt:
            matched_preset = p_name
            break

    if fam == "fade":
        val = ms_to_frames(nxt, fps)
        meta = {"fade_ms": int(nxt)}
        if matched_preset:
            meta["preset"] = matched_preset
        return fam, val, meta, None
    meta = {"preset": matched_preset} if matched_preset else {}
    return fam, int(nxt), meta, None


def metric_conflict_warning(seam, action_key, value, fps=24.0, lang="en"):
    """Неблокирующее предупреждение, если выбранный переход спорит с метриками стыка."""
    cls = seam.get("class")
    ssim = seam.get("ssim")
    if cls == "duplicate" and action_key in ("fade", "crossfade", "morph"):
        return (
            "Notice: frames already match as duplicate; transition zone trims/blends identical frames (exact is cleaner)."
            if lang != "ru"
            else "Внимание: кадры совпадают (дубль); зона перехода смешает/срежет одинаковые кадры (exact чище)."
        )
    if cls == "different":
        is_short_fade = (action_key == "fade" and frames_to_ms(value or 1, fps) <= 160)
        if action_key in ("cut", "exact") or is_short_fade:
            return (
                "Notice: metrics detect different scenes (low ZNCC*/SSIM*); sharp cut or ultra-short fade may feel abrupt."
                if lang != "ru"
                else "Внимание: по метрикам это разные планы (низкие ZNCC*/SSIM*); резкий стык или слишком короткий fade может смотреться жёстко."
            )
    if cls == "same_plan":
        if (ssim is not None and ssim >= 0.78) and (
            (action_key == "morph" and (value or 12) >= 8)
            or (action_key == "crossfade" and (value or 24) >= 16)
        ):
            return (
                "Notice: shots are closely aligned (high SSIM*); long VFI morph/crossfade may smear moving details."
                if lang != "ru"
                else "Внимание: план почти совпадает (высокий SSIM*); длинный VFI morph/crossfade может смазать движение."
            )
    return None
