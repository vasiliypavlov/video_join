#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Схема пайплайна video_join_v3 (RIFE только в зоне стыка) -> graph_diagram_v3.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(18, 12.6), dpi=120)
ax.set_xlim(0, 182)
ax.set_ylim(0, 130)
ax.axis("off")
fig.patch.set_facecolor("#f7f7fa")
ax.set_facecolor("#f7f7fa")

BOX = dict(boxstyle="round,pad=0.3,rounding_size=0.7", linewidth=1.4)
BOXES = []


def box(x, y, w, h, title, sub="", fc="#ffffff", ec="#5a5a72", fs=8.6):
    BOXES.append((x, y, w, h, title))
    ax.add_patch(FancyBboxPatch((x, y), w, h, facecolor=fc, edgecolor=ec, **BOX))
    if sub:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=fs, weight="bold", color="#1c1c28")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                fontsize=fs - 2.2, color="#4a4a60")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs, weight="bold", color="#1c1c28")


def path(points, color="#3a3a52", lw=1.3, ls="-"):
    for i in range(len(points) - 1):
        p1, p2 = points[i], points[i + 1]
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>" if i == len(points) - 2 else "-",
                                     mutation_scale=12, color=color, linewidth=lw,
                                     linestyle=ls, shrinkA=1, shrinkB=1))


BLUE, MAG, GREEN, OLIVE, DARK = "#dbe9fb", "#f6dcf6", "#dcf3df", "#f1eed4", "#d3ece2"
C_B, C_M, C_G, C_O, C_D = "#2f6fb5", "#9c4a9c", "#3e8b46", "#8a7b2a", "#2f7f63"
DASH = (0, (4, 3))

ax.text(6, 126, "video_join_v3  -  тот же стык, но RIFE работает только в зоне перехода",
        ha="left", va="center", fontsize=14, weight="bold", color="#1c1c28")
ax.text(6, 122.2,
        "пик RAM ~6.3 ГБ вместо ~12.3 ГБ, RIFE считает 47 кадров вместо 1163; таймлайн кадров и звука не меняется",
        ha="left", va="center", fontsize=9.4, color="#4a4a60")
ax.text(6, 119.4,
        "кадры: A[0..n-K-1] + ЗОНА(K) + B[K..m-1],  где ЗОНА = K-1 интерполированных кадров RIFE + последний кадр перехода",
        ha="left", va="center", fontsize=9.4, color="#4a4a60")

# --- источники (y 104..117)
box(12, 104, 36, 13, "VHS_LoadVideo", "Видео A (первое)", BLUE, C_B)
box(52, 104, 36, 13, "VHS_LoadVideo", "Видео B (второе)", BLUE, C_B)
box(92, 104, 36, 13, "VHS_VideoInfoLoaded", "fps / размер / кадры", BLUE, C_B)
box(132, 104, 36, 13, "SimpleMathInt+", "K = длина перехода", BLUE, C_B)

# --- математика (y 88..100)
box(12, 88, 36, 12, "SimpleMath+", "n - K", MAG, C_M)
box(52, 88, 36, 12, "SimpleMath+", "D1 = (n-K)/fps", MAG, C_M)
box(92, 88, 36, 12, "SimpleMath+", "W = K/fps", MAG, C_M)
box(132, 88, 36, 12, "SimpleMath+", "out fps = fps", MAG, C_M)

# --- нарезка (y 72..84)
box(12, 72, 36, 12, "ImageFromBatch+", "A: голова 0..n-K-1", MAG, C_M)
box(52, 72, 36, 12, "ImageFromBatch+", "A: хвост n-K..n-1", MAG, C_M)
box(92, 72, 36, 12, "ImageFromBatch+", "B: начало 0..K-1", MAG, C_M)
box(132, 72, 36, 12, "ImageFromBatch+", "B: хвост K..m-1", MAG, C_M)

# --- зона стыка (y 56..68)
box(12, 56, 36, 12, "TransitionMask+", "маска fade / in-out", GREEN, C_G)
box(52, 56, 36, 12, "ImageCompositeFromMaskBatch+", "A_tail x B_head (K)", GREEN, C_G)
box(92, 56, 36, 12, "RIFE VFI", "rife49.pth, xM: K -> 2K-1", DARK, C_D)
box(132, 56, 36, 12, "VHS_SelectEveryNthImage", "оставить интерполированные", DARK, C_D)

# --- сборка (y 40..52)
box(12, 40, 36, 12, "ImageFromBatch+", "последний кадр перехода", MAG, C_M)
box(52, 40, 36, 12, "ImageBatchMultiple+", "ЗОНА = K кадров", DARK, C_D)
box(92, 40, 36, 12, "ImageBatchMultiple+", "A + ЗОНА + B", DARK, C_D)
box(132, 40, 36, 12, "VHS_VideoCombine", "h264-mp4, fps, звук", DARK, C_D)

# --- аудио (y 22..34 и 4..16)
box(12, 22, 34, 12, "TrimAudioDuration", "A: до стыка (D1)", OLIVE, C_O)
box(50, 22, 34, 12, "TrimAudioDuration", "A: хвост (зона перехода)", OLIVE, C_O)
box(88, 22, 34, 12, "TrimAudioDuration", "B: начало (зона перехода)", OLIVE, C_O)
box(126, 22, 42, 12, "TrimAudioDuration", "B: остаток", OLIVE, C_O)
box(50, 4, 34, 12, "AudioMerge", "mean: кросс-фейд", OLIVE, C_O)
box(88, 4, 34, 12, "AudioConcat", "A + кросс-фейд", OLIVE, C_O)
box(126, 4, 42, 12, "AudioConcat", "финальный трек", OLIVE, C_O)

# --- связи
path([(30, 104), (30, 100)], C_B)
path([(44, 104), (44, 101.5), (70, 101.5), (70, 100)], C_B)
path([(110, 104), (110, 100)], C_B)
path([(100, 104), (100, 102.6), (60, 102.6), (60, 100)], C_B)
path([(150, 104), (150, 101.2), (30, 101.2), (30, 100)], C_B, ls=DASH)
path([(150, 101.2), (150, 74), (150, 74)], C_B, ls=DASH)
path([(110, 88), (110, 84)], C_M)
path([(30, 88), (30, 84)], C_M)
path([(48, 94), (52, 94)], C_M)
path([(30, 72), (30, 69), (110, 69), (110, 68)], C_M)
path([(70, 72), (70, 68)], C_M)
path([(110, 72), (110, 69.6), (90, 69.6), (90, 62)], C_M)
path([(168, 78), (172, 78), (172, 48), (128, 48)], C_M)
path([(48, 62), (52, 62)], C_G)
path([(88, 62), (92, 62)], C_D)
path([(128, 62), (132, 62)], C_D)
path([(150, 56), (150, 52), (70, 52), (70, 54)], DARK)
path([(30, 52), (30, 54), (70, 54)], MAG)
path([(88, 46), (92, 46)], C_D)
path([(128, 46), (132, 46)], C_D)
path([(150, 40), (150, 36)], C_D)

# --- аудио
path([(12, 109), (5, 109), (5, 28), (12, 28)], C_O)
path([(12, 110), (2, 110), (2, 19), (63, 19), (63, 22)], C_O)
path([(88, 108), (178, 108), (178, 19), (105, 19), (105, 22)], C_O)
path([(88, 109), (180, 109), (180, 8), (29, 8), (29, 22)], C_O)
path([(67, 22), (67, 16)], C_O)
path([(105, 22), (105, 20), (86, 20), (86, 12), (84, 12)], C_O)
path([(29, 22), (29, 21), (105, 21), (105, 16)], C_O)
path([(84, 10), (88, 10)], C_O)
path([(122, 10), (126, 10)], C_O)
path([(147, 16), (147, 22), (150, 22), (150, 40)], C_O)

for y, text in [(106, "ИСТОЧНИКИ"), (90, "АРИФМЕТИКА"), (74, "НАРЕЗКА"),
                (58, "ЗОНА СТЫКА"), (42, "СБОРКА"), (24, "АУДИО")]:
    ax.text(0.5, y + 6, text, ha="left", va="center", fontsize=8.2, color="#8a8aa0", rotation=90)


def overlap(a, b):
    ax_, ay, aw, ah, _ = a
    bx, by, bw, bh, _ = b
    return not (ax_ + aw <= bx or bx + bw <= ax_ or ay + ah <= by or by + bh <= ay)


clashes = [(a[4], b[4]) for i, a in enumerate(BOXES) for b in BOXES[i + 1:] if overlap(a, b)]
print("overlapping boxes:", clashes if clashes else "none")

plt.tight_layout()
plt.savefig("graph_diagram_v3.png", dpi=120, facecolor=fig.get_facecolor())
print("saved graph_diagram_v3.png")
