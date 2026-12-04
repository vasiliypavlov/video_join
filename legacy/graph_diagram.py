#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Схема пайплайна video_join_v2 -> graph_diagram.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(18, 11.8), dpi=120)
ax.set_xlim(0, 182)
ax.set_ylim(0, 118)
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

ax.text(6, 114, "video_join_v2  -  бесшовная склейка двух видео: RIFE VFI (rife49.pth) + аудиодорожка",
        ha="left", va="center", fontsize=14, weight="bold", color="#1c1c28")
ax.text(6, 110.2,
        "кадры: A[0..n-K-1] + переход(K) + B[K..m-1]   ->   RIFE по всему ряду   ->   кодирование с fps*M",
        ha="left", va="center", fontsize=9.2, color="#4a4a60")
ax.text(6, 107.4,
        "аудио: A(до стыка) + кросс-фейд(A-хвост, B-начало) + B(остаток)   |   n, m - числа кадров; K - длина перехода; M - множитель RIFE",
        ha="left", va="center", fontsize=9.2, color="#4a4a60")

# --- источники
box(12, 92, 36, 13, "VHS_LoadVideo", "Видео A (первое)", BLUE, C_B)
box(52, 92, 36, 13, "VHS_LoadVideo", "Видео B (второе)", BLUE, C_B)
box(92, 92, 36, 13, "VHS_VideoInfoLoaded", "fps / размер / кадры", BLUE, C_B)
box(132, 92, 36, 13, "SimpleMathInt+", "K = длина перехода, кадры", BLUE, C_B)

# --- математика
box(12, 76, 36, 12, "SimpleMath+", "n - K", MAG, C_M)
box(52, 76, 36, 12, "SimpleMath+", "D1 = (n-K)/fps", MAG, C_M)
box(92, 76, 36, 12, "SimpleMath+", "W = K/fps", MAG, C_M)

# --- нарезка
box(12, 58, 36, 12, "ImageFromBatch+", "A: голова 0..n-K-1", MAG, C_M)
box(52, 58, 36, 12, "ImageFromBatch+", "A: хвост n-K..n-1", MAG, C_M)
box(92, 58, 36, 12, "ImageFromBatch+", "B: начало 0..K-1", MAG, C_M)
box(132, 58, 36, 12, "ImageFromBatch+", "B: хвост K..m-1", MAG, C_M)

# --- переход / RIFE
box(12, 40, 36, 13, "TransitionMask+", "маска fade / in-out", GREEN, C_G)
box(52, 40, 36, 13, "ImageCompositeFromMaskBatch+", "A_tail x B_head", GREEN, C_G)
box(92, 40, 36, 13, "ImageBatchMultiple+", "A + переход + B", DARK, C_D)
box(132, 40, 36, 13, "RIFE VFI", "rife49.pth, xM", DARK, C_D)

# --- кодирование
box(126, 26, 42, 13, "VHS_VideoCombine", "h264-mp4, fps*M, звук", DARK, C_D)

# --- аудио
box(12, 26, 34, 13, "TrimAudioDuration", "A: до стыка (D1)", OLIVE, C_O)
box(50, 26, 34, 13, "TrimAudioDuration", "A: хвост (зона перехода)", OLIVE, C_O)
box(88, 26, 34, 13, "TrimAudioDuration", "B: начало (зона перехода)", OLIVE, C_O)
box(12, 10, 34, 13, "TrimAudioDuration", "B: остаток", OLIVE, C_O)
box(50, 10, 34, 12, "AudioMerge", "mean: кросс-фейд", OLIVE, C_O)
box(88, 10, 34, 12, "AudioConcat", "A + кросс-фейд", OLIVE, C_O)
box(126, 10, 42, 12, "AudioConcat", "финальный трек", OLIVE, C_O)

# --- связи: источники -> математика
path([(30, 92), (30, 88)], C_B)
path([(44, 92), (44, 90.3), (70, 90.3), (70, 88)], C_B)
path([(110, 92), (110, 88)], C_B)
path([(100, 92), (100, 89.8), (60, 89.8), (60, 88)], C_B)
path([(150, 92), (150, 89.3), (30, 89.3), (30, 88)], C_B, ls=DASH)
path([(48, 82), (52, 82)], C_M)

# --- связи: математика -> нарезка
path([(30, 76), (30, 70)], C_M)
path([(48, 78), (50, 78), (50, 55.4), (70, 55.4), (70, 58)], C_M)
path([(150, 89.3), (150, 57.2), (105, 57.2), (105, 58)], C_B, ls=DASH)
path([(150, 89.3), (150, 55.9), (150, 56), (150, 54.4), (150, 54.4)], C_B, ls=DASH)
path([(110, 76), (110, 72), (150, 72), (150, 58)], C_M, ls=DASH)

# --- связи: нарезка -> переход -> сборка -> RIFE -> кодирование
path([(30, 58), (30, 55), (110, 55), (110, 53)], C_M)
path([(70, 58), (70, 53)], C_M)
path([(105, 58), (105, 54.6), (90, 54.6), (90, 46.5), (88, 46.5)], C_M)
path([(168, 64), (172, 64), (172, 48), (128, 48)], C_M)
path([(48, 46.5), (52, 46.5)], C_G)
path([(88, 46.5), (92, 46.5)], C_G)
path([(128, 46.5), (132, 46.5)], C_D)
path([(150, 40), (150, 39)], C_D)
path([(150, 39), (150, 39)], C_D)

# --- связи: аудио
path([(12, 97), (5, 97), (5, 40), (29, 40), (29, 39)], C_O)
path([(88, 95), (178, 95), (178, 40.4), (105, 40.4), (105, 39)], C_O)
path([(88, 96), (180, 96), (180, 8), (29, 8), (29, 10)], C_O)
path([(67, 26), (67, 22)], C_O)
path([(105, 26), (105, 25.4), (86, 25.4), (86, 19), (84, 19)], C_O)
path([(29, 26), (29, 25), (105, 25), (105, 22)], C_O)
path([(84, 16), (88, 16)], C_O)
path([(122, 16), (126, 16)], C_O)
path([(147, 22), (147, 26)], C_O)

for y, text in [(94, "ИСТОЧНИКИ"), (78, "АРИФМЕТИКА"), (60, "НАРЕЗКА"),
                (42, "ПЕРЕХОД / RIFE"), (24, "АУДИО")]:
    ax.text(0.5, y + 6, text, ha="left", va="center", fontsize=8.2, color="#8a8aa0", rotation=90)


def overlap(a, b):
    ax_, ay, aw, ah, _ = a
    bx, by, bw, bh, _ = b
    return not (ax_ + aw <= bx or bx + bw <= ax_ or ay + ah <= by or by + bh <= ay)


clashes = [(a[4], b[4]) for i, a in enumerate(BOXES) for b in BOXES[i + 1:] if overlap(a, b)]
print("overlapping boxes:", clashes if clashes else "none")

plt.tight_layout()
plt.savefig("graph_diagram.png", dpi=120, facecolor=fig.get_facecolor())
print("saved graph_diagram.png")
