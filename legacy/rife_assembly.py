#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Инкрементальная сборка кадра для RIFE VFI (патч video_join).

Зачем нужен патч
----------------
Штатная нода RIFE VFI (vfi_models/rife/__init__.py) собирает результат так:

  1. preprocess_frames(frames)  - полная копия всех кадров входа в формат nchw;
  2. results[pair] = [...]       - все промежуточные кадры хранятся в RAM;
  3. torch.cat(output_frames)    - ещё одна полная копия готового ряда;
  4. postprocess_frames(...)     - ещё одна копия (nchw -> nhwc).

Для клипа 600 кадров 1080p это около 19 ГБ RAM - ComfyUI падает с OOM.

Как работает патч
------------------
Ряд выделяется один раз и заполняется по мере расчёта: очередной промежуточный
кадр сразу попадает на своё место, лишних копий в памяти не остаётся.
Пиковый RAM падает примерно вчетверо (см. verify_workflow.py).

Модуль намеренно не импортирует torch: используются только присваивание и
индексация, поэтому одинаково работают и с тензорами torch, и с массивами
numpy - это позволяет проверять сборку на обычном CPU без видеокарты.

Раскладка кадров (та же, что у штатной ноды):

    пара 0:  f0, mid(0,1), mid(0,2), ...
    пара 1:  f1, mid(1,1), ...
    ...
    последняя пара: f(n-2), mid(...)
    в конце:  f(n-1)

При множителе M на каждой паре f(i) стоит на позиции i*M, промежуточный кадр
шага s - на позиции i*M + s. Всего (n-1)*M + 1 кадров - тот же контракт, что
и у штатной ноды.
"""


def expected_frame_count(n_frames, multiplier):
    """Сколько кадров на выходе: из n входных при множителе M."""
    return (n_frames - 1) * int(multiplier) + 1


def build_plan(n_pairs, multipliers, skipped=None):
    """План раскладки кадров готового ряда.

    n_pairs     - число пар соседних кадров (len(frames) - 1);
    multipliers - множитель для каждой пары (список длиной n_pairs);
    skipped     - номера пар, где интерполяция не нужна.

    Возвращает словарь:
      total        - размер готового ряда в кадрах;
      original_pos - позиция исходного кадра i (0 <= i < n_pairs) в ряду;
      middle_pos   - {номер пары: [позиции промежуточных кадров пары]};
      last_pos     - позиция последнего исходного кадра в ряду;
      steps        - сколько промежуточных кадров приходится на каждую пару.
    """
    skipped = set(skipped or ())
    steps = []
    for i in range(n_pairs):
        if i in skipped:
            steps.append(0)
        else:
            m = int(multipliers[i]) if i < len(multipliers) else 2
            steps.append(max(m - 1, 0))

    original_pos = []
    middle_pos = {}
    cursor = 0
    for i in range(n_pairs):
        original_pos.append(cursor)
        middle_pos[i] = [cursor + s for s in range(1, steps[i] + 1)]
        cursor += 1 + steps[i]

    total = cursor + 1                      # + последний исходный кадр
    return {
        "total": total,
        "original_pos": original_pos,
        "middle_pos": middle_pos,
        "last_pos": total - 1,
        "steps": steps,
    }


def buffer_shape(plan, height, width, channels=3):
    """Форма готового ряда: (кадров, высота, ширина, каналов)."""
    return (plan["total"], int(height), int(width), int(channels))


class Assembler:
    """Пишет кадры в заранее выделенный ряд - по одному, на свои места.

    buffer - готовый ряд (numpy или torch), остальные кадры в него пишутся
    по мере расчёта; frames - исходный ряд кадров (N,H,W,3).
    """

    def __init__(self, buffer, plan):
        self.buffer = buffer
        self.plan = plan
        self._written = 0

    def ensure_originals(self, upto, frames):
        """Записать исходные кадры с номерами меньше upto (если ещё не записаны).

        upto - сколько исходных кадров уже нужно в ряду (нумерация с нуля).
        Последний кадр исходника сюда не попадает: он стоит в конце ряда.
        """
        limit = min(int(upto), len(frames) - 1)
        while self._written < limit:
            self.buffer[self.plan["original_pos"][self._written]] = frames[self._written]
            self._written += 1

    def write_middle(self, pair_index, step, frame):
        """Записать промежуточный кадр: номер пары и шаг внутри пары (с единицы).

        frame - кадр в формате (H,W,3).
        """
        self.buffer[self.plan["middle_pos"][pair_index][step - 1]] = frame

    def finish(self, frames):
        """Дописать оставшиеся исходные кадры и последний кадр ряда."""
        self.ensure_originals(len(frames) - 1, frames)
        self.buffer[self.plan["last_pos"]] = frames[len(frames) - 1]
