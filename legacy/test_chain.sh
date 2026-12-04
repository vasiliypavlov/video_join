#!/usr/bin/env bash
# Тест join_clips.py на синтетической цепочке роликов с совпадающими граничными кадрами
# 1) ролики с одинаковым fps (30) - проверяем режимы сборки
# 2) ролики с разным fps (60/30/25) - проверяем приведение к общей частоте
set -e
export LANG="${LANG:-ru_RU.UTF-8}"
export LC_ALL="${LC_ALL:-ru_RU.UTF-8}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
T=${TEST_DIR:-/workspace/_test_chain}
# на сетевых дисках rm -rf может вернуть ошибку - не фатально: файлы перезаписываются
rm -rf "$T" 2>/dev/null || true
mkdir -p $T/clips $T/work $T/mixed
cd $T/work || exit 1

# непрерывный источник 20 c, 30 fps, 640x360, без потерь
ffmpeg -v error -y -f lavfi -i testsrc2=size=640x360:rate=30:duration=20 \
       -f lavfi -i sine=frequency=330:duration=20 \
       -c:v ffv1 -c:a pcm_s16le source.mkv

cut() {  # cut <start> <end> <out>
  ffmpeg -v error -y -i source.mkv -vf "select=between(n\\,$1\\,$2),setpts=N/FRAME_RATE/TB" \
         -c:v libx264 -crf 0 -preset ultrafast -c:a aac "$3"
}
cut 0 149   $T/clips/video_01.mp4
cut 149 298 $T/clips/video_02.mp4
cut 298 447 $T/clips/video_03.mp4
cut 447 596 $T/clips/video_04.mp4

echo "=== ролики ==="
ls -la $T/clips | tail -5
echo
echo "=== analyze ==="
"$PY" "$SCRIPT_DIR"/join_clips.py analyze --input-dir $T/clips --log $T/analyze.json

echo
echo "=== режимы сборки (ожидается 597 / 600 / 590 / 597 / 597) ==="
for m in exact cut xfade dip auto; do
  log=$T/log_$m.txt
  if ! "$PY" "$SCRIPT_DIR"/join_clips.py join --input-dir $T/clips \
      --out $T/final_$m.mp4 --mode $m > $log 2>&1; then
    echo "  $m: ОШИБКА сборки"; tail -4 $log | sed "s/^/    /"; continue
  fi
  grep -E "кадров" $log | sed "s/^/  $m: /"
done

if [ -f "$T/final_auto.report.json" ]; then echo "ОШИБКА: отчёт создан без --log"; exit 1; fi
echo "=== поиск точки склейки (общий кадр сдвинут на 10 кадров) ==="
mkdir -p $T/shifted
ffmpeg -v error -y -i $T/work/source.mkv -vf "select=between(n\\,0\\,149),setpts=N/FRAME_RATE/TB" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/shifted/video_01.mp4
ffmpeg -v error -y -i $T/work/source.mkv -vf "select=between(n\\,140\\,299),setpts=N/FRAME_RATE/TB" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/shifted/video_02.mp4
"$PY" "$SCRIPT_DIR"/join_clips.py analyze --input-dir $T/shifted 2>&1 \
    | grep -E "стык|точка" | sed "s/^/  /"
for opt in "--seam-search 12" "--seam-search 0"; do
  name=$([ "$opt" = "--seam-search 0" ] && echo "без поиска" || echo "с поиском")
  slug=$([ "$opt" = "--seam-search 0" ] && echo "nosearch" || echo "search")
  log=$T/log_shifted_$slug.txt
  if ! "$PY" "$SCRIPT_DIR"/join_clips.py join --input-dir $T/shifted \
      --out $T/shifted_$slug.mp4 --mode exact $opt > $log 2>&1; then
    echo "  $name: ОШИБКА сборки"; tail -4 $log | sed "s/^/    /"; continue
  fi
  grep -E "кадров" $log | sed "s/^/  $name: /"
done

echo "=== проверка звука в режиме dip (длина звука = длина видео) ==="
"$PY" - <<'PY'
import os, subprocess
def dur(path, kind):
    out = subprocess.run(["ffprobe","-v","error","-select_streams",kind,"-show_entries",
                          "stream=duration","-of","csv=p=0",path], stdout=subprocess.PIPE).stdout.decode().strip()
    return float(out.splitlines()[0])
for m in ("exact","dip","xfade"):
    p = os.path.join(os.environ.get("TEST_DIR", "/workspace/_test_chain"), "final_%s.mp4") % m
    v, a = dur(p, "v:0"), dur(p, "a:0")
    print("  %-6s видео %.3f с, звук %.3f с, разница %+.3f с" % (m, v, a, a - v))
PY

# --- цепочка с разной частотой кадров: 60 / 30 / 25 fps ---
echo
echo "=== цепочка с разным fps (60 / 30 / 25) ==="
ffmpeg -v error -y -f lavfi -i testsrc2=size=640x360:rate=30:duration=6 \
       -c:v libx264 -crf 16 -pix_fmt yuv420p $T/work/base.mp4
mk() {  # mk <first> <last> <fps> <out>
  ffmpeg -v error -y -i $T/work/base.mp4 -vf "select=between(n\\,$1\\,$2),setpts=N/($3*TB)" \
         -r $3 -c:v libx264 -crf 16 -pix_fmt yuv420p -an "$4"
}
mk 0 59   60 $T/mixed/video_01.mp4
mk 59 119  30 $T/mixed/video_02.mp4
mk 119 179 25 $T/mixed/video_03.mp4

for opt in "" "--interp minterpolate"; do
  name=$([ -z "$opt" ] && echo "dup" || echo "minterpolate")
  log=$T/log_mixed_$name.txt
  if ! "$PY" "$SCRIPT_DIR"/join_clips.py --input-dir $T/mixed \
      --out $T/mixed_$name.mp4 -y $opt > $log 2>&1; then
    echo "  $name: ОШИБКА сборки"; tail -4 $log | sed "s/^/    /"; continue
  fi
  grep -E "кадров|стык" $log | sed "s/^/  $name: /"
done

echo
echo "=== чёрный хвост в ролике (padding от генератора) ==="
mkdir -p $T/black
# к video_01 приклеиваем 2 секунды чистого чёрного
ffmpeg -v error -y -i $T/clips/video_01.mp4 -f lavfi -i color=c=black:s=640x360:r=30:d=2 \
       -filter_complex "[0:v][1:v]concat=n=2:v=1:a=0[v]" -map "[v]" \
       -c:v libx264 -crf 16 -pix_fmt yuv420p -an $T/black/video_01.mp4
cp $T/clips/video_02.mp4 $T/black/video_02.mp4
if ! "$PY" "$SCRIPT_DIR"/join_clips.py --input-dir $T/black --out $T/black_final.mp4 > $T/log_black.txt 2>&1; then
  echo "  ОШИБКА сборки (чёрный хвост)"; tail -4 $T/log_black.txt | sed "s/^/    /"
else
  grep -E "padding|кадров" $T/log_black.txt | sed "s/^/  /"
fi
echo "  чёрные участки в результате:"
ffmpeg -v info -i $T/black_final.mp4 -vf "blackdetect=d=0.1:pic_th=0.98" -an -f null - 2>&1 \
    | grep -i "black_start" | sed "s/^/    /" || echo "    (нет)"

echo
echo "=== залипание (одинаковые соседние кадры) ==="
"$PY" - <<'PY'
import os, subprocess
try:
    import numpy as np
except ImportError:
    print("  (numpy нет - проверка пропущена)")
    raise SystemExit(0)
def frames(path, w=160, h=90):
    p = subprocess.run(["ffmpeg","-v","error","-i",path,"-vf","scale=%d:%d"%(w,h),
                        "-pix_fmt","gray","-f","rawvideo","-"], stdout=subprocess.PIPE)
    return np.frombuffer(p.stdout, dtype=np.uint8).reshape(-1, h, w).astype(np.int16)
for name in ("dup", "minterpolate"):
    path = os.path.join(os.environ.get("TEST_DIR", "/workspace/_test_chain"), "mixed_%s.mp4") % name
    f = frames(path)
    d = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2))
    dup = int((d < 0.5).sum())
    print("  %-14s кадров %3d | одинаковых соседних %3d (%.1f%%)"
          % (name, len(f), dup, 100.0 * dup / max(len(f) - 1, 1)))
PY

echo
echo "=== стык через ComfyUI (mock): RIFE, FILM, морф, старый флаг ==="
# два ролика БЕЗ общего кадра на стыке -> в режиме --rife-seams зона считается в ComfyUI
mkdir -p $T/seam $T/comfy_in $T/mock_out
ffmpeg -v error -y -i $T/work/source.mkv -vf "select=between(n\,0\,149),setpts=N/FRAME_RATE/TB" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/seam/video_01.mp4
ffmpeg -v error -y -i $T/work/source.mkv -vf "select=between(n\,200\,349),setpts=N/FRAME_RATE/TB" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/seam/video_02.mp4
# ролик, который "отдаёт" mock ComfyUI: не короче (кадров_первого - K) и со звуком.
# Размер отличается от целевого (640x368 вместо 640x360) - как это делает VHS,
# округляя размер загруженного ролика вверх до кратного 8.
ffmpeg -v error -y -i $T/work/source.mkv -t 6 -vf "scale=640:368" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/work/seam_zone.mp4
"$PY" "$SCRIPT_DIR"/mock_comfy.py 8199 --input-dir $T/comfy_in \
        --seam-video $T/work/seam_zone.mp4 --work-dir $T/mock_out > $T/mock.log 2>&1 &
MOCK_PID=$!
sleep 2
run_seam() {  # run_seam <имя> <флаги...>
  out=$1; shift
  log=$T/log_$out.txt
  if "$PY" "$SCRIPT_DIR"/join_clips.py join --input-dir $T/seam \
      --out $T/$out.mp4 --comfy-url http://127.0.0.1:8199 \
      --comfy-input $T/comfy_in "$@" > $log 2>&1; then
    grep -E "кадров|стык|зона стыка" $log | sed "s/^/  $out: /"
  else
    echo "  $out: ОШИБКА сборки"; tail -6 $log | sed "s/^/    /"
  fi
}
run_seam seam_final --mode exact --seam-vfi rife --keep-temp
run_seam seam_film --mode exact --seam-vfi film
run_seam seam_morph --mode exact --seam-vfi film --seam-mode morph
run_seam seam_rife_cf --mode exact --seam-vfi rife --seam-mode crossfade
echo -n "  размер результата: "
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,sample_aspect_ratio -of csv=p=0 $T/seam_final.mp4
kill $MOCK_PID 2>/dev/null || true
# в ComfyUI/input должны лежать ролики СО звуком (иначе VHS падает)
for f in $T/comfy_in/seam_*.mp4; do
  [ -f "$f" ] || continue
  if ffprobe -v error -select_streams a:0 -show_entries stream=codec_type -of csv=p=0 "$f" | grep -q audio; then
    echo "  $(basename $f): звук есть"
  else
    echo "  $(basename $f): ЗВУКА НЕТ (VHS упадёт)"
  fi
done

echo
echo "=== умный auto: смешанная цепочка (стык 1 - тот же план, стык 2 - разные сцены) ==="
mkdir -p $T/mix3/clips $T/mix3/comfy_in $T/mix3/mock_out
ffmpeg -v error -y -f lavfi -i testsrc2=size=640x360:rate=30:duration=12 \
       -f lavfi -i sine=frequency=330:duration=12 \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/mix3/pat.mp4
ffmpeg -v error -y -f lavfi -i smptebars=size=640x360:rate=30:duration=12 \
       -f lavfi -i sine=frequency=440:duration=12 \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/mix3/bars.mp4
# клип 1 и 2 - один и тот же план (продолжение съёмки, граница - разные кадры)
ffmpeg -v error -y -i $T/mix3/pat.mp4 -vf "select=between(n\,0\,149),setpts=N/FRAME_RATE/TB" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/mix3/clips/video_01.mp4
ffmpeg -v error -y -i $T/mix3/pat.mp4 -vf "select=between(n\,152\,301),setpts=N/FRAME_RATE/TB" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/mix3/clips/video_02.mp4
# клип 3 - другая сцена
ffmpeg -v error -y -i $T/mix3/bars.mp4 -vf "select=between(n\,0\,149),setpts=N/FRAME_RATE/TB" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/mix3/clips/video_03.mp4
ffmpeg -v error -y -i $T/mix3/pat.mp4 -t 6 -vf "scale=640:368" \
       -c:v libx264 -crf 0 -preset ultrafast -c:a aac $T/mix3/seam_zone.mp4
"$PY" "$SCRIPT_DIR"/mock_comfy.py 8198 --input-dir $T/mix3/comfy_in \
        --seam-video $T/mix3/seam_zone.mp4 --work-dir $T/mix3/mock_out > $T/mix3/mock.log 2>&1 &
MOCK2_PID=$!
sleep 2
run_mix() {  # run_mix <имя> <флаги...>
  out=$1; shift
  log=$T/mix3/log_$out.txt
  if "$PY" "$SCRIPT_DIR"/join_clips.py join --input-dir $T/mix3/clips \
      --out $T/mix3/$out.mp4 --log "$@" > $log 2>&1; then
    grep -E "класс|кадров" $log | sed "s/^/  $out: /"
  else
    echo "  $out: ОШИБКА сборки"; tail -6 $log | sed "s/^/    /"
  fi
}
run_mix auto_nocomfy --mode auto
run_mix auto_comfy --mode auto --seam-vfi film --comfy-url http://127.0.0.1:8198 \
        --comfy-input $T/mix3/comfy_in
run_mix auto_nomorph --mode auto --no-auto-morph --seam-vfi film \
        --comfy-url http://127.0.0.1:8198 --comfy-input $T/mix3/comfy_in
run_mix auto_override --mode auto --seam-override "2:fade:10"
kill $MOCK2_PID 2>/dev/null || true
"$PY" - <<'PY'
import json
import os; T = os.path.join(os.environ.get("TEST_DIR", "/workspace/_test_chain"), "mix3")
checks = [
    ("auto_nocomfy",  [("same_plan", "hard_cut", 0), ("different", "soft_fade", 18)]),
    ("auto_comfy",    [("same_plan", "hard_cut", 0), ("different", "morph", 11)]),
    ("auto_nomorph",  [("same_plan", "hard_cut", 0), ("different", "soft_fade", 18)]),
    ("auto_override", [("same_plan", "hard_cut", 0), ("different", "soft_fade", 10)]),
]
for name, want in checks:
    try:
        d = json.load(open("%s/%s.report.json" % (T, name)))
    except Exception as e:
        print("  %-14s НЕТ ОТЧЁТА (%s)" % (name, e)); continue
    for i, (cls, act, zone) in enumerate(want):
        s = d["seams"][i]
        ok = (s.get("class") == cls and s.get("action") == act and s.get("zone") == zone)
        print("  %-14s стык %d: класс %s / %s / зона %s  %s"
              % (name, i + 1, s.get("class"), s.get("action"), s.get("zone"),
                 "OK" if ok else "РАСХОЖДЕНИЕ (ожидалось %s/%s/%s)" % (cls, act, zone)))
PY

echo
echo "=== ролик с нерегулярными таймстемпами (VFR, setpts + passthrough) ==="
mkdir -p $T/vfr
FPS_PASS_OPT="-fps_mode passthrough"
if ! ffmpeg -h 2>/dev/null | grep -q "fps_mode"; then
  FPS_PASS_OPT="-vsync passthrough"
fi
ffmpeg -v error -y -i $T/clips/video_01.mp4 -filter:v "setpts='(0.15 + 0.85*(T/30))*PTS'" \
       $FPS_PASS_OPT -an -c:v libx264 -crf 0 -preset ultrafast $T/vfr/video_01.mp4
cp $T/clips/video_02.mp4 $T/vfr/video_02.mp4
if ! "$PY" "$SCRIPT_DIR"/join_clips.py join --input-dir $T/vfr \
      --out $T/vfr_final.mp4 --log > $T/log_vfr.txt 2>&1; then
  echo "  ОШИБКА сборки"; tail -5 $T/log_vfr.txt | sed "s/^/    /"
else
  grep -E "padding|кадров" $T/log_vfr.txt | sed "s/^/  /"
  "$PY" - <<'PY'
import json, os
d = json.load(open(os.path.join(os.environ.get("TEST_DIR", "/workspace/_test_chain"), "vfr_final.report.json")))
c = d["clips"][0]
trim = c.get("black_trim")
same = c.get("norm_frames") == c.get("src_frames")
print("  обрезка чёрного padding: %s (ожидалось: нет) %s"
      % (trim, "OK" if trim is None else "ОШИБКА"))
print("  кадров %s -> %s %s"
      % (c.get("src_frames"), c.get("norm_frames"), "OK" if same else "ОШИБКА"))
PY
fi

echo
echo "=== патч ноды RIFE (инкрементальная сборка кадров + float16) ==="
if [ -n "${FI_DIR:-}" ] && [ -d "${FI_DIR}" ]; then
  if ! "$PY" "$SCRIPT_DIR"/test_patch_rife.py --node-dir "${FI_DIR}" > $T/log_patch.txt 2>&1; then
    echo "  ОШИБКА теста патча"; tail -20 $T/log_patch.txt | sed "s/^/    /"; exit 1
  fi
else
  if ! "$PY" "$SCRIPT_DIR"/test_patch_rife.py > $T/log_patch.txt 2>&1; then
    echo "  ОШИБКА теста патча"; tail -20 $T/log_patch.txt | sed "s/^/    /"; exit 1
  fi
fi
tail -30 $T/log_patch.txt | sed "s/^/  /"

echo
echo "=== ИТОГ: проверка числа кадров (жёсткие ожидания) ==="
"$PY" - <<'PY'
import subprocess, sys, json, os
def frames(path):
    out = subprocess.run(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                          "-show_entries","stream=nb_read_frames","-of","csv=p=0",path],
                         stdout=subprocess.PIPE).stdout.decode().strip()
    return int(out.splitlines()[0])
import os; T = os.environ.get("TEST_DIR", "/workspace/_test_chain")
exp = [("final_exact.mp4",597), ("final_cut.mp4",600), ("final_xfade.mp4",590),
       ("final_dip.mp4",597), ("final_auto.mp4",597),
       ("mixed_dup.mp4",326), ("mixed_minterpolate.mp4",326),
       ("black_final.mp4",299), ("seam_final.mp4",276),
       ("seam_film.mp4",276), ("seam_rife_cf.mp4",276), ("seam_morph.mp4",311)]
mix_exp = [("mix3/auto_nocomfy.mp4",432), ("mix3/auto_comfy.mp4",461),
           ("mix3/auto_nomorph.mp4",432), ("mix3/auto_override.mp4",440)]
bad = 0
for name, want in exp:
    path = os.path.join(T, name)
    if not os.path.exists(path):
        print("  %-22s НЕТ ФАЙЛА" % name); bad += 1; continue
    got = frames(path)
    ok = (got == want)
    if not ok: bad += 1
    print("  %-22s %4d кадров (ожидалось %4d) %s" % (name, got, want, "OK" if ok else "РАСХОЖДЕНИЕ"))
# умный auto: смешанная цепочка
for name, want in mix_exp:
    path = os.path.join(T, name)
    if not os.path.exists(path):
        print("  %-22s НЕТ ФАЙЛА" % name); bad += 1; continue
    got = frames(path)
    ok = (got == want)
    if not ok: bad += 1
    print("  %-22s %4d кадров (ожидалось %4d) %s" % (name, got, want, "OK" if ok else "РАСХОЖДЕНИЕ"))
# сдвинутый стык: с поиском кадры теряются, без поиска - нет
for name, want in (("shifted_search.mp4",300), ("shifted_nosearch.mp4",310)):
    path = os.path.join(T, name)
    if not os.path.exists(path):
        print("  %-22s НЕТ ФАЙЛА" % name); bad += 1; continue
    got = frames(path)
    ok = (got == want)
    if not ok: bad += 1
    print("  %-22s %4d кадров (ожидалось %4d) %s" % (name, got, want, "OK" if ok else "РАСХОЖДЕНИЕ"))
print()
print("  расхождений: %d" % bad)
sys.exit(1 if bad else 0)
PY
