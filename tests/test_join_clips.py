import argparse
import io
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import join_clips as jc


def _run_cli(args, env_overrides=None, stdin_text=None):
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, os.path.join(REPO, "join_clips.py")] + args,
        capture_output=True,
        text=True,
        input=stdin_text,
        env=env,
    )


def _make_clip(path, color, frames=20, w=320, h=180, fps=24):
    dur = frames / float(fps)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r={fps}:d={dur:.4f}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur:.4f}",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", path,
        ],
        check=True,
    )


def test_bilingual_help_locale_and_lang_flag():
    r_en = _run_cli(["--help"], env_overrides={"LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8"})
    assert r_en.returncode == 0
    assert "Smart video joining" in r_en.stdout
    assert "1. SINGLE VIDEO & BATCH FOLDER PROCESSING" in r_en.stdout
    assert "2. JOINING MULTIPLE VIDEOS INTO ONE FILE:" in r_en.stdout
    assert "fps" in r_en.stdout

    r_ru = _run_cli(["--help"], env_overrides={"LC_ALL": "ru_RU.UTF-8", "LANG": "ru_RU.UTF-8"})
    assert r_ru.returncode == 0
    assert "Умная склейка цепочки видеороликов" in r_ru.stdout
    assert "1. ОДИНОЧНОЕ ВИДЕО И ПАКЕТНАЯ ОБРАБОТКА ПАПКИ" in r_ru.stdout
    assert "2. СКЛЕЙКА НЕСКОЛЬКИХ ВИДЕО В ОДИН ФАЙЛ:" in r_ru.stdout

    # Explicit --lang overrides terminal locale
    r_ov_ru = _run_cli(["--lang", "ru", "join", "--help"], env_overrides={"LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8"})
    assert r_ov_ru.returncode == 0
    assert "Пошаговый опрос на каждом стыке" in r_ov_ru.stdout
    assert "Писать JSON-отчёт только по требованию" in r_ov_ru.stdout

    r_ov_en = _run_cli(["--lang", "en", "join", "--help"], env_overrides={"LC_ALL": "ru_RU.UTF-8", "LANG": "ru_RU.UTF-8"})
    assert r_ov_en.returncode == 0
    assert "Per-seam Q&A" in r_ov_en.stdout
    assert "Write JSON report only on demand" in r_ov_en.stdout

def test_report_written_only_with_log(tmp_path):
    c1 = str(tmp_path / "clip_01.mp4")
    c2 = str(tmp_path / "clip_02.mp4")
    _make_clip(c1, "red", frames=24)
    _make_clip(c2, "blue", frames=24)

    # 1. Default join -> NO .report.json clutter
    out1 = str(tmp_path / "out_nolog.mp4")
    r1 = _run_cli(["join", "--input", c1, c2, "--out", out1, "--mode", "auto"])
    assert r1.returncode == 0, r1.stderr
    assert os.path.exists(out1)
    assert not os.path.exists(str(tmp_path / "out_nolog.report.json"))

    # 2. join --log (no path) -> writes <out>.report.json
    out2 = str(tmp_path / "out_withlog.mp4")
    r2 = _run_cli(["join", "--input", c1, c2, "--out", out2, "--mode", "auto", "--log"])
    assert r2.returncode == 0, r2.stderr
    rep2 = str(tmp_path / "out_withlog.report.json")
    assert os.path.exists(rep2)
    data = json.load(open(rep2, encoding="utf-8"))
    assert data["seams"][0]["from"] == "clip_01.mp4"
    assert data["seams"][0]["to"] == "clip_02.mp4"

    # 3. join --log custom.json -> writes custom.json
    out3 = str(tmp_path / "out_custom.mp4")
    custom = str(tmp_path / "my_log.json")
    r3 = _run_cli(["join", "--input", c1, c2, "--out", out3, "--log", custom])
    assert r3.returncode == 0, r3.stderr
    assert os.path.exists(custom)
    assert not os.path.exists(str(tmp_path / "out_custom.report.json"))


def test_auto_low_ssim_and_zone_budget(tmp_path):
    args = argparse.Namespace(
        seam_vfi="none", seam_mode="auto", seam_multiplier=None,
        fade_ms=400, no_auto_morph=False, comfy_input=None,
        seam_override=None, rife_k=24, user_workflow=None,
    )
    seams = [
        {"index": 0, "from": "a.mp4", "to": "b.mp4", "class": "same_plan",
         "psnr_db": 16.4, "zncc": 0.82, "ssim": 0.37, "dluma": 3.5},
        {"index": 1, "from": "b.mp4", "to": "c.mp4", "class": "different",
         "psnr_db": 10.0, "zncc": 0.10, "ssim": 0.15, "dluma": 10.0},
    ]
    jc.plan_seams(seams, args, 24.0, REPO)
    assert seams[0]["action"] == "soft_fade"
    assert seams[0]["zone"] == 10
    assert seams[1]["action"] == "soft_fade"
    assert seams[1]["zone"] == 15

    # Short middle clip (18 frames) cannot hold 10 + 15 = 25 transition frames
    keep = [(0, 48), (0, 18), (0, 48)]
    jc.enforce_zone_budget(seams, keep)
    assert seams[0]["zone"] + seams[1]["zone"] <= 17


def test_keep_ranges_unmatched_exact():
    seams = [
        {"index": 0, "action": "drop_duplicate", "matched": False, "a_index": 19, "b_index": 0, "zone": 0},
        {"index": 1, "action": "drop_duplicate", "matched": True, "a_index": 19, "b_index": 0, "zone": 0},
    ]
    keep = jc.keep_ranges(seams, [20, 20, 20])
    # First seam was forced exact without match -> do NOT drop frame 0 of clip 1
    assert keep[1] == (0, 20)
    # Second seam matched -> drop frame 0 of clip 2
    assert keep[2] == (1, 20)


def test_manual_interactive_qa_flow(tmp_path):
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    c3 = str(tmp_path / "c3.mp4")
    _make_clip(c1, "red", frames=30)
    _make_clip(c2, "green", frames=30)
    _make_clip(c3, "blue", frames=30)
    out = str(tmp_path / "manual_out.mp4")

    # Seam 1: accept auto ("a")
    # Seam 2: fade ("3") -> custom ("4") -> enter "6" frames
    stdin_script = "a\n3\n4\n6\n"
    r = _run_cli(
        ["join", "--input", c1, c2, c3, "--out", out, "--mode", "manual", "--lang", "en", "--log"],
        stdin_text=stdin_script,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "Interactive seam review" in r.stdout
    assert 'Replay manual choices with: --seam-override "2:fade@250ms"' in r.stdout
    rep = json.load(open(str(tmp_path / "manual_out.report.json"), encoding="utf-8"))
    assert rep["seams"][0]["preset_source"] == "auto"
    assert rep["seams"][1]["action"] == "soft_fade"
    assert rep["seams"][1]["zone"] == 6
    assert rep["seams"][1]["preset_source"] == "manual"


def test_media_analyze_matches_target_resolution():
    # Support both media/VideoA+VideoB subfolder layout and flat media/ layout
    if not os.path.isdir(os.path.join(REPO, "media")):
        pytest.skip("media/ fixtures not present")
    va_dir = os.path.join(REPO, "media", "VideoA")
    vb_dir = os.path.join(REPO, "media", "VideoB")
    if os.path.isdir(va_dir) and os.path.isdir(vb_dir):
        inputs = [
            "--input",
            os.path.join(va_dir, "VideoA_1.mp4"),
            os.path.join(va_dir, "VideoA_2.mp4"),
            os.path.join(vb_dir, "VideoB_1.mp4"),
            os.path.join(vb_dir, "VideoB_2.mp4"),
        ]
    else:
        inputs = ["--input-dir", os.path.join(REPO, "media")]
    r = _run_cli(["analyze"] + inputs + ["--lang", "ru"])
    assert r.returncode == 0, r.stderr
    assert "при сборке берётся 720x1310" in r.stdout
    # VideoB_1 -> VideoB_2 (low SSIM 0.377) should plan soft_fade instead of hard_cut
    assert "VideoB_1.mp4 -> VideoB_2.mp4: класс same_plan" in r.stdout
    assert "-> soft_fade" in r.stdout


def test_morph_zero_hole_bridge_with_mock_comfy(tmp_path):
    """Zero-hole morph regression: A and B keep ALL frames, bridge Z=M-1 is inserted."""
    import socket
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    seam_vid = str(tmp_path / "seam_zone.mp4")
    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()

    # Build two visually distinct clips (red vs blue, 15 frames each @ 24fps)
    _make_clip(c1, "red", frames=15, w=320, h=180, fps=24)
    _make_clip(c2, "blue", frames=15, w=320, h=180, fps=24)
    # Bridge clip returned by mock_comfy (yellow, 60 frames @ 24fps)
    _make_clip(seam_vid, "yellow", frames=60, w=320, h=180, fps=24)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        import time, urllib.request
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/FILM%20VFI", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        out = str(tmp_path / "morph_out.mp4")
        r = _run_cli([
            "join", "--input", c1, c2, "--out", out,
            "--mode", "auto", "--seam-vfi", "film", "--seam-multiplier", "6",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--log",
        ])
        assert r.returncode == 0, r.stderr + r.stdout
        rep = json.load(open(str(tmp_path / "morph_out.report.json"), encoding="utf-8"))
        assert rep["seams"][0]["action"] == "morph"
        assert rep["seams"][0]["zone"] == 5  # Z = M - 1 = 6 - 1
        # Zero frames cut from c1 (15) or c2 (15) + 5 bridge frames = 35 frames
        assert rep["output"]["frames"] == 35
        # Audio duration stays locked to video duration (35 / 24 = 1.4583s)
        vid_dur = 35.0 / 24.0
        assert abs(rep["output"]["duration"] - vid_dur) < 0.06
        # Audio inside the morph bridge (frames 15..20) must be a continuous crossfade, NOT silence
        import numpy as np
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", out, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
            stdout=subprocess.PIPE, check=True,
        ).stdout
        pcm = np.frombuffer(raw, dtype=np.float32)
        s0 = int((15 / 24.0) * 48000)
        s1 = int((20 / 24.0) * 48000)
        bridge_rms = float(np.sqrt(np.mean(pcm[s0:s1] ** 2)))
        assert bridge_rms > 0.05, f"Morph bridge audio is silent (RMS={bridge_rms})"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_morph_does_not_consume_clip_budget():
    """Morph inserts bridge frames; it must not consume short clip frame budget."""
    seams = [
        {"index": 0, "action": "soft_fade", "zone": 8},
        {"index": 1, "action": "morph", "zone": 11, "multiplier": 12},
    ]
    # Middle clip only has 10 frames: 8 soft_fade frames fit (8 <= 9), morph consumes 0
    keep = [(0, 30), (0, 10), (0, 30)]
    jc.enforce_zone_budget(seams, keep)
    assert seams[0]["zone"] == 8
    assert seams[1]["action"] == "morph"
    assert seams[1]["zone"] == 11


def test_auto_same_plan_jump_detection_and_adaptive_morph(tmp_path):
    """Auto separates smooth same_plan (hard_cut) from jump/twitch (mini-morph or soft_fade)."""
    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()

    def _sample():
        return [
            # 0: smooth continuation -> hard_cut
            {"index": 0, "from": "a.mp4", "to": "b.mp4", "class": "same_plan",
             "psnr_db": 26.0, "zncc": 0.96, "ssim": 0.88, "dluma": 1.0,
             "jump_ratio": 1.4, "ssim_drop": 0.04, "shift_dx": 0, "shift_dy": 0},
            # 1: small camera twitch (VideoC-like) -> mini-morph M=3 (Z=2) or soft_fade 4f
            {"index": 1, "from": "c1.mp4", "to": "c2.mp4", "class": "same_plan",
             "psnr_db": 25.0, "zncc": 0.99, "ssim": 0.905, "dluma": 2.2,
             "jump_ratio": 2.52, "ssim_drop": 0.032, "shift_dx": 0, "shift_dy": -1},
            # 2: large motion jump (VideoA-like) -> mini-morph M=6 (Z=5) or soft_fade 10f
            {"index": 2, "from": "a1.mp4", "to": "a2.mp4", "class": "same_plan",
             "psnr_db": 20.5, "zncc": 0.89, "ssim": 0.67, "dluma": 2.8,
             "jump_ratio": 10.24, "ssim_drop": 0.312, "shift_dx": 1, "shift_dy": 1},
        ]

    # Without ComfyUI -> hard_cut / 4f / 10f
    s_no_comfy = _sample()
    args_off = argparse.Namespace(
        seam_vfi="none", seam_mode="auto", seam_multiplier=None,
        fade_ms=400, no_auto_morph=False, comfy_input=None,
        seam_override=None, rife_k=24, user_workflow=None,
    )
    jc.plan_seams(s_no_comfy, args_off, 24.0, REPO)
    assert (s_no_comfy[0]["action"], s_no_comfy[0]["zone"]) == ("hard_cut", 0)
    assert (s_no_comfy[1]["action"], s_no_comfy[1]["zone"]) == ("soft_fade", 4)
    assert (s_no_comfy[2]["action"], s_no_comfy[2]["zone"]) == ("soft_fade", 10)

    # With ComfyUI FILM -> hard_cut / morph M=3 (Z=2) / morph M=6 (Z=5)
    s_comfy = _sample()
    args_on = argparse.Namespace(
        seam_vfi="film", seam_mode="auto", seam_multiplier=None,
        fade_ms=400, no_auto_morph=False, comfy_input=str(comfy_in),
        seam_override=None, rife_k=24, user_workflow=None,
    )
    jc.plan_seams(s_comfy, args_on, 24.0, REPO)
    assert (s_comfy[0]["action"], s_comfy[0]["zone"]) == ("hard_cut", 0)
    assert (s_comfy[1]["action"], s_comfy[1]["zone"], s_comfy[1].get("multiplier")) == ("morph", 2, 3)
    assert (s_comfy[2]["action"], s_comfy[2]["zone"], s_comfy[2].get("multiplier")) == ("morph", 5, 6)


def test_real_media_a_b_c_auto_adaptive_morph(tmp_path):
    """If real VideoA/VideoB/VideoC exist, auto picks adaptive mini-morph (or soft_fade without ComfyUI)."""
    vc_dir = os.path.join(REPO, "media", "VideoC")
    va_dir = os.path.join(REPO, "media", "VideoA")
    vb_dir = os.path.join(REPO, "media", "VideoB")
    if not (os.path.isdir(va_dir) and os.path.isdir(vb_dir) and os.path.isdir(vc_dir)):
        pytest.skip("VideoA/VideoB/VideoC media fixtures not present")

    # Check analyze reports jump_ratio & soft_fade (no ComfyUI) on VideoA, VideoB, VideoC
    for folder, min_zone in [(va_dir, 8), (vb_dir, 8), (vc_dir, 3)]:
        rep_file = str(tmp_path / (os.path.basename(folder) + ".json"))
        r = _run_cli(["analyze", "--input-dir", folder, "--log", rep_file, "--lang", "ru"])
        assert r.returncode == 0, r.stderr
        rep = json.load(open(rep_file, encoding="utf-8"))
        s = rep["seams"][0]
        assert s["jump_ratio"] is not None and s["jump_ratio"] >= 2.0
        assert s["action"] == "soft_fade"
        assert s["zone"] >= min_zone

    # End-to-end join on VideoC (54 + 36 frames) with mock_comfy -> adaptive mini-morph M=3 (Z=2 -> 92 frames)
    import socket, time, urllib.request
    seam_vid = str(tmp_path / "seam_zone.mp4")
    _make_clip(seam_vid, "yellow", frames=24, w=720, h=1280, fps=24)
    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/FILM%20VFI", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        out = str(tmp_path / "videoc_auto.mp4")
        r = _run_cli([
            "join", "--input-dir", vc_dir, "--out", out,
            "--mode", "auto", "--seam-vfi", "film",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--log",
        ])
        assert r.returncode == 0, r.stderr + r.stdout
        rep = json.load(open(str(tmp_path / "videoc_auto.report.json"), encoding="utf-8"))
        assert rep["seams"][0]["action"] == "morph"
        assert rep["seams"][0]["zone"] == 2
        assert rep["seams"][0].get("multiplier") == 3
        assert rep["output"]["frames"] == 92  # 54 + 36 + 2 bridge frames
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_audio_crossfade_default_and_disable_flag(tmp_path):
    """Audio crossfade is enabled by default in all modes and can be disabled with --no-audio-crossfade."""
    import numpy as np
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    _make_clip(c1, "red", frames=30, fps=24)
    _make_clip(c2, "blue", frames=30, fps=24)

    def _seam_boundary_rms(video_path, boundary_s, window_s=0.008):
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
            stdout=subprocess.PIPE, check=True,
        ).stdout
        pcm = np.frombuffer(raw, dtype=np.float32)
        mid = int(boundary_s * 48000)
        w = int(window_s * 48000)
        return float(np.sqrt(np.mean(pcm[max(mid - w, 0):min(mid + w, len(pcm))] ** 2)))

    # 1. --mode cut (default audio crossfade ON -> dip_crossfade at 1.25s boundary)
    out_cut_on = str(tmp_path / "cut_on.mp4")
    r1 = _run_cli(["join", "--input", c1, c2, "--out", out_cut_on, "--mode", "cut", "--log"])
    assert r1.returncode == 0, r1.stderr + r1.stdout
    rep1 = json.load(open(str(tmp_path / "cut_on.report.json"), encoding="utf-8"))
    assert rep1["audio_crossfade"] is True
    assert rep1["seams"][0]["audio"] == "dip_crossfade"
    # Boundary RMS around cut is attenuated by fade-out/fade-in (FFmpeg sine default RMS ~0.088)
    rms_on = _seam_boundary_rms(out_cut_on, 30 / 24.0)
    assert rms_on < 0.03, f"Expected dip crossfade at cut, got RMS={rms_on}"

    # 2. --mode cut --no-audio-crossfade (audio crossfade OFF -> hard_cut)
    out_cut_off = str(tmp_path / "cut_off.mp4")
    r2 = _run_cli(["join", "--input", c1, c2, "--out", out_cut_off, "--mode", "cut", "--no-audio-crossfade", "--log"])
    assert r2.returncode == 0, r2.stderr + r2.stdout
    rep2 = json.load(open(str(tmp_path / "cut_off.report.json"), encoding="utf-8"))
    assert rep2["audio_crossfade"] is False
    assert rep2["seams"][0]["audio"] == "hard_cut"
    rms_off = _seam_boundary_rms(out_cut_off, 30 / 24.0)
    assert rms_off > 0.06 and rms_off > rms_on * 3.0

    # 3. --mode xfade --no-audio-crossfade
    out_xf_off = str(tmp_path / "xf_off.mp4")
    r3 = _run_cli(["join", "--input", c1, c2, "--out", out_xf_off, "--mode", "xfade", "--no-audio-crossfade", "--log"])
    assert r3.returncode == 0, r3.stderr + r3.stdout
    rep3 = json.load(open(str(tmp_path / "xf_off.report.json"), encoding="utf-8"))
    assert rep3["audio_crossfade"] is False
    assert rep3["seams"][0]["audio"] == "hard_cut"


def test_morph_no_audio_crossfade_flag(tmp_path):
    """--no-audio-crossfade turns morph bridge audio back to silence when explicitly requested."""
    import numpy as np, socket, time, urllib.request
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    seam_vid = str(tmp_path / "seam_zone.mp4")
    _make_clip(c1, "red", frames=15, w=320, h=180, fps=24)
    _make_clip(c2, "blue", frames=15, w=320, h=180, fps=24)
    _make_clip(seam_vid, "yellow", frames=60, w=320, h=180, fps=24)
    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/FILM%20VFI", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        out = str(tmp_path / "morph_no_acf.mp4")
        r = _run_cli([
            "join", "--input", c1, c2, "--out", out,
            "--mode", "auto", "--seam-vfi", "film", "--seam-multiplier", "6",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--no-audio-crossfade", "--log",
        ])
        assert r.returncode == 0, r.stderr + r.stdout
        rep = json.load(open(str(tmp_path / "morph_no_acf.report.json"), encoding="utf-8"))
        assert rep["audio_crossfade"] is False
        assert rep["seams"][0]["audio"] == "silence"
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", out, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
            stdout=subprocess.PIPE, check=True,
        ).stdout
        pcm = np.frombuffer(raw, dtype=np.float32)
        s0 = int((15.2 / 24.0) * 48000)
        s1 = int((19.8 / 24.0) * 48000)
        assert float(np.sqrt(np.mean(pcm[s0:s1] ** 2))) < 0.005
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_default_mode_is_auto_and_deprecated_flags_removed(tmp_path):
    """--mode defaults to auto, and removed legacy flags fail cleanly."""
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    _make_clip(c1, "red", frames=15)
    _make_clip(c2, "blue", frames=15)
    out = str(tmp_path / "nested_dir" / "out_default.mp4")
    r = _run_cli(["join", "--input", c1, c2, "--out", out, "--log"])
    assert r.returncode == 0, r.stderr + r.stdout
    rep = json.load(open(str(tmp_path / "nested_dir" / "out_default.report.json"), encoding="utf-8"))
    assert rep["target"]["mode"] == "auto"
    assert rep["seams"][0]["action"] == "soft_fade"

    for bad_flag in ("--files", "--report", "--rife-seams", "--rife-comfyui-seams"):
        r_bad = _run_cli(["join", bad_flag])
        assert r_bad.returncode != 0


def test_overwrite_confirmation_and_force_flag(tmp_path):
    """Existing --out triggers overwrite prompt; -y overwrites without prompt."""
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    _make_clip(c1, "red", frames=12)
    _make_clip(c2, "blue", frames=12)
    out = str(tmp_path / "existing.mp4")
    with open(out, "wb") as f:
        f.write(b"dummy")

    # Answering 'n' aborts before clobbering file
    r_no = _run_cli(["join", "--input", c1, c2, "--out", out, "--lang", "en"], stdin_text="n\n")
    assert r_no.returncode != 0
    assert "Overwrite?" in (r_no.stdout + r_no.stderr)
    assert open(out, "rb").read() == b"dummy"

    # Answering 'y' overwrites
    r_yes = _run_cli(["join", "--input", c1, c2, "--out", out, "--lang", "en"], stdin_text="y\n")
    assert r_yes.returncode == 0, r_yes.stderr + r_yes.stdout
    assert os.path.getsize(out) > 500

    # -y bypasses prompt completely
    r_force = _run_cli(["join", "--input", c1, c2, "--out", out, "-y", "--lang", "en"])
    assert r_force.returncode == 0, r_force.stderr + r_force.stdout


def test_comfy_temp_cleanup_and_http_upload(tmp_path):
    """ComfyUI/input temp files are removed unless --keep-temp, and omitting --comfy-input uses HTTP /upload/image."""
    import socket, time, urllib.request
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    seam_vid = str(tmp_path / "seam_zone.mp4")
    _make_clip(c1, "red", frames=15, w=320, h=180, fps=24)
    _make_clip(c2, "blue", frames=15, w=320, h=180, fps=24)
    _make_clip(seam_vid, "yellow", frames=60, w=320, h=180, fps=24)
    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/FILM%20VFI", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        # 1. With --comfy-input and default cleanup -> comfy_in has no lingering seam_*.mp4
        out1 = str(tmp_path / "cleanup_out.mp4")
        r1 = _run_cli([
            "join", "--input", c1, c2, "--out", out1,
            "--seam-vfi", "film", "--seam-multiplier", "6",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in),
        ])
        assert r1.returncode == 0, r1.stderr + r1.stdout
        assert [f for f in os.listdir(comfy_in) if f.startswith("seam_")] == []

        # 2. Without --comfy-input -> uploads over HTTP POST /upload/image
        out2 = str(tmp_path / "http_upload_out.mp4")
        r2 = _run_cli([
            "join", "--input", c1, c2, "--out", out2,
            "--seam-vfi", "film", "--seam-multiplier", "6",
            "--comfy-url", f"http://127.0.0.1:{port}", "--no-cache", "--log",
        ])
        assert r2.returncode == 0, r2.stderr + r2.stdout
        rep2 = json.load(open(str(tmp_path / "http_upload_out.report.json"), encoding="utf-8"))
        assert rep2["seams"][0]["action"] == "morph"
        assert rep2["output"]["frames"] == 35
        assert len([f for f in os.listdir(comfy_in) if f.startswith("seam_")]) >= 2
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_smooth_single_video_detects_and_repairs_jump(tmp_path):
    """smooth detects internal cuts/jumps in 1 clip, repairs with morph + audio crossfade, and skips clean clips."""
    import numpy as np, socket, time, urllib.request
    p1 = str(tmp_path / "part1.mp4")
    p2 = str(tmp_path / "part2.mp4")
    joined_cut = str(tmp_path / "single_with_jump.mp4")
    smooth_src = str(tmp_path / "already_smooth.mp4")
    seam_vid = str(tmp_path / "seam_zone.mp4")
    _make_clip(p1, "red", frames=20, w=320, h=180, fps=24)
    _make_clip(p2, "blue", frames=20, w=320, h=180, fps=24)
    _make_clip(smooth_src, "green", frames=30, w=320, h=180, fps=24)
    _make_clip(seam_vid, "yellow", frames=60, w=320, h=180, fps=24)

    # Concatenate p1 + p2 into a single file with a sharp internal jump at frame 19->20
    r_cut = _run_cli(["join", "--input", p1, p2, "--out", joined_cut, "--mode", "cut"])
    assert r_cut.returncode == 0, r_cut.stderr + r_cut.stdout

    # 1. Single-clip analyze finds the internal jump
    rep_a = str(tmp_path / "single_analyze.json")
    r_an = _run_cli(["analyze", "--input", joined_cut, "--log", rep_a, "--lang", "en"])
    assert r_an.returncode == 0, r_an.stderr + r_an.stdout
    data_a = json.load(open(rep_a, encoding="utf-8"))
    assert data_a["single_clip"] is True
    assert len(data_a["seams"]) == 1
    assert data_a["seams"][0]["frame"] == 19

    # 2. smooth on already-smooth clip leaves frame count untouched (0 jumps)
    out_clean = str(tmp_path / "clean_smoothed.mp4")
    r_cl = _run_cli(["smooth", "--input", smooth_src, "--out", out_clean, "--log"])
    assert r_cl.returncode == 0, r_cl.stderr + r_cl.stdout
    rep_cl = json.load(open(str(tmp_path / "clean_smoothed.report.json"), encoding="utf-8"))
    assert rep_cl["seams"] == []
    assert rep_cl["output"]["frames"] == 30

    # 3. smooth with mock ComfyUI repairs internal jump via morph bridge (20 + 20 + 5 = 45 frames)
    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/FILM%20VFI", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        out_repaired = str(tmp_path / "repaired_smooth.mp4")
        r_sm = _run_cli([
            "smooth", "--input", joined_cut, "--out", out_repaired,
            "--seam-vfi", "film", "--seam-multiplier", "6",
            "--comfy-url", f"http://127.0.0.1:{port}", "--log", "--lang", "en",
        ])
        assert r_sm.returncode == 0, r_sm.stderr + r_sm.stdout
        rep_sm = json.load(open(str(tmp_path / "repaired_smooth.report.json"), encoding="utf-8"))
        assert rep_sm["smooth"] is True
        assert rep_sm["seams"][0]["action"] == "morph"
        assert rep_sm["seams"][0]["zone"] == 5
        assert rep_sm["output"]["frames"] == 45
        assert rep_sm["seams"][0]["audio"] == "morph_crossfade"
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", out_repaired, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
            stdout=subprocess.PIPE, check=True,
        ).stdout
        pcm = np.frombuffer(raw, dtype=np.float32)
        s0, s1 = int((20 / 24.0) * 48000), int((25 / 24.0) * 48000)
        assert float(np.sqrt(np.mean(pcm[s0:s1] ** 2))) > 0.05
    finally:
        proc.terminate()
        proc.wait(timeout=5)

def test_explicit_seam_vfi_prompts_cpu_or_abort_when_comfy_unreachable(tmp_path):
    """Unreachable ComfyUI warns about CPU limitations and lets user abort (Q), retry ComfyUI (r), or switch to CPU mode (c)."""
    import argparse
    import socket
    from unittest import mock
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    _make_clip(c1, "red", frames=15)
    _make_clip(c2, "blue", frames=15)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]

    bad_url = f"http://127.0.0.1:{dead_port}"

    # 1. Default / 'q' aborts cleanly with CPU warning shown
    out_j = str(tmp_path / "out_j_abort.mp4")
    rj = _run_cli(
        ["join", "--input", c1, c2, "--out", out_j, "--seam-vfi", "film", "--comfy-url", bad_url, "--lang", "en"],
        stdin_text="q\n",
    )
    assert rj.returncode != 0
    assert "CPU-only mode limitations" in (rj.stdout + rj.stderr)
    assert "r = retry" in (rj.stdout + rj.stderr)
    assert not os.path.exists(out_j)

    out_s = str(tmp_path / "out_s_abort.mp4")
    rs = _run_cli(
        ["smooth", "--input", c1, "--out", out_s, "--seam-vfi", "film", "--comfy-url", bad_url, "--lang", "ru"],
        stdin_text="q\n",
    )
    assert rs.returncode != 0
    assert "Ограничения режима CPU" in (rs.stdout + rs.stderr)
    assert "r = повтор" in (rs.stdout + rs.stderr)
    assert not os.path.exists(out_s)

    # 1b. Choosing 'r' retries ComfyUI connection (both EN 'r' and RU 'п'), and recovers once ComfyUI starts
    attempts = {"n": 0}
    def fake_check_vfi(url, backend):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise SystemExit(f"Cannot connect to {url}")
    a_retry = argparse.Namespace(
        comfy_url=bad_url,
        mode="cut", seam_vfi="film", interp="dup", fit="pad", upscale="cpu",
        cmd="join", overwrite=False, interactive=False,
    )
    answers = iter(["x", "r", "п"])
    with mock.patch.object(jc, "check_vfi_node", side_effect=fake_check_vfi), \
         mock.patch.object(jc, "print_comfy_status") as m_status, \
         mock.patch("builtins.input", side_effect=lambda _p="": next(answers)):
        jc.ensure_comfy_ready_or_prompt_cpu(a_retry)
    assert attempts["n"] == 3
    assert a_retry.seam_vfi == "film"
    m_status.assert_called_once()

    # 2. Choosing 'r' via real CLI retries ComfyUI connection, then 'c' switches cleanly to CPU FFmpeg fallback
    out_cpu_j = str(tmp_path / "out_j_cpu.mp4")
    rcj = _run_cli(
        ["join", "--input", c1, c2, "--out", out_cpu_j, "--seam-vfi", "film", "--comfy-url", bad_url, "--log", "--lang", "en"],
        stdin_text="x\nr\nc\n",
    )
    assert "Retrying ComfyUI connection..." in rcj.stdout
    assert rcj.stdout.count("ComfyUI is unavailable:") == 2
    assert rcj.returncode == 0, rcj.stderr + rcj.stdout
    assert "Switched to CPU mode" in rcj.stdout
    rep_j = json.load(open(str(tmp_path / "out_j_cpu.report.json"), encoding="utf-8"))
    assert rep_j["vfi_backend"] == "none"
    assert rep_j["seams"][0]["action"] == "soft_fade"

    # 3. Top-level -h shows detailed RU and EN help
    h_en = _run_cli(["--lang", "en", "-h"])
    assert h_en.returncode == 0 and "JOIN MODES" in h_en.stdout and "smooth" in h_en.stdout
    h_ru = _run_cli(["--lang", "ru", "-h"])
    assert h_ru.returncode == 0 and "РЕЖИМЫ СБОРКИ" in h_ru.stdout and "ПОДКОМАНДЫ" in h_ru.stdout

def test_manual_mode_picks_film_or_rife_without_cli_seam_vfi(tmp_path):
    """In --mode manual without --seam-vfi, menu offers FILM/RIFE and applies morph in one pass."""
    import socket, time, urllib.request
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    seam_vid = str(tmp_path / "seam_zone.mp4")
    _make_clip(c1, "red", frames=15, w=320, h=180, fps=24)
    _make_clip(c2, "blue", frames=15, w=320, h=180, fps=24)
    _make_clip(seam_vid, "yellow", frames=60, w=320, h=180, fps=24)
    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/FILM%20VFI", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        out = str(tmp_path / "manual_pick_film.mp4")
        # 5 (morph) -> 1 (FILM) -> 3 (preset morph_large M=6, bridge +5f, single pass)
        r = _run_cli(
            [
                "join", "--input", c1, c2, "--out", out,
                "--mode", "manual",
                "--comfy-url", f"http://127.0.0.1:{port}",
                "--comfy-input", str(comfy_in),
                "--log", "--lang", "en", "-y",
            ],
            stdin_text="5\n1\n3\n",
        )
        assert r.returncode == 0, r.stderr + r.stdout
        assert "[select FILM / RIFE]" in r.stdout
        assert '--seam-vfi film --seam-override "1:morph@M6"' in r.stdout
        rep = json.load(open(str(tmp_path / "manual_pick_film.report.json"), encoding="utf-8"))
        assert rep["vfi_backend"] == "film"
        assert rep["seams"][0]["action"] == "morph"
        assert rep["seams"][0]["zone"] == 5
        assert rep["seams"][0]["preset"] == "morph_large"
        assert rep["seams"][0]["preset_source"] == "manual"
        assert rep["output"]["frames"] == 35
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_audio_exact_overlap_and_long_fade_cap(tmp_path):
    """exact drop_duplicate uses 30-40ms honest overlap (no dip hole); long fade caps audio overlap at 300ms."""
    import numpy as np
    c1 = str(tmp_path / "ex1.mp4")
    c2 = str(tmp_path / "ex2.mp4")
    # Identical frame color -> matched=True duplicate frame dropped at seam
    _make_clip(c1, "red", frames=30, fps=24)
    _make_clip(c2, "red", frames=30, fps=24)
    out_exact = str(tmp_path / "out_exact.mp4")
    r_ex = _run_cli(["join", "--input", c1, c2, "--out", out_exact, "--mode", "exact", "--log"])
    assert r_ex.returncode == 0, r_ex.stderr + r_ex.stdout
    rep_ex = json.load(open(str(tmp_path / "out_exact.report.json"), encoding="utf-8"))
    assert rep_ex["seams"][0]["action"] == "drop_duplicate"
    assert rep_ex["seams"][0]["audio"] == "exact_crossfade"
    # Audio duration matches video duration closely (59 frames @ 24fps = 2.458s)
    v_dur = rep_ex["output"]["duration"]
    raw_ex = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", out_exact, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
        stdout=subprocess.PIPE, check=True,
    ).stdout
    pcm_ex = np.frombuffer(raw_ex, dtype=np.float32)
    a_dur = len(pcm_ex) / 48000.0
    assert abs(a_dur - v_dur) < 0.06, f"Audio/video drift on exact: a={a_dur:.3f}, v={v_dur:.3f}"
    # No silence dip hole at the 30/24 = 1.25s boundary: midpoint RMS stays substantial
    mid = int(1.25 * 48000)
    w = int(0.012 * 48000)
    rms_mid = float(np.sqrt(np.mean(pcm_ex[mid - w:mid + w] ** 2)))
    assert rms_mid > 0.04, f"Expected smooth exact overlap without dip hole, got RMS={rms_mid}"

    # Long soft_fade (e.g. --fade-ms 800 on auto/cut fallback -> 1.2s different scenes) caps overlap
    d1 = str(tmp_path / "diff1.mp4")
    d2 = str(tmp_path / "diff2.mp4")
    _make_clip(d1, "red", frames=48, fps=24)
    _make_clip(d2, "blue", frames=48, fps=24)
    out_lf = str(tmp_path / "out_longfade.mp4")
    r_lf = _run_cli(["join", "--input", d1, d2, "--out", out_lf, "--mode", "auto", "--fade-ms", "800", "--log"])
    assert r_lf.returncode == 0, r_lf.stderr + r_lf.stdout
    rep_lf = json.load(open(str(tmp_path / "out_longfade.report.json"), encoding="utf-8"))
    assert rep_lf["seams"][0]["action"] == "soft_fade"
    assert rep_lf["seams"][0]["audio"] == "crossfade_capped"
    raw_lf = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", out_lf, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
        stdout=subprocess.PIPE, check=True,
    ).stdout
    a_dur_lf = len(np.frombuffer(raw_lf, dtype=np.float32)) / 48000.0
    assert abs(a_dur_lf - rep_lf["output"]["duration"]) < 0.06


def test_long_morph_audio_modes_ambient_stretch_and_auto(tmp_path):
    """Long morph bridges (>220ms) support ambient (capped tail), stretch (forward atempo), and auto."""
    import numpy as np, socket, time, urllib.request
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    seam_vid = str(tmp_path / "seam_zone.mp4")
    _make_clip(c1, "red", frames=30, w=320, h=180, fps=24)
    # Give c2 a distinct 660 Hz tone so crossfade midpoint doesn't cancel pure 440Hz phase
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=24:d=1.2500",
        "-f", "lavfi", "-i", "sine=frequency=660:duration=1.2500",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", c2,
    ], check=True)
    _make_clip(seam_vid, "yellow", frames=80, w=320, h=180, fps=24)
    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/FILM%20VFI", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        # M=12 @ 24fps -> Z=11 frames = 0.458s (> 0.22s long morph threshold)
        # 1. Explicit --morph-audio ambient
        out_amb = str(tmp_path / "morph_amb.mp4")
        r_amb = _run_cli([
            "join", "--input", c1, c2, "--out", out_amb,
            "--mode", "auto", "--seam-vfi", "film", "--seam-multiplier", "12",
            "--morph-audio", "ambient",
            "--comfy-url", f"http://127.0.0.1:{port}", "--comfy-input", str(comfy_in), "--log",
        ])
        assert r_amb.returncode == 0, r_amb.stderr + r_amb.stdout
        rep_amb = json.load(open(str(tmp_path / "morph_amb.report.json"), encoding="utf-8"))
        assert rep_amb["seams"][0]["audio"] == "morph_ambient"
        assert rep_amb["output"]["frames"] == 71  # 30 + 11 + 30
        raw_amb = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", out_amb, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
            stdout=subprocess.PIPE, check=True,
        ).stdout
        pcm_amb = np.frombuffer(raw_amb, dtype=np.float32)
        assert abs(len(pcm_amb) / 48000.0 - rep_amb["output"]["duration"]) < 0.06
        # Center of 0.458s bridge (around 1.25 + 0.23 = 1.48s) stays quiet because tails <= 150ms
        mid_a = int(1.48 * 48000)
        assert float(np.sqrt(np.mean(pcm_amb[mid_a - 1200:mid_a + 1200] ** 2))) < 0.01

        # 2. Explicit --morph-audio stretch (continuous tone -> forward WSOLA atempo)
        out_str = str(tmp_path / "morph_str.mp4")
        r_str = _run_cli([
            "join", "--input", c1, c2, "--out", out_str,
            "--mode", "auto", "--seam-vfi", "film", "--seam-multiplier", "12",
            "--morph-audio", "stretch",
            "--comfy-url", f"http://127.0.0.1:{port}", "--comfy-input", str(comfy_in), "--log",
        ])
        assert r_str.returncode == 0, r_str.stderr + r_str.stdout
        rep_str = json.load(open(str(tmp_path / "morph_str.report.json"), encoding="utf-8"))
        assert rep_str["seams"][0]["audio"] == "morph_stretch"
        raw_str = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", out_str, "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
            stdout=subprocess.PIPE, check=True,
        ).stdout
        pcm_str = np.frombuffer(raw_str, dtype=np.float32)
        assert abs(len(pcm_str) / 48000.0 - rep_str["output"]["duration"]) < 0.06
        # Center of stretched bridge remains actively sounding (not muted!)
        assert float(np.sqrt(np.mean(pcm_str[mid_a - 1200:mid_a + 1200] ** 2))) > 0.02

        # 3. Default --morph-audio auto on continuous synthetic sine picks stretch
        out_auto = str(tmp_path / "morph_auto.mp4")
        r_auto = _run_cli([
            "join", "--input", c1, c2, "--out", out_auto,
            "--mode", "auto", "--seam-vfi", "film", "--seam-multiplier", "12",
            "--comfy-url", f"http://127.0.0.1:{port}", "--comfy-input", str(comfy_in), "--log",
        ])
        assert r_auto.returncode == 0, r_auto.stderr + r_auto.stdout
        rep_auto = json.load(open(str(tmp_path / "morph_auto.report.json"), encoding="utf-8"))
        assert rep_auto["seams"][0]["audio"] == "morph_stretch"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_semiauto_presets_fps_portability_legacy_and_dialog_controls(tmp_path):
    """Covers TZ criteria 1-6: presets in plan/report, FPS-independent tokens, legacy tokens, conflicts, -/+, back [b], and smooth."""
    c24_a = str(tmp_path / "a24.mp4")
    c24_b = str(tmp_path / "b24.mp4")
    _make_clip(c24_a, "red", frames=36, fps=24)
    _make_clip(c24_b, "blue", frames=36, fps=24)

    c30_a = str(tmp_path / "a30.mp4")
    c30_b = str(tmp_path / "b30.mp4")
    _make_clip(c30_a, "red", frames=45, fps=30)
    _make_clip(c30_b, "blue", frames=45, fps=30)

    # Criterion 1 & 2 & 4 & 6: Pick fade -> preset 1 (fade_short 120ms) emits conflict notice on different scenes & replay token
    # Also test '+' step shorter->longer on Screen 1, then go back via [b] wait—single seam, test [n] back: no, test -/+ right here!
    out_q = str(tmp_path / "semi_preset.mp4")
    r_q = _run_cli(
        ["join", "--input", c24_a, c24_b, "--out", out_q, "--mode", "auto", "-i", "--lang", "en", "--log"],
        # Choose 3 (fade) -> 1 (fade_short 120ms): emits metric conflict notice and builds
        stdin_text="3\n1\n",
    )
    assert r_q.returncode == 0, r_q.stderr + r_q.stdout
    assert "fade_short" in r_q.stdout
    assert "Notice:" in r_q.stdout  # non-blocking conflict warning on different scenes + fade_short
    assert 'Replay manual choices with: --seam-override "1:fade@120ms"' in r_q.stdout
    rep_q = json.load(open(str(tmp_path / "semi_preset.report.json"), encoding="utf-8"))
    assert rep_q["seams"][0]["preset"] == "fade_short"
    assert rep_q["seams"][0]["preset_source"] == "manual"
    assert rep_q["seams"][0]["zone"] == 3  # round(0.120 * 24) = 3

    # Criterion 3: Same FPS-independent token 1:fade@400ms on 24fps (10f) vs 30fps (12f) gives identical 0.40s duration
    out_24 = str(tmp_path / "tok24.mp4")
    out_30 = str(tmp_path / "tok30.mp4")
    r24 = _run_cli(["join", "--input", c24_a, c24_b, "--out", out_24, "--seam-override", "1:fade@400ms", "--log"])
    r30 = _run_cli(["join", "--input", c30_a, c30_b, "--out", out_30, "--seam-override", "1:fade@400ms", "--log"])
    assert r24.returncode == 0 and r30.returncode == 0
    rep24 = json.load(open(str(tmp_path / "tok24.report.json"), encoding="utf-8"))
    rep30 = json.load(open(str(tmp_path / "tok30.report.json"), encoding="utf-8"))
    assert rep24["seams"][0]["zone"] == 10 and rep24["seams"][0]["preset"] == "fade_medium"
    assert rep30["seams"][0]["zone"] == 12 and rep30["seams"][0]["preset"] == "fade_medium"
    assert abs((rep24["seams"][0]["zone"] / 24.0) - (rep30["seams"][0]["zone"] / 30.0)) <= (1.0 / 24.0)

    # Criterion 5: Legacy frame-based token 1:fade:10 still sets exact 10 frames even at 30fps
    out_leg = str(tmp_path / "legacy.mp4")
    r_leg = _run_cli(["join", "--input", c30_a, c30_b, "--out", out_leg, "--seam-override", "1:fade:10", "--log"])
    assert r_leg.returncode == 0
    rep_leg = json.load(open(str(tmp_path / "legacy.report.json"), encoding="utf-8"))
    assert rep_leg["seams"][0]["zone"] == 10
    assert rep_leg["seams"][0]["preset_source"] == "manual"

    # Global --seam-preset works cleanly without interactive dialog
    out_sp = str(tmp_path / "sp.mp4")
    r_sp = _run_cli(["join", "--input", c24_a, c24_b, "--out", out_sp, "--seam-preset", "fade_short", "--log"])
    assert r_sp.returncode == 0
    rep_sp = json.load(open(str(tmp_path / "sp.report.json"), encoding="utf-8"))
    assert rep_sp["seams"][0]["preset"] == "fade_short"
    assert rep_sp["seams"][0]["preset_source"] == "preset"
    assert rep_sp["seams"][0]["zone"] == 3

    # Multi-seam navigation: '-' / '+' step on seam 1, advance, 'b' back to seam 1 and pick cut
    c24_c = str(tmp_path / "c24.mp4")
    _make_clip(c24_c, "green", frames=36, fps=24)
    out_nav = str(tmp_path / "nav.mp4")
    r_nav = _run_cli(
        ["join", "--input", c24_a, c24_b, c24_c, "--out", out_nav, "--mode", "manual", "--lang", "en", "--log"],
        # Seam 1: '-' steps 600ms->400ms, enter accepts; Seam 2: 'b' back to seam 1 -> '2' (cut); Seam 2: 'A' accept all
        stdin_text="-\na\nb\n2\nA\n",
    )
    assert r_nav.returncode == 0, r_nav.stderr + r_nav.stdout
    rep_nav = json.load(open(str(tmp_path / "nav.report.json"), encoding="utf-8"))
    assert rep_nav["seams"][0]["action"] == "hard_cut" and rep_nav["seams"][0]["preset"] == "cut"
    assert rep_nav["seams"][1]["preset_source"] == "auto"
    assert 'Replay manual choices with: --seam-override "1:cut"' in r_nav.stdout


def test_smooth_manual_hides_exact_and_edits_jump(tmp_path):
    """In smooth manual mode, 1) exact is hidden from Families and -/+ stepping works cleanly."""
    v1 = str(tmp_path / "p1.mp4")
    v2 = str(tmp_path / "p2.mp4")
    joined = str(tmp_path / "jump_src.mp4")
    _make_clip(v1, "red", frames=24, w=320, h=180, fps=24)
    _make_clip(v2, "blue", frames=24, w=320, h=180, fps=24)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", v1, "-i", v2,
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v];[0:a][1:a]concat=n=2:v=0:a=1[a]",
        "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", joined,
    ], check=True)
    out_sm = str(tmp_path / "sm_manual.mp4")
    r = _run_cli(
        ["smooth", "--input", joined, "--out", out_sm, "--mode", "manual", "--lang", "en", "--log"],
        # Step '-' (600ms->400ms) and accept
        stdin_text="-\na\n",
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "1) exact" not in r.stdout
    rep = json.load(open(str(tmp_path / "sm_manual.report.json"), encoding="utf-8"))
    assert rep["seams"][0]["preset"] == "fade_medium"
    assert rep["seams"][0]["preset_source"] == "manual"


def test_filename_order_detection_and_interactive_picker(tmp_path):
    """Detects mixed/output-like filenames while allowing skipped numbers in one template; tests list & step-by-step pickers."""
    # 1. Unit checks on detect_filename_order_issues
    clean_skipped = ["d/video_1.mp4", "d/video_2.mp4", "d/video_5.mp4"]
    assert jc.detect_filename_order_issues(clean_skipped)["ambiguous"] is False

    uniform_out = ["d/out_1.mp4", "d/out_2.mp4", "d/out_3.mp4"]
    assert jc.detect_filename_order_issues(uniform_out)["ambiguous"] is False

    no_nums = ["d/intro.mp4", "d/middle.mp4", "d/outro.mp4"]
    assert jc.detect_filename_order_issues(no_nums)["ambiguous"] is True

    mixed = [
        "d/finalvideo.mp4",
        "d/video6.mp4",
        "d/video_1.mp4",
        "d/video_2.mp4",
        "d/video_5.mp4",
    ]
    scan = jc.detect_filename_order_issues(mixed)
    assert scan["ambiguous"] is True
    assert "d/finalvideo.mp4" in scan["tags"]

    # 2. Fast CLI analyze test with user's exact filenames & one-shot sequence "3,4,5,2" (dropping finalvideo.mp4)
    mix_dir = tmp_path / "mix"
    mix_dir.mkdir()
    _make_clip(str(mix_dir / "finalvideo.mp4"), "black", frames=6, fps=24)
    _make_clip(str(mix_dir / "video6.mp4"), "yellow", frames=6, fps=24)
    _make_clip(str(mix_dir / "video_1.mp4"), "red", frames=6, fps=24)
    _make_clip(str(mix_dir / "video_2.mp4"), "green", frames=6, fps=24)
    _make_clip(str(mix_dir / "video_5.mp4"), "blue", frames=6, fps=24)

    rep_an = tmp_path / "an.report.json"
    # natural order puts: 1) finalvideo.mp4, 2) video6.mp4, 3) video_1.mp4, 4) video_2.mp4, 5) video_5.mp4
    r_list = _run_cli(
        ["analyze", "--input-dir", str(mix_dir), "--log", str(rep_an), "--lang", "en"],
        stdin_text="3,4,5,2\n",
    )
    assert r_list.returncode == 0, r_list.stderr + r_list.stdout
    assert "ambiguous filename sequence" in r_list.stdout
    assert "[looks like previous render]" in r_list.stdout
    assert "Replay exact order without prompt: --input" in r_list.stdout
    rep_data = json.load(open(str(rep_an), encoding="utf-8"))
    assert [c["name"] for c in rep_data["clips"]] == [
        "video_1.mp4", "video_2.mp4", "video_5.mp4", "video6.mp4"
    ]

    # 3. Step-by-step 's' picker on join (3 -> 4 -> 5 -> 2 -> Enter to finish)
    out_step = str(tmp_path / "ordered_step.mp4")
    r_step = _run_cli(
        ["join", "--input-dir", str(mix_dir), "--out", out_step, "--mode", "cut", "--lang", "en", "--log", "-y"],
        stdin_text="s\n3\n4\n5\n2\n\n",
    )
    assert r_step.returncode == 0, r_step.stderr + r_step.stdout
    rep_step = json.load(open(str(tmp_path / "ordered_step.report.json"), encoding="utf-8"))
    assert [c["name"] for c in rep_step["clips"]] == [
        "video_1.mp4", "video_2.mp4", "video_5.mp4", "video6.mp4"
    ]

    # 4. Clean folder with skipped numbers only (video_1, video_2, video_5) does NOT prompt
    clean_dir = tmp_path / "clean_skip"
    clean_dir.mkdir()
    _make_clip(str(clean_dir / "video_1.mp4"), "red", frames=6, fps=24)
    _make_clip(str(clean_dir / "video_2.mp4"), "green", frames=6, fps=24)
    _make_clip(str(clean_dir / "video_5.mp4"), "blue", frames=6, fps=24)
    r_clean = _run_cli(["analyze", "--input-dir", str(clean_dir), "--lang", "en"])
    assert r_clean.returncode == 0, r_clean.stderr + r_clean.stdout
    assert "ambiguous filename sequence" not in r_clean.stdout

    # 5. EOF stdin does not stall or crash on ambiguous directory
    r_eof = _run_cli(["analyze", "--input-dir", str(mix_dir), "--lang", "en"], stdin_text="")
    assert r_eof.returncode == 0, r_eof.stderr + r_eof.stdout
    assert "EOF: using default natural order" in r_eof.stdout
def test_resolution_and_fps_selection_dialog(tmp_path):
    """Prompts for resolution/fit/FPS/interp only when resolution or FPS differs (not frame count), with -y and EOF safety."""
    c1 = str(tmp_path / "clip_1.mp4")
    c2 = str(tmp_path / "clip_2.mp4")
    # Different resolution (320x180 vs 240x320), different aspect ratio, different FPS (24 vs 30)
    _make_clip(c1, "red", frames=8, w=320, h=180, fps=24)
    _make_clip(c2, "blue", frames=10, w=240, h=320, fps=30)

    # 1. Interactive choice: custom 320x240, fit=crop (2), FPS=30 (option 2), interp=minterpolate (2)
    out_custom = str(tmp_path / "out_custom.mp4")
    r = _run_cli(
        ["join", "--input", c1, c2, "--out", out_custom, "--mode", "cut", "--log", "--lang", "en"],
        stdin_text="320x240\n2\n1\n2\n2\n",
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "Clip resolutions differ -> choose target output resolution:" in r.stdout
    assert "Aspect ratios differ (pad bars up to" in r.stdout
    assert "5) ProPainterOutpaint" in r.stdout
    assert "Clip FPS values differ -> choose target output FPS:" in r.stdout
    assert "Target 30 fps exceeds 24 fps -> choose FPS upsampling method:" in r.stdout
    assert (
        "Replay format choices without prompt: --width 320 --height 240 --fit crop --crop-anchor top --fps 30 --interp minterpolate"
        in r.stdout
    )
    rep = json.load(open(str(tmp_path / "out_custom.report.json"), encoding="utf-8"))
    assert rep["target"]["width"] == 320
    assert rep["target"]["height"] == 240
    assert abs(rep["target"]["fps"] - 30.0) < 0.01
    assert rep["target"]["fit"] == "crop"
    assert rep["target"]["crop_anchor"] == "top"
    assert rep["target"]["interp"] == "minterpolate"
    info_out = jc.ffprobe(out_custom)
    assert (info_out["width"], info_out["height"]) == (320, 240)
    assert abs(info_out["fps"] - 30.0) < 0.1

    # 2. Same resolution & same FPS, ONLY different frame counts -> NO prompt
    s1 = str(tmp_path / "same_1.mp4")
    s2 = str(tmp_path / "same_2.mp4")
    _make_clip(s1, "red", frames=8, w=320, h=180, fps=24)
    _make_clip(s2, "green", frames=18, w=320, h=180, fps=24)
    out_same = str(tmp_path / "out_same.mp4")
    r_same = _run_cli(
        ["join", "--input", s1, s2, "--out", out_same, "--mode", "cut", "--lang", "en"],
        stdin_text="",
    )
    assert r_same.returncode == 0, r_same.stderr + r_same.stdout
    assert "choose target output resolution" not in r_same.stdout
    assert "choose target output FPS" not in r_same.stdout

    # 3. Non-interactive -y in cut/auto skips format prompt; explicit --width/--height/--fps also skips
    out_yes = str(tmp_path / "out_yes.mp4")
    r_yes = _run_cli(
        ["join", "--input", c1, c2, "--out", out_yes, "--mode", "cut", "-y", "--lang", "en"],
        stdin_text="",
    )
    assert r_yes.returncode == 0, r_yes.stderr + r_yes.stdout
    assert "choose target output resolution" not in r_yes.stdout
    assert "choose target output FPS" not in r_yes.stdout

    # 4. EOF stdin without -y falls back safely to defaults (first clip 320x180 @ 24fps)
    out_eof = str(tmp_path / "out_eof.mp4")
    r_eof = _run_cli(
        ["join", "--input", c1, c2, "--out", out_eof, "--mode", "cut", "--log", "--lang", "en"],
        stdin_text="",
    )
    assert r_eof.returncode == 0, r_eof.stderr + r_eof.stdout
    assert "EOF: using default resolution 320x180" in r_eof.stdout
    rep_eof = json.load(open(str(tmp_path / "out_eof.report.json"), encoding="utf-8"))
    assert (rep_eof["target"]["width"], rep_eof["target"]["height"]) == (320, 180)
    assert abs(rep_eof["target"]["fps"] - 24.0) < 0.01
    # 5. Fast unit checks on prompt_target_format edge cases (manual -y, explicit flags, RIFE choice, Russian prompt)
    import unittest.mock as mock
    infos_mix = [
        {"width": 640, "height": 360, "fps": 24.0},
        {"width": 1280, "height": 720, "fps": 30.0},
    ]
    # 5a. --mode manual -y still prompts; picking option 2 (1280x720), option 2 FPS (30), option 3 interp (rife)
    a_man = argparse.Namespace(
        width=None, height=None, fps=None, fps_pick="first",
        fit="pad", interp="dup", fps_workflow=None, mode="manual",
        interactive=False, overwrite=True,
        _fps_pick_explicit=False, _fit_explicit=False, _interp_explicit=False,
    )
    answers_man = iter(["2", "1", "2", "3"])
    with mock.patch("builtins.input", side_effect=lambda _="": next(answers_man)):
        w, h, fps_val = jc.prompt_target_format(infos_mix, a_man, jc.os.path.dirname(jc.__file__), lang="ru")
    assert (w, h, fps_val) == (1280, 720, 30.0)
    assert a_man.interp == "rife"
    assert a_man.fps_workflow and a_man.fps_workflow.endswith("rife_fps_api.json")

    # 5b. Explicit --width/--height skips resolution prompt, only asks FPS
    a_fps_only = argparse.Namespace(
        width=1920, height=1080, fps=None, fps_pick="first",
        fit="pad", interp="dup", fps_workflow=None, mode="auto",
        interactive=False, overwrite=False,
        _fps_pick_explicit=False, _fit_explicit=False, _interp_explicit=False,
    )
    answers_fps = iter(["1", "2"])
    with mock.patch("builtins.input", side_effect=lambda _="": next(answers_fps)):
        w, h, fps_val = jc.prompt_target_format(infos_mix, a_fps_only, jc.os.path.dirname(jc.__file__), lang="en")
    assert (w, h, fps_val) == (1920, 1080, 24.0)
    assert getattr(a_fps_only, "fps_down", None) == "blend"
def test_interp_film_and_content_cache(tmp_path):
    """Supports --interp film via film_fps_api.json and caches VFI seams + FPS upscaling across partial clip rebuilds."""
    import glob, socket, time, unittest.mock as mock, urllib.request

    # 1. Interactive FPS dialog offers 4) film and selects film_fps_api.json
    infos_mix = [
        {"width": 320, "height": 180, "fps": 24.0},
        {"width": 320, "height": 180, "fps": 48.0},
    ]
    a_film = argparse.Namespace(
        width=None, height=None, fps=None, fps_pick="first",
        fit="pad", interp="dup", fps_workflow=None, mode="auto",
        interactive=False, overwrite=False,
        _fps_pick_explicit=False, _fit_explicit=False, _interp_explicit=False,
    )
    ans = iter(["2", "4"])
    with mock.patch("builtins.input", side_effect=lambda _="": next(ans)):
        w, h, f_out = jc.prompt_target_format(infos_mix, a_film, jc.os.path.dirname(jc.__file__), lang="en")
    assert (w, h, f_out) == (320, 180, 48.0)
    assert a_film.interp == "film"
    assert a_film.fps_workflow and a_film.fps_workflow.endswith("film_fps_api.json")

    # 2. End-to-end 4-clip chain with mock_comfy: --interp film + --seam-vfi film + content cache
    c1 = str(tmp_path / "v1.mp4")
    c2 = str(tmp_path / "v2.mp4")
    c3 = str(tmp_path / "v3.mp4")
    c4 = str(tmp_path / "v4.mp4")
    seam_vid = str(tmp_path / "seam_zone.mp4")
    _make_clip(c1, "red", frames=6, w=320, h=180, fps=24)
    _make_clip(c2, "green", frames=8, w=320, h=180, fps=24)
    _make_clip(c3, "blue", frames=12, w=320, h=180, fps=48)
    _make_clip(c4, "yellow", frames=10, w=320, h=180, fps=24)
    _make_clip(seam_vid, "white", frames=30, w=320, h=180, fps=48)

    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/FILM%20VFI", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        out1 = str(tmp_path / "out1.mp4")
        r1 = _run_cli([
            "join", "--input", c1, c2, c3, c4, "--out", out1,
            "--mode", "auto", "--seam-vfi", "film", "--seam-multiplier", "4",
            "--interp", "film", "--fps", "48",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in),
            "--lang", "en", "--log", "-y",
        ])
        assert r1.returncode == 0, r1.stderr + r1.stdout
        cache_dir = tmp_path / ".join_clips_cache"
        assert cache_dir.is_dir()
        fps_cached_1 = sorted(glob.glob(str(cache_dir / "fps_film_*.mp4")))
        seam_cached_1 = sorted(glob.glob(str(cache_dir / "seam_*.mp4")))
        assert len(fps_cached_1) == 3  # c1, c2, c4 were 24->48fps
        assert len(seam_cached_1) == 3  # 3 seams
        mock_after_r1 = len(os.listdir(mock_work))
        assert mock_after_r1 == 3, f'mock_work={os.listdir(mock_work)}'

        # Edit ONLY clip 4 (yellow -> magenta): c1, c2, c3 and seams 1 & 2 MUST hit cache!
        _make_clip(c4, "magenta", frames=12, w=320, h=180, fps=24)
        out2 = str(tmp_path / "out2.mp4")
        r2 = _run_cli([
            "join", "--input", c1, c2, c3, c4, "--out", out2,
            "--mode", "auto", "--seam-vfi", "film", "--seam-multiplier", "4",
            "--interp", "film", "--fps", "48",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in),
            "--lang", "en", "--log", "-y",
        ])
        assert r2.returncode == 0, r2.stderr + r2.stdout
        assert r2.stdout.count("cache hit (film fps):") == 2  # c1 and c2
        assert r2.stdout.count("cache hit (seam):") == 2      # seams 1 and 2
        # Only 1 new film_fps chunk ran in mock_comfy (for edited c4)
        assert len(os.listdir(mock_work)) == mock_after_r1 + 1
        rep2 = json.load(open(str(tmp_path / "out2.report.json"), encoding="utf-8"))
        assert rep2["target"]["interp"] == "film"
        assert abs(rep2["target"]["fps"] - 48.0) < 0.01

        # --no-cache skips reading cache even when nothing changed
        out3 = str(tmp_path / "out3.mp4")
        r3 = _run_cli([
            "join", "--input", c1, c2, c3, c4, "--out", out3,
            "--mode", "auto", "--seam-vfi", "film", "--seam-multiplier", "4",
            "--interp", "film", "--fps", "48", "--no-cache",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in),
            "--lang", "en", "-y",
        ])
        assert r3.returncode == 0, r3.stderr + r3.stdout
        assert "cache hit" not in r3.stdout
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def _read_pixel_rgb(video_path, w, h, x, y):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", video_path,
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    idx = (y * w + x) * 3
    return raw[idx], raw[idx + 1], raw[idx + 2]


def test_six_option_fit_and_propainter_outpaint(tmp_path):
    """Covers pixel-gap detection (720x1310 vs 720x1280), 6-option fit dialog, crop anchors, blur borders, and ProPainterOutpaint cache/fallback."""
    import glob, io, socket, time, unittest.mock as mock, urllib.request
    from contextlib import redirect_stdout

    # 1. Pixel-level discrepancy catches 720x1310 -> 720x1280 even when aspect delta < 0.02, and labels 'most clips'
    st_small = jc._clip_fit_stats(720, 1310, 720, 1280)
    assert st_small["pad_gap"] == 16
    assert st_small["crop_cut"] == 30
    assert st_small["crop_loss_pct"] < 8.0

    infos_720 = [
        {"width": 1080, "height": 1920, "fps": 24.0},
        {"width": 720, "height": 1310, "fps": 24.0},
        {"width": 720, "height": 1310, "fps": 24.0},
        {"width": 720, "height": 1280, "fps": 24.0},
    ]
    a_pick = argparse.Namespace(
        width=None, height=None, fps=None, fps_pick="first",
        fit="pad", crop_anchor="center", outpaint_workflow=None,
        interp="dup", fps_workflow=None, mode="auto",
        interactive=False, overwrite=False,
        _fps_pick_explicit=False, _fit_explicit=False,
        _crop_anchor_explicit=False, _interp_explicit=False,
    )
    ans = iter(["3", "5"])  # choose 720x1280 + ProPainterOutpaint
    buf = io.StringIO()
    with redirect_stdout(buf), mock.patch("builtins.input", side_effect=lambda _="": next(ans)):
        w, h, _fps = jc.prompt_target_format(infos_720, a_pick, REPO, lang="en")
    out_txt = buf.getvalue()
    assert (w, h) == (720, 1280)
    assert "most clips" in out_txt
    assert "Aspect ratios differ (pad bars up to" in out_txt
    assert a_pick.fit == "outpaint"
    assert a_pick.outpaint_workflow and a_pick.outpaint_workflow.endswith("propainter_outpaint_offload_api.json")

    # 2. Crop anchor pixel test: top (red) vs bottom (blue) stacked 160x300 clip cropped to 160x200
    stacked = str(tmp_path / "stacked_160x300.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=red:s=160x150:r=24:d=0.25",
        "-f", "lavfi", "-i", "color=c=blue:s=160x150:r=24:d=0.25",
        "-filter_complex", "[0:v][1:v]vstack=inputs=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", stacked,
    ], check=True)
    c_match = str(tmp_path / "match_160x200.mp4")
    _make_clip(c_match, "green", frames=6, w=160, h=200, fps=24)

    out_top = str(tmp_path / "out_top.mp4")
    r_top = _run_cli([
        "join", "--input", stacked, c_match, "--out", out_top,
        "--width", "160", "--height", "200", "--fit", "crop", "--crop-anchor", "top",
        "--mode", "cut", "-y", "--lang", "en",
    ])
    assert r_top.returncode == 0, r_top.stderr + r_top.stdout
    rt, gt, bt = _read_pixel_rgb(out_top, 160, 200, 80, 100)
    assert rt > 200 and bt < 50, f"top anchor should keep red at y=100, got {(rt, gt, bt)}"

    out_bot = str(tmp_path / "out_bot.mp4")
    r_bot = _run_cli([
        "join", "--input", stacked, c_match, "--out", out_bot,
        "--width", "160", "--height", "200", "--fit", "crop", "--crop-anchor", "bottom",
        "--mode", "cut", "-y", "--lang", "en",
    ])
    assert r_bot.returncode == 0, r_bot.stderr + r_bot.stdout
    rb, gb, bb = _read_pixel_rgb(out_bot, 160, 200, 80, 100)
    assert bb > 200 and rb < 50, f"bottom anchor should keep blue at y=100, got {(rb, gb, bb)}"

    out_ctr = str(tmp_path / "out_ctr.mp4")
    r_ctr = _run_cli([
        "join", "--input", stacked, c_match, "--out", out_ctr,
        "--width", "160", "--height", "200", "--fit", "crop", "--crop-anchor", "center",
        "--mode", "cut", "-y", "--lang", "en",
    ])
    assert r_ctr.returncode == 0, r_ctr.stderr + r_ctr.stdout
    rc1, _, bc1 = _read_pixel_rgb(out_ctr, 160, 200, 80, 10)
    rc2, _, bc2 = _read_pixel_rgb(out_ctr, 160, 200, 80, 190)
    assert rc1 > 200 and bc2 > 200, f"center anchor expected red top & blue bottom: {(rc1, bc1)}, {(rc2, bc2)}"

    # 3. Blur fit mode produces non-black blurred borders instead of black pad bars
    green_narrow = str(tmp_path / "green_100x200.mp4")
    _make_clip(green_narrow, "lime", frames=6, w=100, h=200, fps=24)
    out_blur = str(tmp_path / "out_blur.mp4")
    r_blur = _run_cli([
        "join", "--input", green_narrow, c_match, "--out", out_blur,
        "--width", "160", "--height", "200", "--fit", "blur",
        "--mode", "cut", "-y", "--lang", "en",
    ])
    assert r_blur.returncode == 0, r_blur.stderr + r_blur.stdout
    rb_edge, gb_edge, bb_edge = _read_pixel_rgb(out_blur, 160, 200, 8, 100)
    assert gb_edge > 80, f"blur left border should be blurred green, not black: {(rb_edge, gb_edge, bb_edge)}"

    # 4. Offline ComfyUI CPU fallback for --fit outpaint switches to blur
    a_fb = argparse.Namespace(
        comfy_url="http://127.0.0.1:9",
        mode="cut", seam_vfi="none", interp="dup", fit="outpaint",
        overwrite=False, interactive=False,
    )
    with mock.patch("builtins.input", return_value="1"):
        jc.ensure_comfy_ready_or_prompt_cpu(a_fb)
    assert a_fb.fit == "blur"

    # 5. ProPainterOutpaint end-to-end with mock_comfy: runs ONLY on mismatched clip & hits cache on repeat
    clip_mismatch = str(tmp_path / "mismatched_160x260.mp4")
    clip_exact = str(tmp_path / "exact_160x300.mp4")
    _make_clip(clip_mismatch, "orange", frames=6, w=160, h=260, fps=24)
    _make_clip(clip_exact, "purple", frames=6, w=160, h=300, fps=24)

    comfy_in = tmp_path / "comfy_in_op"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work_op"
    mock_work.mkdir()
    seam_dummy = str(tmp_path / "seam_dummy.mp4")
    _make_clip(seam_dummy, "white", frames=6, w=160, h=300, fps=24)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--seam-video", seam_dummy,
            "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/ProPainterOutpaint", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        out_op1 = str(tmp_path / "out_op1.mp4")
        r_op1 = _run_cli([
            "join", "--input", clip_mismatch, clip_exact, "--out", out_op1,
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--lang", "en", "-y", "--log",
        ])
        assert r_op1.returncode == 0, r_op1.stderr + r_op1.stdout
        info_op1 = jc.ffprobe(out_op1)
        assert (info_op1["width"], info_op1["height"]) == (160, 300)
        # Only clip_mismatch ran ProPainterOutpaint; clip_exact skipped it (pad_gap == 0)
        assert len(os.listdir(mock_work)) == 1, f"mock_work={os.listdir(mock_work)}"
        assert len(glob.glob(str(tmp_path / ".join_clips_cache" / "outpaint_*.mp4"))) == 1

        out_op2 = str(tmp_path / "out_op2.mp4")
        r_op2 = _run_cli([
            "join", "--input", clip_mismatch, clip_exact, "--out", out_op2,
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--lang", "en", "-y",
        ])
        assert r_op2.returncode == 0, r_op2.stderr + r_op2.stdout
        assert "cache hit (outpaint):" in r_op2.stdout
        assert len(os.listdir(mock_work)) == 1
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_comfy_health_and_step_crash_diagnostics(tmp_path):
    """Detects live running process vs server crash vs node crash vs restarted/lost job, with exact step info."""
    import base64, hashlib, io, socket, struct, threading, time, urllib.request
    from contextlib import redirect_stdout
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    def _free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _wait_ready(port):
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=1)
                return
            except Exception:
                time.sleep(0.05)

    c_mis = str(tmp_path / "c_mis.mp4")
    c_ok = str(tmp_path / "c_ok.mp4")
    _make_clip(c_mis, "orange", frames=6, w=160, h=260, fps=24)
    _make_clip(c_ok, "purple", frames=6, w=160, h=300, fps=24)
    seam_dummy = str(tmp_path / "seam_dummy.mp4")
    _make_clip(seam_dummy, "white", frames=6, w=160, h=300, fps=24)

    fast_env = {"VIDEO_JOIN_COMFY_POLL": "0.1", "VIDEO_JOIN_COMFY_HEARTBEAT": "0.2"}

    # 1. Process actively running (--delay 0.7) -> live heartbeat confirms server/process running and finishes
    p1 = _free_port()
    comfy_in_1 = tmp_path / "ci1"
    comfy_in_1.mkdir()
    mw1 = tmp_path / "mw1"
    mw1.mkdir()
    proc1 = subprocess.Popen([
        sys.executable, os.path.join(REPO, "mock_comfy.py"), str(p1),
        "--input-dir", str(comfy_in_1), "--seam-video", seam_dummy, "--work-dir", str(mw1),
        "--delay", "0.7",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(p1)
        out_live = str(tmp_path / "out_live.mp4")
        r_live = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", out_live,
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p1}",
            "--comfy-input", str(comfy_in_1), "--no-cache", "--lang", "en", "-y",
        ], env_overrides=fast_env)
        assert r_live.returncode == 0, r_live.stderr + r_live.stdout
        assert "server OK (queue:" in r_live.stdout
        assert "process running (" in r_live.stdout
    finally:
        proc1.terminate()
        proc1.wait(timeout=5)

    # 2. Node crash inside ComfyUI (--fail-node ProPainterOutpaintOffload) -> pinpoints exact workflow step & node
    p2 = _free_port()
    comfy_in_2 = tmp_path / "ci2"
    comfy_in_2.mkdir()
    proc2 = subprocess.Popen([
        sys.executable, os.path.join(REPO, "mock_comfy.py"), str(p2),
        "--input-dir", str(comfy_in_2), "--seam-video", seam_dummy,
        "--fail-node", "ProPainterOutpaintOffload",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(p2)
        r_node_err = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", str(tmp_path / "out_node_err.mp4"),
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p2}",
            "--comfy-input", str(comfy_in_2), "--no-cache", "--lang", "en", "-y",
        ], env_overrides=fast_env)
        assert r_node_err.returncode != 0
        combined = r_node_err.stdout + r_node_err.stderr
        assert "step 2/3: node #2 (ProPainterOutpaintOffload)" in combined, combined
        assert "Simulated crash in ProPainterOutpaintOffload" in combined, combined
    finally:
        proc2.terminate()
        proc2.wait(timeout=5)

    # 3. ComfyUI server process crashes mid-execution (--crash-after 0.25)
    p3 = _free_port()
    comfy_in_3 = tmp_path / "ci3"
    comfy_in_3.mkdir()
    proc3 = subprocess.Popen([
        sys.executable, os.path.join(REPO, "mock_comfy.py"), str(p3),
        "--input-dir", str(comfy_in_3), "--seam-video", seam_dummy,
        "--crash-after", "0.25",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(p3)
        r_crash = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", str(tmp_path / "out_crash.mp4"),
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p3}",
            "--comfy-input", str(comfy_in_3), "--no-cache", "--lang", "en", "-y",
        ], env_overrides=fast_env)
        assert r_crash.returncode != 0
        combined_c = r_crash.stdout + r_crash.stderr
        assert "ComfyUI server crashed or stopped responding" in combined_c, combined_c
    finally:
        if proc3.poll() is None:
            proc3.terminate()
            proc3.wait(timeout=5)

    # 4. ComfyUI restarted / lost job (--drop-job) -> fails fast without hanging until 3600s timeout
    p4 = _free_port()
    comfy_in_4 = tmp_path / "ci4"
    comfy_in_4.mkdir()
    proc4 = subprocess.Popen([
        sys.executable, os.path.join(REPO, "mock_comfy.py"), str(p4),
        "--input-dir", str(comfy_in_4), "--seam-video", seam_dummy,
        "--drop-job",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(p4)
        r_drop = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", str(tmp_path / "out_drop.mp4"),
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p4}",
            "--comfy-input", str(comfy_in_4), "--no-cache", "--lang", "en", "-y",
        ], env_overrides=fast_env)
        assert r_drop.returncode != 0
        combined_d = r_drop.stdout + r_drop.stderr
        assert "restarted or dropped the job" in combined_d, combined_d
    finally:
        proc4.terminate()
        proc4.wait(timeout=5)

    # 5. Live WebSocket step tracking + server death mid-node #14 reports exact step & progress [7/20]
    def _ws_frame(text_str):
        data = text_str.encode("utf-8")
        if len(data) < 126:
            return bytes([0x81, len(data)]) + data
        return bytes([0x81, 126]) + struct.pack("!H", len(data)) + data

    ws_pid = "ws-crash-pid-1"
    ws_ready_ev = threading.Event()
    ws_srv_holder = {}

    class WsCrashHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(ln) if ln else b""
            body = json.dumps({"prompt_id": ws_pid, "number": 1, "node_errors": {}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            ws_ready_ev.set()
        def do_GET(self):
            if self.path.startswith("/ws"):
                ws_key = self.headers.get("Sec-WebSocket-Key", "")
                accept = base64.b64encode(
                    hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                ).decode("ascii")
                self.send_response(101, "Switching Protocols")
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", accept)
                self.end_headers()
                ws_ready_ev.wait(timeout=5)
                events = [
                    {"type": "execution_start", "data": {"prompt_id": ws_pid}},
                    {"type": "executing", "data": {"prompt_id": ws_pid, "node": "1"}},
                    {"type": "executing", "data": {"prompt_id": ws_pid, "node": "14"}},
                    {"type": "progress", "data": {"prompt_id": ws_pid, "node": "14", "value": 7, "max": 20}},
                ]
                for ev in events:
                    self.wfile.write(_ws_frame(json.dumps(ev)))
                    self.wfile.flush()
                    time.sleep(0.05)
                time.sleep(0.15)
                threading.Thread(target=ws_srv_holder["srv"].shutdown, daemon=True).start()
                return
            if self.path.startswith("/system_stats"):
                body = b'{"system": {"comfyui_version": "ws-test"}}'
            elif self.path.startswith("/queue"):
                body = json.dumps({"queue_running": [[1, ws_pid, {}]], "queue_pending": []}).encode("utf-8")
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    p5 = _free_port()
    srv5 = ThreadingHTTPServer(("127.0.0.1", p5), WsCrashHandler)
    ws_srv_holder["srv"] = srv5
    t5 = threading.Thread(target=srv5.serve_forever, daemon=True)
    t5.start()
    try:
        prompt_sample = {
            "1": {"class_type": "VHS_LoadVideo", "inputs": {}},
            "14": {"class_type": "ProPainterOutpaint", "inputs": {"image": ["1", 0]}},
            "25": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["14", 0]}},
        }
        jc.set_runtime_lang("en")
        buf_ws = io.StringIO()
        try:
            with redirect_stdout(buf_ws):
                try:
                    jc.comfy_submit_and_wait(
                        prompt_sample, f"http://127.0.0.1:{p5}",
                        timeout=10, label="outpaint",
                        poll_interval=0.1, progress_interval=0.2,
                    )
                    raise AssertionError("Expected ComfyUIError when WS/HTTP server crashed")
                except jc.ComfyUIError as err:
                    assert err.reason == "server_down", f"got {err.reason}: {err}"
                    assert "step 2/3: node #14 (ProPainterOutpaint) [7/20]" in str(err), str(err)
        finally:
            pass
    finally:
        srv5.shutdown()
        srv5.server_close()


def test_vhs_batch_manager_multi_prompt_tracking(tmp_path):
    """Verifies VHS_BatchManager multi-prompt_id tracking for any custom batched outpaint workflow."""
    import base64, hashlib, io, socket, struct, threading, time, urllib.request
    from contextlib import redirect_stdout
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    # 1. Construct a custom VHS_BatchManager workflow on top of fit_outpaint_api.json
    wf = json.load(open(os.path.join(REPO, "fit_outpaint_api.json"), encoding="utf-8"))
    assert "4" not in wf and wf["2"]["class_type"] == "ProPainterOutpaint"
    wf["4"] = {"class_type": "VHS_BatchManager", "inputs": {"frames_per_batch": 40, "context_options": 0}}
    wf["1"]["inputs"]["meta_batch"] = ["4", 0]
    wf["3"]["inputs"]["meta_batch"] = ["4", 0]
    batch_wf_path = str(tmp_path / "batch_outpaint_api.json")
    with open(batch_wf_path, "w", encoding="utf-8") as bf:
        json.dump(wf, bf, indent=2)

    def _free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _wait_ready(port):
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=1)
                return
            except Exception:
                time.sleep(0.05)

    c_mis = str(tmp_path / "b_mis.mp4")
    c_ok = str(tmp_path / "b_ok.mp4")
    _make_clip(c_mis, "orange", frames=6, w=160, h=260, fps=24)
    _make_clip(c_ok, "purple", frames=6, w=160, h=300, fps=24)
    seam_dummy = str(tmp_path / "b_seam.mp4")
    _make_clip(seam_dummy, "white", frames=6, w=160, h=300, fps=24)
    fast_env = {"VIDEO_JOIN_COMFY_POLL": "0.1", "VIDEO_JOIN_COMFY_HEARTBEAT": "0.2"}

    # 2. Multi-batch HTTP execution (3 sequential prompt_ids) -> waits for batch 3 final video
    p1 = _free_port()
    ci1 = tmp_path / "ci_b1"
    ci1.mkdir()
    mw1 = tmp_path / "mw_b1"
    mw1.mkdir()
    proc1 = subprocess.Popen([
        sys.executable, os.path.join(REPO, "mock_comfy.py"), str(p1),
        "--input-dir", str(ci1), "--seam-video", seam_dummy, "--work-dir", str(mw1),
        "--batch-chunks", "3", "--delay", "0.15",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(p1)
        out_b1 = str(tmp_path / "out_batch_ok.mp4")
        r_b1 = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", out_b1,
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--outpaint-workflow", batch_wf_path,
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p1}",
            "--comfy-input", str(ci1), "--no-cache", "--lang", "en", "-y",
        ], env_overrides=fast_env)
        assert r_b1.returncode == 0, r_b1.stderr + r_b1.stdout
        assert "batch 1 finished, continuing batch 2" in r_b1.stdout
        assert "batch 2 finished, continuing batch 3" in r_b1.stdout
        info_out = jc.ffprobe(out_b1)
        assert (info_out["width"], info_out["height"]) == (160, 300)
    finally:
        proc1.terminate()
        proc1.wait(timeout=5)

    # 3. Node failure on batch 2 pinpoints batch 2 + step 3/4: node #2 (ProPainterOutpaint)
    p2 = _free_port()
    ci2 = tmp_path / "ci_b2"
    ci2.mkdir()
    proc2 = subprocess.Popen([
        sys.executable, os.path.join(REPO, "mock_comfy.py"), str(p2),
        "--input-dir", str(ci2), "--seam-video", seam_dummy,
        "--batch-chunks", "3", "--delay", "0.1", "--fail-node", "ProPainterOutpaint", "--fail-batch", "2",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(p2)
        r_b2 = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", str(tmp_path / "out_b2_fail.mp4"),
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--outpaint-workflow", batch_wf_path,
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p2}",
            "--comfy-input", str(ci2), "--no-cache", "--lang", "en", "-y",
        ], env_overrides=fast_env)
        assert r_b2.returncode != 0
        comb2 = r_b2.stdout + r_b2.stderr
        assert "batch 2" in comb2, comb2
        assert "step 3/4: node #2 (ProPainterOutpaint)" in comb2, comb2
    finally:
        proc2.terminate()
        proc2.wait(timeout=5)

    # 4. WebSocket multi-batch handoff (pid_b1 -> pid_b2) returns pid_b2 final output
    def _ws_frame(text_str):
        data = text_str.encode("utf-8")
        if len(data) < 126:
            return bytes([0x81, len(data)]) + data
        return bytes([0x81, 126]) + struct.pack("!H", len(data)) + data

    pid_b1 = "ws-batch-1"
    pid_b2 = "ws-batch-2"
    ready_ev = threading.Event()
    hist_state = {}

    class WsBatchHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(ln) if ln else b""
            body = json.dumps({"prompt_id": pid_b1, "number": 1, "node_errors": {}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            ready_ev.set()
        def do_GET(self):
            if self.path.startswith("/ws"):
                ws_key = self.headers.get("Sec-WebSocket-Key", "")
                accept = base64.b64encode(
                    hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                ).decode("ascii")
                self.send_response(101, "Switching Protocols")
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", accept)
                self.end_headers()
                ready_ev.wait(timeout=5)
                # Batch 1 finishes with empty outputs
                for ev in (
                    {"type": "execution_start", "data": {"prompt_id": pid_b1}},
                    {"type": "executing", "data": {"prompt_id": pid_b1, "node": "2"}},
                    {"type": "executing", "data": {"prompt_id": pid_b1, "node": None}},
                ):
                    self.wfile.write(_ws_frame(json.dumps(ev)))
                    self.wfile.flush()
                    time.sleep(0.05)
                hist_state[pid_b1] = {"outputs": {"3": {"gifs": []}}}
                time.sleep(0.15)
                # Batch 2 runs and finishes with final file
                for ev in (
                    {"type": "execution_start", "data": {"prompt_id": pid_b2}},
                    {"type": "executing", "data": {"prompt_id": pid_b2, "node": "2"}},
                    {"type": "executing", "data": {"prompt_id": pid_b2, "node": None}},
                ):
                    self.wfile.write(_ws_frame(json.dumps(ev)))
                    self.wfile.flush()
                    time.sleep(0.05)
                hist_state[pid_b2] = {"outputs": {"3": {"gifs": [
                    {"filename": "final_batched.mp4", "subfolder": "", "type": "output"}
                ]}}}
                time.sleep(1.0)
                return
            if self.path.startswith("/history/"):
                req_pid = self.path.rsplit("/", 1)[-1]
                ent = hist_state.get(req_pid)
                body = json.dumps({req_pid: ent} if ent else {}).encode("utf-8")
            elif self.path.startswith("/history"):
                body = json.dumps(hist_state).encode("utf-8")
            elif self.path.startswith("/queue"):
                body = json.dumps({"queue_running": [[1, pid_b1, {}]] if pid_b1 not in hist_state else [[2, pid_b2, {}]], "queue_pending": []}).encode("utf-8")
            elif self.path.startswith("/system_stats"):
                body = b'{"system": {"comfyui_version": "ws-batch"}}'
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    p3 = _free_port()
    srv3 = ThreadingHTTPServer(("127.0.0.1", p3), WsBatchHandler)
    threading.Thread(target=srv3.serve_forever, daemon=True).start()
    try:
        wf_batch = json.load(open(batch_wf_path, encoding="utf-8"))
        jc.set_runtime_lang("en")
        buf = io.StringIO()
        with redirect_stdout(buf):
            oname, _sub, _tp = jc.comfy_submit_and_wait(
                wf_batch, f"http://127.0.0.1:{p3}", timeout=10,
                label="outpaint", poll_interval=0.1, progress_interval=0.2,
            )
        assert oname == "final_batched.mp4"
    finally:
        srv3.shutdown()
        srv3.server_close()


def test_offload_node_fixes_and_rife_cache_with_outpaint(tmp_path):
    """Tests propainter_offload_node.py fixes (chunk tail>=2, 5D cat masks, _unpark in _run_single),
    stock fallback when ProPainterOutpaintOffload is missing, and RIFE + Outpaint cache hits."""
    import contextlib, glob, importlib.util, io, socket, time, types, urllib.request
    from unittest import mock
    from contextlib import redirect_stdout

    # 1. Verify offload workflow JSON files
    api_wf = json.load(open(os.path.join(REPO, "propainter_outpaint_offload_api.json"), encoding="utf-8"))
    assert api_wf["2"]["class_type"] == "ProPainterOutpaintOffload"
    assert api_wf["2"]["inputs"]["offload_mode"] == "chunked+park"
    assert api_wf["2"]["inputs"]["chunk_size"] == 10
    assert api_wf["2"]["inputs"]["chunk_overlap"] == 2
    assert api_wf["2"]["inputs"]["subvideo_length"] == 10
    assert api_wf["2"]["inputs"]["neighbor_length"] == 6
    assert api_wf["2"]["inputs"]["flow_scale"] == 0.5
    assert api_wf["2"]["inputs"]["model_cache"] is True

    safe_wf = json.load(open(os.path.join(REPO, "propainter_outpaint_offload_safe.json"), encoding="utf-8"))
    op_nodes = [n for n in safe_wf.get("nodes", []) if n.get("type") == "ProPainterOutpaintOffload"]
    assert len(op_nodes) == 1
    assert "chunked+park" in op_nodes[0].get("widgets_values", [])

    # 2. Unit test propainter_offload_node.py chunked overlap, >=2-frame tail clamp, 5D mask shape, and _unpark_models
    class FakeArr:
        def __init__(self, shape, data=None):
            self.shape = tuple(shape)
            self._data = data
        def astype(self, _dt):
            return self
        def __mul__(self, other):
            return self
        def __add__(self, other):
            return self

    class FakeTensor:
        def __init__(self, shape, device="cpu"):
            self.shape = tuple(shape)
            self.device = device
        def __gt__(self, _val):
            return FakeTensor(self.shape, self.device)
        def to(self, *args, **kwargs):
            return FakeTensor(self.shape, self.device)
        def cpu(self):
            return FakeTensor(self.shape, "cpu")
        def float(self):
            return FakeTensor(self.shape, self.device)
        def half(self):
            return FakeTensor(self.shape, self.device)
        def unsqueeze(self, dim):
            s = list(self.shape)
            d = dim if dim >= 0 else len(s) + 1 + dim
            s.insert(d, 1)
            return FakeTensor(tuple(s), self.device)
        def reshape(self, *shape):
            return FakeTensor(shape, self.device)
        def __imul__(self, _other):
            return self
        def __setitem__(self, _key, _val):
            return None
        def __getitem__(self, key):
            if isinstance(key, tuple):
                new_shape = []
                for idx, sz in zip(key, self.shape):
                    if isinstance(idx, int):
                        continue
                    if isinstance(idx, slice):
                        start, stop, step = idx.indices(sz)
                        new_shape.append(max(0, len(range(start, stop, step))))
                    else:
                        new_shape.append(sz)
                if len(key) < len(self.shape):
                    new_shape.extend(self.shape[len(key):])
                return FakeTensor(tuple(new_shape), self.device)
            return self

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float
    fake_np.uint8 = int
    fake_np.clip = lambda a, lo, hi: a

    fake_torch = types.ModuleType("torch")
    fake_torch.uint8 = "uint8"
    fake_torch.device = lambda s: types.SimpleNamespace(type=str(s).split(":")[0])
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
    )
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.cat = lambda parts, dim=0: FakeTensor(
        tuple(
            sum(p.shape[dim] for p in parts) if i == dim else parts[0].shape[i]
            for i in range(len(parts[0].shape))
        )
    )
    fake_torch_nn = types.ModuleType("torch.nn")
    fake_torch_nn_F = types.ModuleType("torch.nn.functional")
    fake_torch_nn_F.interpolate = lambda x, size=None, mode=None, align_corners=False: FakeTensor(
        (x.shape[0], x.shape[1], size[0], size[1]), x.device
    )
    fake_torch_nn.functional = fake_torch_nn_F
    fake_torch.nn = fake_torch_nn

    with mock.patch.dict(sys.modules, {
        "numpy": fake_np,
        "torch": fake_torch,
        "torch.nn": fake_torch_nn,
        "torch.nn.functional": fake_torch_nn_F,
    }):
        spec = importlib.util.spec_from_file_location(
            "propainter_offload_node_test",
            os.path.join(REPO, "propainter_offload_node.py"),
        )
        pon = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pon)

        seen_chunks = []

        class FakePPInfer:
            class ProPainterConfig:
                def __init__(self, ref_s, neigh, sub, raft_i, fp16, length, dev, out_sz):
                    self.video_length = length
                    self.subvideo_length = sub
                    self.use_half = False
                    seen_chunks.append(length)
            @staticmethod
            def compute_flow(_m, frames, cfg):
                b, t, _, h, w = frames.shape
                return FakeTensor((b, max(1, t - 1), 2, h, w)), FakeTensor((b, max(1, t - 1), 2, h, w))
            @staticmethod
            def complete_flow(_m, flows, _fm, _sub):
                return flows
            @staticmethod
            def image_propagation(_m, frames, _md, _flows, _cfg):
                return frames, FakeTensor(frames.shape)
            @staticmethod
            def feature_propagation(_m, uf, _um, _md, _fl, orig, _cfg):
                return [FakeArr((64, 64, 3)) for _ in range(orig.shape[1])]

        class FakePPImg:
            @staticmethod
            def extrapolation(frames, _cfg):
                n = len(frames)
                return list(frames), [None] * n, [None] * n
            @staticmethod
            def prepare_frames_and_masks_for_outpaint(pf, _pfm, _pmd, dev):
                t = len(pf)
                return (
                    FakeTensor((1, t, 3, 64, 64), dev),
                    FakeTensor((1, t, 1, 64, 64), dev),
                    FakeTensor((1, t, 1, 64, 64), dev),
                    FakeTensor((1, t, 3, 64, 64), dev),
                )
            @staticmethod
            def handle_output(merged, flow_masks, masks_dilated):
                return merged, flow_masks, masks_dilated

        class FakeModel:
            def __init__(self):
                self.device = fake_torch.device("cpu")
            def to(self, dev):
                self.device = dev

        models = types.SimpleNamespace(
            raft_model=FakeModel(),
            flow_model=FakeModel(),
            inpaint_model=FakeModel(),
        )
        img_cfg = types.SimpleNamespace(outpaint_size=(64, 64))
        node = pon.ProPainterOutpaintOffload()

        # video_length=17, chunk_size=12, overlap=4 -> step=8:
        # chunks: [0..12] (12 frames), [8..17] (9 frames) or if video_length=9, chunk_size=12:
        # specifically test 1-frame tail trap: video_length=17, chunk_size=12, overlap=4 -> wait:
        # start=0 -> 0..12, start=8 -> 8..17. Try video_length=9, chunk_size=10? No, step=chunk_size-overlap:
        # video_length=9, chunk_size=8, overlap=0 -> step=8 -> start=8 has 1 frame left -> clamped to start=7 (2 frames)!
        seen_chunks.clear()
        frames_9 = [FakeArr((64, 64, 3)) for _ in range(9)]
        out_frames, out_masks = node._run_chunked(
            models, FakePPInfer, FakePPImg, frames_9, img_cfg,
            ref_stride=10, neighbor_length=10, subvideo_length=80, raft_iter=20,
            fp16="disable", device=fake_torch.device("cpu"),
            chunk_size=8, overlap=0, flow_scale=1.0, park=False,
        )
        assert all(c >= 2 for c in seen_chunks), f"1-frame tail crash regression: {seen_chunks}"
        assert seen_chunks == [8, 2], f"expected [8, 2], got {seen_chunks}"
        assert len(out_frames) == 9
        assert out_masks.shape == (1, 9, 1, 64, 64), f"expected 5D mask (1,9,1,64,64), got {out_masks.shape}"

        # Also test with overlap (chunk_size=8, overlap=3, video_length=12 -> [0..8], [5..12] -> total 12 frames, no duplicates)
        seen_chunks.clear()
        frames_12 = [FakeArr((64, 64, 3)) for _ in range(12)]
        out_f12, out_m12 = node._run_chunked(
            models, FakePPInfer, FakePPImg, frames_12, img_cfg,
            ref_stride=10, neighbor_length=10, subvideo_length=80, raft_iter=20,
            fp16="disable", device=fake_torch.device("cpu"),
            chunk_size=8, overlap=3, flow_scale=1.0, park=False,
        )
        assert len(out_f12) == 12
        assert out_m12.shape == (1, 12, 1, 64, 64), f"overlap duplication bug: {out_m12.shape}"

        # Verify _run_single calls _unpark_models when models were parked on CPU
        cuda_dev = fake_torch.device("cuda")
        node._run_single(
            models, FakePPInfer, FakePPImg, frames_9, img_cfg,
            ref_stride=10, neighbor_length=10, subvideo_length=80, raft_iter=20,
            fp16="disable", device=cuda_dev, flow_scale=1.0,
        )
        assert models.raft_model.device.type == "cuda"
        assert models.flow_model.device.type == "cuda"
        assert models.inpaint_model.device.type == "cuda"

    # 3. Stock fallback when mock_comfy runs with --no-offload-node
    def _free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    c_mis = str(tmp_path / "rc_mis.mp4")
    c_ok = str(tmp_path / "rc_ok.mp4")
    _make_clip(c_mis, "orange", frames=6, w=160, h=260, fps=24)
    _make_clip(c_ok, "purple", frames=6, w=160, h=300, fps=24)
    seam_dummy = str(tmp_path / "rc_seam.mp4")
    _make_clip(seam_dummy, "white", frames=6, w=160, h=300, fps=24)

    p_no_off = _free_port()
    ci_no_off = tmp_path / "ci_no_off"
    ci_no_off.mkdir()
    mw_no_off = tmp_path / "mw_no_off"
    mw_no_off.mkdir()
    proc_no_off = subprocess.Popen([
        sys.executable, os.path.join(REPO, "mock_comfy.py"), str(p_no_off),
        "--input-dir", str(ci_no_off), "--seam-video", seam_dummy,
        "--work-dir", str(mw_no_off), "--no-offload-node",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{p_no_off}/system_stats", timeout=1)
                break
            except Exception:
                time.sleep(0.05)
        jc.set_runtime_lang("en")
        buf = io.StringIO()
        with redirect_stdout(buf):
            node_name, _oi = jc.check_outpaint_node(f"http://127.0.0.1:{p_no_off}")
        assert node_name == "ProPainterOutpaint", node_name
        assert "ProPainterOutpaintOffload not installed" in buf.getvalue(), buf.getvalue()

        r_fb = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", str(tmp_path / "out_stock_fb.mp4"),
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p_no_off}",
            "--comfy-input", str(ci_no_off), "--no-cache", "--lang", "en", "-y",
        ])
        assert r_fb.returncode == 0, r_fb.stderr + r_fb.stdout
        assert "ProPainterOutpaintOffload not installed" in r_fb.stdout
    finally:
        proc_no_off.terminate()
        proc_no_off.wait(timeout=5)

    # 4. End-to-end RIFE + ProPainterOutpaintOffload cache verification:
    # Run 1 builds both outpaint_*.mp4 and fps_rife_*.mp4 caches; Run 2 hits BOTH!
    p_cache = _free_port()
    ci_cache = tmp_path / "ci_cache"
    ci_cache.mkdir()
    mw_cache = tmp_path / "mw_cache"
    mw_cache.mkdir()
    out_r1 = str(tmp_path / "out_rife_op_1.mp4")
    out_r2 = str(tmp_path / "out_rife_op_2.mp4")
    proc_c = subprocess.Popen([
        sys.executable, os.path.join(REPO, "mock_comfy.py"), str(p_cache),
        "--input-dir", str(ci_cache), "--seam-video", seam_dummy,
        "--work-dir", str(mw_cache),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{p_cache}/system_stats", timeout=1)
                break
            except Exception:
                time.sleep(0.05)

        r1 = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", out_r1,
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--fps", "48", "--interp", "rife",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p_cache}",
            "--comfy-input", str(ci_cache), "--lang", "en", "-y",
        ])
        assert r1.returncode == 0, r1.stderr + r1.stdout
        assert jc.ffprobe(out_r1)["fps"] == 48.0
        op_cached = glob.glob(str(tmp_path / ".join_clips_cache" / "outpaint_*.mp4"))
        rife_cached = glob.glob(str(tmp_path / ".join_clips_cache" / "fps_rife_*.mp4"))
        assert len(op_cached) == 1, f"expected 1 outpaint cache, got {op_cached}"
        assert len(rife_cached) == 2, f"expected 2 rife fps caches, got {rife_cached}"
        work_count_after_run1 = len(os.listdir(mw_cache))
        assert work_count_after_run1 > 0

        r2 = _run_cli([
            "join", "--input", c_mis, c_ok, "--out", out_r2,
            "--width", "160", "--height", "300", "--fit", "outpaint",
            "--fps", "48", "--interp", "rife",
            "--mode", "cut", "--comfy-url", f"http://127.0.0.1:{p_cache}",
            "--comfy-input", str(ci_cache), "--lang", "en", "-y",
        ])
        assert r2.returncode == 0, r2.stderr + r2.stdout
        assert "cache hit (outpaint):" in r2.stdout, r2.stdout
        assert r2.stdout.count("cache hit (rife fps):") == 2, r2.stdout
        assert len(os.listdir(mw_cache)) == work_count_after_run1
    finally:
        proc_c.terminate()
        proc_c.wait(timeout=5)


def test_deform_conv2d_cpu_fallback_and_legacy_layout(tmp_path):
    """Verifies automatic CPU fallback when torchvision::deform_conv2d lacks CUDA kernel,
    plus clean active root vs legacy/ directory layout."""
    import contextlib, importlib.util, io, types
    from contextlib import redirect_stdout
    from unittest import mock

    class CudaAwareTensor:
        def __init__(self, shape, device="cuda", dtype="float16"):
            self.shape = tuple(shape)
            self.device = types.SimpleNamespace(type=device)
            self.dtype = dtype
        def detach(self):
            return self
        def to(self, device=None, dtype=None):
            d = device.type if hasattr(device, "type") else (device or self.device.type)
            dt = dtype or self.dtype
            return CudaAwareTensor(self.shape, device=d, dtype=dt)

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float
    fake_np.uint8 = int
    fake_np.clip = lambda a, lo, hi: a

    fake_torch = types.ModuleType("torch")
    fake_torch.uint8 = "uint8"
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.device = lambda s: types.SimpleNamespace(type=str(s).split(":")[0])
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
    )
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch_nn = types.ModuleType("torch.nn")
    fake_torch_nn_F = types.ModuleType("torch.nn.functional")
    fake_torch_nn.functional = fake_torch_nn_F
    fake_torch.nn = fake_torch_nn

    calls = []

    def fake_orig_deform_conv2d(inp, offset, weight, bias=None, stride=(1, 1), padding=(0, 0), dilation=(1, 1), mask=None):
        calls.append((inp.device.type, inp.dtype))
        if inp.device.type != "cpu":
            raise NotImplementedError(
                "Could not run 'torchvision::deform_conv2d' with arguments from the 'CUDA' backend."
            )
        if inp.dtype != "float32":
            raise RuntimeError("CPU kernel expects float32")
        return CudaAwareTensor(inp.shape, device="cpu", dtype=inp.dtype)

    fake_tv = types.ModuleType("torchvision")
    fake_tv_ops = types.ModuleType("torchvision.ops")
    fake_tv_dc = types.ModuleType("torchvision.ops.deform_conv")
    fake_tv_ops.deform_conv2d = fake_orig_deform_conv2d
    fake_tv_dc.deform_conv2d = fake_orig_deform_conv2d
    fake_tv.ops = fake_tv_ops

    # Simulate a propainter module already imported BEFORE propainter_offload_node.py
    fake_pp_mod = types.ModuleType("ComfyUI_ProPainter_Nodes.model.propainter")
    fake_pp_mod.deform_conv2d = fake_orig_deform_conv2d

    with mock.patch.dict(sys.modules, {
        "numpy": fake_np,
        "torch": fake_torch,
        "torch.nn": fake_torch_nn,
        "torch.nn.functional": fake_torch_nn_F,
        "torchvision": fake_tv,
        "torchvision.ops": fake_tv_ops,
        "torchvision.ops.deform_conv": fake_tv_dc,
        "ComfyUI_ProPainter_Nodes.model.propainter": fake_pp_mod,
    }):
        spec = importlib.util.spec_from_file_location(
            "propainter_offload_node_dc_test",
            os.path.join(REPO, "propainter_offload_node.py"),
        )
        pon = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pon)

        assert fake_tv_ops.deform_conv2d is not fake_orig_deform_conv2d
        assert fake_tv_dc.deform_conv2d is fake_tv_ops.deform_conv2d
        assert fake_pp_mod.deform_conv2d is fake_tv_ops.deform_conv2d

        buf = io.StringIO()
        with redirect_stdout(buf):
            out1 = fake_pp_mod.deform_conv2d(
                CudaAwareTensor((1, 8, 16, 16), "cuda", "float16"),
                CudaAwareTensor((1, 18, 16, 16), "cuda", "float16"),
                CudaAwareTensor((8, 8, 3, 3), "cuda", "float16"),
                bias=CudaAwareTensor((8,), "cuda", "float16"),
                mask=CudaAwareTensor((1, 9, 16, 16), "cuda", "float16"),
            )
            out2 = fake_tv_ops.deform_conv2d(
                CudaAwareTensor((1, 8, 16, 16), "cuda", "float16"),
                CudaAwareTensor((1, 18, 16, 16), "cuda", "float16"),
                CudaAwareTensor((8, 8, 3, 3), "cuda", "float16"),
            )
        assert out1.device.type == "cuda" and out1.dtype == "float16"
        assert out2.device.type == "cuda" and out2.dtype == "float16"
        # Call 1 tried cuda -> caught NotImplementedError -> ran cpu/float32; Call 2 went straight to cpu/float32
        assert calls == [("cuda", "float16"), ("cpu", "float32"), ("cpu", "float32")], calls
        assert buf.getvalue().count("CPU-fallback") == 1, buf.getvalue()

    # Verify legacy/ layout vs active root files
    legacy_dir = os.path.join(REPO, "legacy")
    assert os.path.isdir(legacy_dir)
    for leg in ("video_join_v2.json", "graph_diagram.png", "build_workflow.py", "test_join_clips.py", "README_chain.md"):
        assert os.path.exists(os.path.join(legacy_dir, leg)), f"missing in legacy/: {leg}"
        assert not os.path.exists(os.path.join(REPO, leg)), f"should be moved to legacy/: {leg}"
    for active in (
        "join_clips.py", "seam_presets.py", "propainter_offload_node.py",
        "propainter_outpaint_offload_api.json", "propainter_outpaint_offload_safe.json",
        "fit_outpaint_api.json", "film_fps_api.json", "rife_fps_api.json",
        "video_join_v3_api.json", "video_join_v3_film_api.json",
        "video_join_v4_api.json", "video_join_v4_rife_api.json",
    ):
        assert os.path.exists(os.path.join(REPO, active)), f"missing active file: {active}"


def test_offload_stage_parking_and_adaptive_oom_shrink(tmp_path):
    """Verifies stage-by-stage model parking (only 1 model on CUDA at a time)
    and mid-run adaptive chunk_size shrinking on CUDA OOM without losing prior frames."""
    import contextlib, importlib.util, types
    from unittest import mock

    class FakeArr:
        def __init__(self, shape):
            self.shape = tuple(shape)
        def astype(self, _dt):
            return self
        def __mul__(self, _o):
            return self
        def __add__(self, _o):
            return self

    class FakeTensor:
        def __init__(self, shape, device="cpu"):
            self.shape = tuple(shape)
            self.device = device
        def __gt__(self, _v):
            return FakeTensor(self.shape, self.device)
        def to(self, *a, **kw):
            return FakeTensor(self.shape, self.device)
        def cpu(self):
            return FakeTensor(self.shape, "cpu")
        def float(self):
            return FakeTensor(self.shape, self.device)
        def half(self):
            return FakeTensor(self.shape, self.device)
        def unsqueeze(self, dim):
            s = list(self.shape)
            s.insert(dim if dim >= 0 else len(s) + 1 + dim, 1)
            return FakeTensor(tuple(s), self.device)
        def reshape(self, *shape):
            return FakeTensor(shape, self.device)
        def __imul__(self, _other):
            return self
        def __setitem__(self, _key, _val):
            return None
        def __getitem__(self, key):
            if isinstance(key, tuple):
                new_shape = []
                for idx, sz in zip(key, self.shape):
                    if isinstance(idx, int):
                        continue
                    if isinstance(idx, slice):
                        st, sp, step = idx.indices(sz)
                        new_shape.append(max(0, len(range(st, sp, step))))
                    else:
                        new_shape.append(sz)
                if len(key) < len(self.shape):
                    new_shape.extend(self.shape[len(key):])
                return FakeTensor(tuple(new_shape), self.device)
            return self

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float
    fake_np.uint8 = int
    fake_np.clip = lambda a, lo, hi: a

    class FakeOOM(RuntimeError):
        pass

    fake_torch = types.ModuleType("torch")
    fake_torch.uint8 = "uint8"
    fake_torch.device = lambda s: types.SimpleNamespace(type=str(s).split(":")[0])
    fake_torch.cuda = types.SimpleNamespace(
        OutOfMemoryError=FakeOOM,
        is_available=lambda: True,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
    )
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.cat = lambda parts, dim=0: FakeTensor(
        tuple(
            sum(p.shape[dim] for p in parts) if i == dim else parts[0].shape[i]
            for i in range(len(parts[0].shape))
        )
    )
    fake_torch_nn = types.ModuleType("torch.nn")
    fake_torch_nn_F = types.ModuleType("torch.nn.functional")
    fake_torch_nn_F.interpolate = lambda x, size=None, mode=None, align_corners=False: FakeTensor(
        (x.shape[0], x.shape[1], size[0], size[1]), x.device
    )
    fake_torch_nn.functional = fake_torch_nn_F
    fake_torch.nn = fake_torch_nn

    class FakeModel:
        def __init__(self):
            self.device = fake_torch.device("cpu")
        def to(self, dev):
            self.device = dev

    models = types.SimpleNamespace(
        raft_model=FakeModel(),
        flow_model=FakeModel(),
        inpaint_model=FakeModel(),
    )

    stage_active = []
    oom_triggered = {"done": False}

    class FakePPInfer:
        class ProPainterConfig:
            def __init__(self, ref_s, neigh, sub, raft_i, fp16, length, dev, out_sz):
                self.video_length = length
                self.subvideo_length = sub
                self.use_half = False
        @staticmethod
        def compute_flow(_m, frames, cfg):
            stage_active.append((
                "compute_flow",
                models.raft_model.device.type,
                models.flow_model.device.type,
                models.inpaint_model.device.type,
            ))
            b, t, _, h, w = frames.shape
            return FakeTensor((b, max(1, t - 1), 2, h, w)), FakeTensor((b, max(1, t - 1), 2, h, w))
        @staticmethod
        def complete_flow(_m, flows, _fm, _sub):
            stage_active.append((
                "complete_flow",
                models.raft_model.device.type,
                models.flow_model.device.type,
                models.inpaint_model.device.type,
            ))
            return flows
        @staticmethod
        def image_propagation(_m, frames, _md, _flows, _cfg):
            stage_active.append((
                "image_propagation",
                models.raft_model.device.type,
                models.flow_model.device.type,
                models.inpaint_model.device.type,
            ))
            return frames, FakeTensor(frames.shape)
        @staticmethod
        def feature_propagation(_m, uf, _um, _md, _fl, orig, cfg):
            stage_active.append((
                "feature_propagation",
                models.raft_model.device.type,
                models.flow_model.device.type,
                models.inpaint_model.device.type,
            ))
            # Trigger OOM on chunk 2 (when length > 5 and already past first chunk)
            if not oom_triggered["done"] and len(stage_active) > 4 and cfg.video_length > 5:
                oom_triggered["done"] = True
                raise FakeOOM("CUDA out of memory. Tried to allocate 629.54 MiB")
            return [FakeArr((64, 64, 3)) for _ in range(orig.shape[1])]

    class FakePPImg:
        @staticmethod
        def extrapolation(frames, _cfg):
            n = len(frames)
            return list(frames), [None] * n, [None] * n
        @staticmethod
        def prepare_frames_and_masks_for_outpaint(pf, _pfm, _pmd, dev):
            t = len(pf)
            return (
                FakeTensor((1, t, 3, 64, 64), dev),
                FakeTensor((1, t, 1, 64, 64), dev),
                FakeTensor((1, t, 1, 64, 64), dev),
                FakeTensor((1, t, 3, 64, 64), dev),
            )
        @staticmethod
        def handle_output(merged, flow_masks, masks_dilated):
            return merged, flow_masks, masks_dilated

    with mock.patch.dict(sys.modules, {
        "numpy": fake_np,
        "torch": fake_torch,
        "torch.nn": fake_torch_nn,
        "torch.nn.functional": fake_torch_nn_F,
    }):
        spec = importlib.util.spec_from_file_location(
            "propainter_offload_node_oom_test",
            os.path.join(REPO, "propainter_offload_node.py"),
        )
        pon = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pon)
        node = pon.ProPainterOutpaintOffload()
        img_cfg = types.SimpleNamespace(outpaint_size=(64, 64))
        frames_15 = [FakeArr((64, 64, 3)) for _ in range(15)]

        out_f, out_m = node._run_chunked(
            models, FakePPInfer, FakePPImg, frames_15, img_cfg,
            ref_stride=10, neighbor_length=6, subvideo_length=10, raft_iter=20,
            fp16="disable", device=fake_torch.device("cuda"),
            chunk_size=10, overlap=2, flow_scale=0.5, park=True,
        )
        assert oom_triggered["done"] is True
        assert len(out_f) == 15
        assert out_m.shape == (1, 15, 1, 64, 64)
        # Only 1 model was on CUDA in each stage!
        assert stage_active[0] == ("compute_flow", "cuda", "cpu", "cpu")
        assert stage_active[1] == ("complete_flow", "cpu", "cuda", "cpu")
        assert stage_active[2] == ("image_propagation", "cpu", "cpu", "cuda")
        assert stage_active[3] == ("feature_propagation", "cpu", "cpu", "cuda")
        # After chunk completion, all models parked on CPU
        assert (models.raft_model.device.type, models.flow_model.device.type, models.inpaint_model.device.type) == ("cpu", "cpu", "cpu")


def test_offload_progressbar_and_comfy_eta_display(tmp_path):
    """Verifies ProPainterOutpaintOffload emits comfy.utils.ProgressBar updates
    and comfy_submit_and_wait displays [val/max], %, elapsed/~est_total, left ~eta."""
    import base64, contextlib, hashlib, importlib.util, io, socket, struct, threading, time, types
    from contextlib import redirect_stdout
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from unittest import mock

    # 1. Verify _ProgressHelper + _run_chunked emits monotonic comfy.utils.ProgressBar steps
    class FakeArr:
        def __init__(self, shape):
            self.shape = tuple(shape)
        def astype(self, _dt):
            return self
        def __mul__(self, _o):
            return self
        def __add__(self, _o):
            return self

    class FakeTensor:
        def __init__(self, shape, device="cpu"):
            self.shape = tuple(shape)
            self.device = device
        def __gt__(self, _v):
            return FakeTensor(self.shape, self.device)
        def to(self, *a, **kw):
            return FakeTensor(self.shape, self.device)
        def cpu(self):
            return FakeTensor(self.shape, "cpu")
        def float(self):
            return FakeTensor(self.shape, self.device)
        def half(self):
            return FakeTensor(self.shape, self.device)
        def unsqueeze(self, dim):
            s = list(self.shape)
            s.insert(dim if dim >= 0 else len(s) + 1 + dim, 1)
            return FakeTensor(tuple(s), self.device)
        def reshape(self, *shape):
            return FakeTensor(shape, self.device)
        def __imul__(self, _other):
            return self
        def __setitem__(self, _key, _val):
            return None
        def __getitem__(self, key):
            if isinstance(key, tuple):
                new_shape = []
                for idx, sz in zip(key, self.shape):
                    if isinstance(idx, int):
                        continue
                    if isinstance(idx, slice):
                        st, sp, step = idx.indices(sz)
                        new_shape.append(max(0, len(range(st, sp, step))))
                    else:
                        new_shape.append(sz)
                if len(key) < len(self.shape):
                    new_shape.extend(self.shape[len(key):])
                return FakeTensor(tuple(new_shape), self.device)
            return self

    pbar_events = []

    class FakeProgressBar:
        def __init__(self, total):
            self.total = total
        def update_absolute(self, value, total=None):
            pbar_events.append((value, total if total is not None else self.total))

    fake_comfy = types.ModuleType("comfy")
    fake_comfy_utils = types.ModuleType("comfy.utils")
    fake_comfy_utils.ProgressBar = FakeProgressBar
    fake_comfy.utils = fake_comfy_utils

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float
    fake_np.uint8 = int
    fake_np.clip = lambda a, lo, hi: a

    fake_torch = types.ModuleType("torch")
    fake_torch.uint8 = "uint8"
    fake_torch.device = lambda s: types.SimpleNamespace(type=str(s).split(":")[0])
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False, empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0,
    )
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.cat = lambda parts, dim=0: FakeTensor(
        tuple(
            sum(p.shape[dim] for p in parts) if i == dim else parts[0].shape[i]
            for i in range(len(parts[0].shape))
        )
    )
    fake_torch_nn = types.ModuleType("torch.nn")
    fake_torch_nn_F = types.ModuleType("torch.nn.functional")
    fake_torch_nn_F.interpolate = lambda x, size=None, mode=None, align_corners=False: FakeTensor(
        (x.shape[0], x.shape[1], size[0], size[1]), x.device
    )
    fake_torch_nn.functional = fake_torch_nn_F
    fake_torch.nn = fake_torch_nn

    class FakeModel:
        def __init__(self):
            self.device = fake_torch.device("cpu")
        def to(self, dev):
            self.device = dev

    models = types.SimpleNamespace(raft_model=FakeModel(), flow_model=FakeModel(), inpaint_model=FakeModel())

    class FakePPInfer:
        class ProPainterConfig:
            def __init__(self, ref_s, neigh, sub, raft_i, fp16, length, dev, out_sz):
                self.video_length = length
                self.subvideo_length = sub
                self.use_half = False
        @staticmethod
        def compute_flow(_m, frames, _c):
            b, t, _, h, w = frames.shape
            return FakeTensor((b, max(1, t - 1), 2, h, w)), FakeTensor((b, max(1, t - 1), 2, h, w))
        @staticmethod
        def complete_flow(_m, flows, _fm, _sub):
            return flows
        @staticmethod
        def image_propagation(_m, frames, _md, _fl, _c):
            return frames, FakeTensor(frames.shape)
        @staticmethod
        def feature_propagation(_m, uf, _um, _md, _fl, orig, _c):
            return [FakeArr((64, 64, 3)) for _ in range(orig.shape[1])]

    class FakePPImg:
        @staticmethod
        def extrapolation(frames, _cfg):
            n = len(frames)
            return list(frames), [None] * n, [None] * n
        @staticmethod
        def prepare_frames_and_masks_for_outpaint(pf, _pfm, _pmd, dev):
            t = len(pf)
            return (
                FakeTensor((1, t, 3, 64, 64), dev),
                FakeTensor((1, t, 1, 64, 64), dev),
                FakeTensor((1, t, 1, 64, 64), dev),
                FakeTensor((1, t, 3, 64, 64), dev),
            )
        @staticmethod
        def handle_output(merged, flow_masks, masks_dilated):
            return merged, flow_masks, masks_dilated

    with mock.patch.dict(sys.modules, {
        "numpy": fake_np, "torch": fake_torch,
        "torch.nn": fake_torch_nn, "torch.nn.functional": fake_torch_nn_F,
        "comfy": fake_comfy, "comfy.utils": fake_comfy_utils,
    }):
        spec = importlib.util.spec_from_file_location(
            "propainter_offload_node_pb_test",
            os.path.join(REPO, "propainter_offload_node.py"),
        )
        pon = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pon)
        node = pon.ProPainterOutpaintOffload()
        img_cfg = types.SimpleNamespace(outpaint_size=(64, 64))
        frames_18 = [FakeArr((64, 64, 3)) for _ in range(18)]
        node._run_chunked(
            models, FakePPInfer, FakePPImg, frames_18, img_cfg,
            ref_stride=10, neighbor_length=6, subvideo_length=10, raft_iter=20,
            fp16="disable", device=fake_torch.device("cpu"),
            chunk_size=10, overlap=2, flow_scale=0.5, park=False,
        )
        assert len(pbar_events) >= 4
        vals = [v for v, _ in pbar_events]
        assert vals == sorted(vals) and vals[-1] == 18
        assert all(mx == 18 for _, mx in pbar_events)

    # 2. Verify comfy_submit_and_wait displays ETA (~est_total and left ~eta) when progress arrives
    def _ws_frame(text_str):
        data = text_str.encode("utf-8")
        return (bytes([0x81, len(data)]) + data) if len(data) < 126 else (bytes([0x81, 126]) + struct.pack("!H", len(data)) + data)

    pid_eta = "eta-pid-1"
    ready_ev = threading.Event()
    hist_eta = {}

    class EtaWsHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(ln) if ln else b""
            body = json.dumps({"prompt_id": pid_eta, "number": 1, "node_errors": {}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            ready_ev.set()
        def do_GET(self):
            if self.path.startswith("/ws"):
                ws_key = self.headers.get("Sec-WebSocket-Key", "")
                accept = base64.b64encode(
                    hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                ).decode("ascii")
                self.send_response(101, "Switching Protocols")
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", accept)
                self.end_headers()
                ready_ev.wait(timeout=5)
                self.wfile.write(_ws_frame(json.dumps({"type": "executing", "data": {"prompt_id": pid_eta, "node": "2"}})))
                self.wfile.flush()
                time.sleep(0.25)
                self.wfile.write(_ws_frame(json.dumps({"type": "progress", "data": {"prompt_id": pid_eta, "node": "2", "value": 5, "max": 20}})))
                self.wfile.flush()
                time.sleep(0.45)
                hist_eta[pid_eta] = {"outputs": {"3": {"gifs": [{"filename": "eta_ok.mp4", "subfolder": "", "type": "output"}]}}}
                return
            if self.path.startswith("/history/"):
                body = json.dumps({pid_eta: hist_eta[pid_eta]} if pid_eta in hist_eta else {}).encode("utf-8")
            elif self.path.startswith("/queue"):
                body = json.dumps({"queue_running": [[1, pid_eta, {}]], "queue_pending": []}).encode("utf-8")
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = ThreadingHTTPServer(("127.0.0.1", port), EtaWsHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        wf = json.load(open(os.path.join(REPO, "propainter_outpaint_offload_api.json"), encoding="utf-8"))
        jc.set_runtime_lang("en")
        buf = io.StringIO()
        with redirect_stdout(buf):
            oname, _, _ = jc.comfy_submit_and_wait(
                wf, f"http://127.0.0.1:{port}", timeout=3600, label="outpaint",
                poll_interval=0.1, progress_interval=0.2,
            )
        assert oname == "eta_ok.mp4"
        out_s = buf.getvalue()
        assert "/ max 3600s" in out_s, out_s
        assert "[5/20], 25%," in out_s, out_s
        assert "s/~" in out_s and "left ~" in out_s, out_s
    finally:
        srv.shutdown()
        srv.server_close()


def test_stretch_fit_and_max_stretch(tmp_path):
    """Covers --fit stretch, stretch_pct stats, interactive default for small jitter (720x1310->720x1280), and --max-stretch fallback."""
    import io, unittest.mock as mock
    from contextlib import redirect_stdout

    st_small = jc._clip_fit_stats(720, 1310, 720, 1280)
    assert 2.0 < st_small["stretch_pct"] < 3.0
    assert jc.resolve_clip_fit("stretch", st_small, max_stretch=5.0) == "stretch"

    st_big = jc._clip_fit_stats(320, 180, 180, 320)
    assert st_big["stretch_pct"] > 50.0
    assert jc.resolve_clip_fit("stretch", st_big, max_stretch=5.0) in ("crop", "blur")

    # Interactive dialog picks 7) stretch by default [Enter] when aspect drift <= 5%
    infos_gigachat = [
        {"width": 720, "height": 1280, "fps": 24.0},
        {"width": 720, "height": 1310, "fps": 24.0},
    ]
    a_def = argparse.Namespace(
        width=None, height=None, fps=None, fps_pick="first",
        fit="pad", crop_anchor="center", upscale="cpu", outpaint_workflow=None,
        upscale_workflow=None, interp="dup", fps_workflow=None, mode="auto",
        interactive=False, overwrite=False,
        _fps_pick_explicit=False, _fit_explicit=False,
        _crop_anchor_explicit=False, _interp_explicit=False, _upscale_explicit=False,
    )
    ans = iter(["1", ""])  # pick 720x1280 + Enter (default=stretch)
    buf = io.StringIO()
    with redirect_stdout(buf), mock.patch("builtins.input", side_effect=lambda _="": next(ans)):
        w, h, _fps = jc.prompt_target_format(infos_gigachat, a_def, REPO, lang="en")
    out_txt = buf.getvalue()
    assert (w, h) == (720, 1280)
    assert "7) stretch" in out_txt
    assert a_def.fit == "stretch"

    # Pixel verification: stacked 160x300 (top red, bottom blue) stretched to 160x284 keeps both colors without bars
    stacked = str(tmp_path / "stacked_160x300.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=red:s=160x150:r=24:d=0.25",
        "-f", "lavfi", "-i", "color=c=blue:s=160x150:r=24:d=0.25",
        "-filter_complex", "[0:v][1:v]vstack=inputs=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", stacked,
    ], check=True)
    ref = str(tmp_path / "ref_160x284.mp4")
    _make_clip(ref, "green", frames=6, w=160, h=284, fps=24)

    out_stretch = str(tmp_path / "out_stretch.mp4")
    r = _run_cli([
        "join", "--input", ref, stacked, "--out", out_stretch,
        "--mode", "cut", "--width", "160", "--height", "284", "--fit", "stretch",
        "--log", "--lang", "en", "-y",
    ])
    assert r.returncode == 0, r.stderr + r.stdout
    info_s = jc.ffprobe(out_stretch)
    assert (info_s["width"], info_s["height"]) == (160, 284)
    # Inspect frame from second clip (frame index >= 6)
    frm_raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", out_stretch,
        "-vf", "select=eq(n\\,7)", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    top_px = (frm_raw[(10 * 160 + 80) * 3], frm_raw[(10 * 160 + 80) * 3 + 1], frm_raw[(10 * 160 + 80) * 3 + 2])
    bot_px = (frm_raw[(270 * 160 + 80) * 3], frm_raw[(270 * 160 + 80) * 3 + 1], frm_raw[(270 * 160 + 80) * 3 + 2])
    assert top_px[0] > 180 and top_px[2] < 60, f"expected red top, got {top_px}"
    assert bot_px[2] > 180 and bot_px[0] < 60, f"expected blue bottom, got {bot_px}"

    # --max-stretch 1.0 triggers fallback from stretch (~5.6% for 160x300->160x284) to crop
    out_maxs = str(tmp_path / "out_maxstretch.mp4")
    rm = _run_cli([
        "join", "--input", ref, stacked, "--out", out_maxs,
        "--mode", "cut", "--width", "160", "--height", "284", "--fit", "stretch",
        "--max-stretch", "1.0", "--log", "--lang", "en", "-y",
    ])
    assert rm.returncode == 0, rm.stderr + rm.stdout
    assert "exceeds --max-stretch" in rm.stdout
    repm = json.load(open(str(tmp_path / "out_maxstretch.report.json"), encoding="utf-8"))
    assert repm["clips"][1]["fit"] == "crop"


def test_seedvr2_offload_node_and_workflows():
    """Validates SeedVR2/RCAS workflow JSONs and tests SeedVR2VideoUpscalerOffload chunking, overlap blend, ProgressBar & OOM shrink."""
    import importlib, types, unittest.mock as mock

    for wf_name in ("seedvr2_upscale_offload_api.json", "seedvr2_upscale_offload_safe.json"):
        wf_path = os.path.join(REPO, wf_name)
        assert os.path.isfile(wf_path), wf_name
        data = json.load(open(wf_path, encoding="utf-8"))
        assert isinstance(data, dict)

    # Pure-Python minimal numpy/torch/comfy stubs to exercise chunking, OOM retry, ProgressBar & RCAS logic
    class FakeArray:
        def __init__(self, shape, fill=0.0, dtype="float32"):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.fill = fill

        def astype(self, dt):
            return FakeArray(self.shape, self.fill, str(dt))

        def __getitem__(self, idx):
            if isinstance(idx, int):
                return FakeArray(self.shape[1:], self.fill, self.dtype)
            return self

        def __mul__(self, other):
            return FakeArray(self.shape, self.fill, self.dtype)

        def __rmul__(self, other):
            return self.__mul__(other)

        def __add__(self, other):
            return FakeArray(self.shape, self.fill, self.dtype)

    class FakeTensor:
        def __init__(self, shape, dtype="float32", device="cpu"):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = device

        def __getitem__(self, idx):
            if isinstance(idx, slice):
                start, stop, step = idx.indices(self.shape[0])
                n = max(0, (stop - start + (step - 1)) // step)
                return FakeTensor((n,) + self.shape[1:], self.dtype, self.device)
            if isinstance(idx, int):
                return FakeTensor(self.shape[1:], self.dtype, self.device)
            return self

        def permute(self, *dims):
            return FakeTensor(tuple(self.shape[d] for d in dims), self.dtype, self.device)

        def float(self):
            return FakeTensor(self.shape, "float32", self.device)

        def cpu(self):
            return FakeTensor(self.shape, self.dtype, "cpu")

        def detach(self):
            return self

        def to(self, device=None, dtype=None):
            return FakeTensor(self.shape, dtype or self.dtype, device or self.device)

        def numpy(self):
            return FakeArray(self.shape, dtype=self.dtype)

        def copy_(self, _src):
            return self

        def __mul__(self, other):
            return FakeTensor(self.shape, self.dtype, self.device)

        def __rmul__(self, other):
            return self.__mul__(other)

        def __add__(self, other):
            return FakeTensor(self.shape, self.dtype, self.device)

        def __radd__(self, other):
            return self.__add__(other)

        def __truediv__(self, other):
            return FakeTensor(self.shape, self.dtype, self.device)

        def __neg__(self):
            return self

        def __rsub__(self, other):
            return FakeTensor(self.shape, self.dtype, self.device)

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"
    fake_np.uint8 = "uint8"
    fake_np.clip = lambda a, _lo, _hi: a

    class _NoGrad:
        def __enter__(self): return None
        def __exit__(self, *a): return False

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.uint8 = "uint8"
    fake_torch.device = lambda d: types.SimpleNamespace(type=str(d))
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None, OutOfMemoryError=RuntimeError)
    fake_torch.no_grad = lambda: _NoGrad()
    fake_torch.empty = lambda shape, dtype="float32": FakeTensor(shape, dtype)
    fake_torch.from_numpy = lambda arr: FakeTensor(arr.shape, arr.dtype)
    fake_torch.clamp = lambda t, min=None, max=None: t
    fake_torch.minimum = lambda a, b: a
    fake_torch.maximum = lambda a, b: a
    fake_torch.cat = lambda seq, dim=0: FakeTensor((sum(x.shape[0] for x in seq),) + seq[0].shape[1:])

    fake_F = types.ModuleType("torch.nn.functional")
    fake_F.pad = lambda x, pad, mode="replicate": FakeTensor((x.shape[0], x.shape[1], x.shape[2] + 2, x.shape[3] + 2))
    fake_F.interpolate = lambda x, size=None, **kw: FakeTensor((x.shape[0], x.shape[1], size[0], size[1]))
    fake_nn = types.ModuleType("torch.nn")
    fake_nn.functional = fake_F
    fake_torch.nn = fake_nn

    pbar_updates = []
    class FakePbar:
        def __init__(self, total): self.total = total
        def update_absolute(self, val, total): pbar_updates.append((val, total))

    fake_comfy_utils = types.ModuleType("comfy.utils")
    fake_comfy_utils.ProgressBar = FakePbar
    fake_comfy_mm = types.ModuleType("comfy.model_management")
    fake_comfy_mm.soft_empty_cache = lambda: None
    fake_comfy_mm.unload_all_models = lambda: None
    fake_comfy_mm.get_torch_device = lambda: types.SimpleNamespace(type="cpu")
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.utils = fake_comfy_utils
    fake_comfy.model_management = fake_comfy_mm

    call_log = []
    class FakeStockSeedVR2:
        FUNCTION = "execute"
        @classmethod
        def execute(cls, image=None, batch_size=5, **kw):
            n = int(image.shape[0])
            call_log.append((n, batch_size))
            if len(call_log) == 1 and n > 6:
                raise RuntimeError("CUDA out of memory: allocation on device 0")
            return FakeTensor((n, 24, 16, 3))

    fake_nodes = types.ModuleType("nodes")
    fake_nodes.NODE_CLASS_MAPPINGS = {"SeedVR2VideoUpscaler": FakeStockSeedVR2}

    with mock.patch.dict(sys.modules, {
        "numpy": fake_np,
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "torch.nn.functional": fake_F,
        "comfy": fake_comfy,
        "comfy.utils": fake_comfy_utils,
        "comfy.model_management": fake_comfy_mm,
        "nodes": fake_nodes,
    }):
        sys.modules.pop("seedvr2_offload_node", None)
        smod = importlib.import_module("seedvr2_offload_node")
        node = smod.SeedVR2VideoUpscalerOffload()
        res_t, = node.upscale(
            image=FakeTensor((15, 16, 12, 3)),
            dit=object(), vae=object(),
            resolution=16, max_resolution=24,
            batch_size=5, chunk_size=10, chunk_overlap=2,
            sharpen_strength=0.25, sharpen_batch=4, keep_ram_uint8=True,
        )
        assert res_t.shape == (15, 24, 16, 3)
        assert call_log[0][0] == 10 and call_log[1][0] < 10  # adaptive chunk shrink on OOM
        assert pbar_updates and pbar_updates[-1] == (15, 15)
        assert "ImageSharpenChunked" not in smod.NODE_CLASS_MAPPINGS


def test_auto_rcas_and_upscale_pipeline(tmp_path):
    """Covers compute_auto_rcas, join --upscale seedvr2/cpu_cas (skipping native clips + caching), and standalone upscale subcommand."""
    import glob, socket, time, urllib.request

    # 1. Auto-RCAS strength calculation
    assert jc.compute_auto_rcas(720, 1280, 1080, 1920, backend="seedvr2", edge_score=8.0) == 0.20
    assert jc.compute_auto_rcas(720, 1280, 1080, 1920, backend="seedvr2", edge_score=2.0) == 0.25
    assert jc.compute_auto_rcas(720, 1280, 1080, 1920, backend="seedvr2", edge_score=20.0) == 0.15
    assert jc.compute_auto_rcas(720, 1280, 1080, 1920, backend="cpu_cas", edge_score=8.0) == 0.26
    assert jc.compute_auto_rcas(720, 1280, 1080, 1920, backend="cpu", edge_score=8.0) == 0.0

    # 2. Mixed 160x284 + 240x426 join + standalone upscale via mock_comfy
    c_small = str(tmp_path / "small_160x284.mp4")
    c_native = str(tmp_path / "native_240x426.mp4")
    _make_clip(c_small, "red", frames=6, w=160, h=284, fps=24)
    _make_clip(c_native, "blue", frames=6, w=240, h=426, fps=24)

    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/SeedVR2VideoUpscalerOffload", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        # 2a. join --upscale seedvr2: upscales c_small ONLY, skips c_native
        out_seed = str(tmp_path / "out_seedvr2.mp4")
        r1 = _run_cli([
            "join", "--input", c_small, c_native, "--out", out_seed,
            "--mode", "cut", "--width", "240", "--height", "426",
            "--upscale", "seedvr2", "--rcas", "auto",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--lang", "en", "--log", "-y",
        ])
        assert r1.returncode == 0, r1.stderr + r1.stdout
        assert len(glob.glob(str(mock_work / "mock_seedvr2_*.mp4"))) == 1
        rep1 = json.load(open(str(tmp_path / "out_seedvr2.report.json"), encoding="utf-8"))
        assert rep1["clips"][0]["upscale"]["backend"] == "seedvr2"
        assert rep1["clips"][0]["upscale"]["to"] == [240, 426]
        assert rep1["clips"][1]["upscale"] is None
        assert (rep1["output"]["width"], rep1["output"]["height"]) == (240, 426)

        # 2b. Repeat hits upscale cache (no extra mock_seedvr2 output created)
        out_seed2 = str(tmp_path / "out_seedvr2_cached.mp4")
        r2 = _run_cli([
            "join", "--input", c_small, c_native, "--out", out_seed2,
            "--mode", "cut", "--width", "240", "--height", "426",
            "--upscale", "seedvr2", "--rcas", "auto",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--lang", "en", "-y",
        ])
        assert r2.returncode == 0, r2.stderr + r2.stdout
        assert "cache hit (seedvr2 upscale):" in r2.stdout
        assert len(glob.glob(str(mock_work / "mock_seedvr2_*.mp4"))) == 1

        # 2c. --upscale cpu_cas (fast CPU Lanczos + CAS)
        out_cas = str(tmp_path / "out_cas.mp4")
        r4 = _run_cli([
            "join", "--input", c_small, c_native, "--out", out_cas,
            "--mode", "cut", "--width", "240", "--height", "426",
            "--upscale", "cpu_cas", "--rcas", "auto", "--lang", "en", "-y",
        ])
        assert r4.returncode == 0, r4.stderr + r4.stdout
        assert (jc.ffprobe(out_cas)["width"], jc.ffprobe(out_cas)["height"]) == (240, 426)

        # 2d. Standalone subcommand: join_clips.py upscale (preserves audio + caches)
        c_small_drift = str(tmp_path / "small_160x292.mp4")
        _make_clip(c_small_drift, "green", frames=6, w=160, h=292, fps=24)
        out_solo = str(tmp_path / "solo_upscaled.mp4")
        r_solo = _run_cli([
            "upscale", "--input", c_small_drift, "--out", out_solo,
            "--width", "240", "--height", "426", "--fit", "stretch",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--lang", "en", "--log", "-y",
        ])
        assert r_solo.returncode == 0, r_solo.stderr + r_solo.stdout
        solo_info = jc.ffprobe(out_solo)
        assert (solo_info["width"], solo_info["height"]) == (240, 426)
        assert solo_info["has_audio"] is True
        solo_rep = json.load(open(str(tmp_path / "solo_upscaled.report.json"), encoding="utf-8"))
        assert solo_rep["upscale"] is True
        assert solo_rep["target"]["upscale"] == "seedvr2"
        assert solo_rep["target"]["fit"] == "stretch"

        # Repeat standalone upscale hits cache
        out_solo2 = str(tmp_path / "solo_upscaled_2.mp4")
        r_solo2 = _run_cli([
            "upscale", "--input", c_small_drift, "--out", out_solo2,
            "--width", "240", "--height", "426", "--fit", "stretch",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--lang", "en", "-y",
        ])
        assert r_solo2.returncode == 0, r_solo2.stderr + r_solo2.stdout
        assert "cache hit (seedvr2 upscale):" in r_solo2.stdout
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_unified_fit_and_upscale_dialog(tmp_path):
    """Unified Fit+Upscale dialog shows 8..10 right under 1..7, supports direct 8..10 and combos like 7+10 / 7+seedvr2."""
    import io, unittest.mock as mock
    from contextlib import redirect_stdout

    # 1. Even when all clips >= target (1080x1964 + 1080x1920 -> 1080x1920), 8..11 appear in the dialog; picking 9 sets fit=stretch + upscale=cpu_cas
    infos_1080 = [
        {"width": 1080, "height": 1964, "fps": 24.0},
        {"width": 1080, "height": 1920, "fps": 24.0},
    ]
    a1 = argparse.Namespace(
        width=None, height=None, fps=None, fps_pick="first",
        fit="pad", crop_anchor="center", upscale="cpu", outpaint_workflow=None,
        upscale_workflow=None, interp="dup", fps_workflow=None, mode="auto",
        interactive=False, overwrite=False,
        _fps_pick_explicit=False, _fit_explicit=False,
        _crop_anchor_explicit=False, _interp_explicit=False, _upscale_explicit=False,
    )
    ans1 = iter(["2", "9"])  # 1080x1920 + 9) cpu_cas (keeps default fit=stretch)
    buf1 = io.StringIO()
    with redirect_stdout(buf1), mock.patch("builtins.input", side_effect=lambda _="": next(ans1)):
        w, h, _ = jc.prompt_target_format(infos_1080, a1, REPO, lang="en")
    out1 = buf1.getvalue()
    assert (w, h) == (1080, 1920)
    assert "8) cpu" in out1 and "9) cpu_cas" in out1 and "10) seedvr2" in out1 and "cpu_rcas" not in out1
    assert a1.fit == "stretch"
    assert a1.upscale == "cpu_cas"

    # 2. With smaller clips (720x1310 + 1080x1920 -> 1080x1920), combo "7+11" sets BOTH stretch + seedvr2 in 1 input (no second prompt)
    infos_720_1080 = [
        {"width": 720, "height": 1310, "fps": 24.0},
        {"width": 1080, "height": 1920, "fps": 24.0},
    ]
    a2 = argparse.Namespace(
        width=None, height=None, fps=None, fps_pick="first",
        fit="pad", crop_anchor="center", upscale="cpu", outpaint_workflow=None,
        upscale_workflow=None, interp="dup", fps_workflow=None, mode="auto",
        interactive=False, overwrite=False,
        _fps_pick_explicit=False, _fit_explicit=False,
        _crop_anchor_explicit=False, _interp_explicit=False, _upscale_explicit=False,
    )
    ans2 = iter(["2", "7+10"])  # only 2 answers needed: target resolution + combo
    with mock.patch("builtins.input", side_effect=lambda _="": next(ans2)):
        w2, h2, _ = jc.prompt_target_format(infos_720_1080, a2, REPO, lang="en")
    assert (w2, h2) == (1080, 1920)
    assert a2.fit == "stretch"
    assert a2.upscale == "seedvr2"
    assert a2.upscale_workflow and a2.upscale_workflow.endswith("seedvr2_upscale_offload_api.json")

    # 3. End-to-end resize sharpen with cpu_cas on resized clip (240x436 + 240x426 -> 240x426) skips matching clip
    c_tall = str(tmp_path / "tall_240x436.mp4")
    c_ok = str(tmp_path / "ok_240x426.mp4")
    _make_clip(c_tall, "red", frames=6, w=240, h=436, fps=24)
    _make_clip(c_ok, "blue", frames=6, w=240, h=426, fps=24)
    out_cas_resize = str(tmp_path / "out_cas_resize.mp4")
    r_cas = _run_cli([
        "join", "--input", c_tall, c_ok, "--out", out_cas_resize,
        "--mode", "cut", "--width", "240", "--height", "426",
        "--fit", "stretch", "--upscale", "cpu_cas", "--log", "--lang", "en", "-y",
    ])
    assert r_cas.returncode == 0, r_cas.stderr + r_cas.stdout
    rep_cas = json.load(open(str(tmp_path / "out_cas_resize.report.json"), encoding="utf-8"))
    assert rep_cas["clips"][0]["upscale"]["backend"] == "cpu_cas"
    assert rep_cas["clips"][1]["upscale"] is None

def test_single_clip_interactive_dialog(tmp_path):
    """Single-clip workflow without subcommand opens exclusive Action Dialog (no combo mode) and runs chosen mode."""
    c_solo = str(tmp_path / "solo.mp4")
    _make_clip(c_solo, "blue", frames=24, w=160, h=284, fps=24)

    # 1. No subcommand + 1 clip -> Action Dialog -> 2 (upscale) -> 240x426 + cpu_cas -> Enter (auto join_video_1)
    r_up = _run_cli(
        ["--input", c_solo, "--lang", "en"],
        stdin_text="2\n240x426\n2\n\n",
    )
    assert r_up.returncode == 0, r_up.stderr + r_up.stdout
    assert "1. SINGLE VIDEO PROCESSING (exclusive mode):" in r_up.stdout
    jv1 = tmp_path / "join_video_1"
    assert jv1.is_dir()
    out_up = jv1 / "upscale_solo.mp4"
    assert out_up.is_file()
    inf_up = jc.ffprobe(str(out_up))
    assert (inf_up["width"], inf_up["height"]) == (240, 426)
    assert abs(inf_up["fps"] - 24.0) < 0.2  # upscale preserves original FPS

    # 2. Subcommand `fps --dialog` -> target 48fps + minterpolate -> keeps 160x284 resolution
    out_fps = str(tmp_path / "solo_48fps.mp4")
    r_fps = _run_cli(
        ["fps", "--input", c_solo, "--out", out_fps, "--dialog", "--lang", "en", "--log"],
        stdin_text="48\n3\n",
    )
    assert r_fps.returncode == 0, r_fps.stderr + r_fps.stdout
    inf_fps = jc.ffprobe(out_fps)
    assert (inf_fps["width"], inf_fps["height"]) == (160, 284)
    assert abs(inf_fps["fps"] - 48.0) < 0.2

    # 3. `smooth --dialog` -> choose auto / morph / rife / film
    out_sm = str(tmp_path / "solo_sm.mp4")
    r_sm = _run_cli(
        ["smooth", "--input", c_solo, "--out", out_sm, "--dialog", "--lang", "ru"],
        stdin_text="1\nN\n",
    )
    assert r_sm.returncode == 0, r_sm.stderr + r_sm.stdout
    assert "1) auto" in r_sm.stdout and "2) morph" in r_sm.stdout and "3) rife" in r_sm.stdout and "4) film" in r_sm.stdout

    # 4. `upscale --dialog` downscale + aspect change triggers crop/fit menu cleanly
    out_down = str(tmp_path / "solo_down.mp4")
    r_down = _run_cli(
        ["upscale", "--input", c_solo, "--out", out_down, "--dialog", "--lang", "en"],
        stdin_text="120x120\n1\n",
    )
    assert r_down.returncode == 0, r_down.stderr + r_down.stdout
    assert "Target aspect/size fit:" in r_down.stdout
    inf_down = jc.ffprobe(out_down)
    assert (inf_down["width"], inf_down["height"]) == (120, 120)


def test_single_clip_upscale_before_fps_order(tmp_path):
    """Verify single-clip SeedVR2 upscale runs BEFORE FPS upscaling (24fps upscale -> 48fps interpolate)."""
    import glob
    import socket
    import time
    import urllib.request

    c_solo = str(tmp_path / "solo.mp4")
    _make_clip(c_solo, "green", frames=16, w=160, h=284, fps=24)

    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--work-dir", str(mock_work),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/SeedVR2VideoUpscalerOffload", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        out_path = str(tmp_path / "out_up_then_fps.mp4")
        r = _run_cli([
            "--input", c_solo, "--out", out_path,
            "--width", "240", "--height", "426", "--upscale", "seedvr2", "--fit", "stretch",
            "--fps", "48", "--interp", "rife",
            "--comfy-url", f"http://127.0.0.1:{port}",
            "--comfy-input", str(comfy_in), "--lang", "en", "-y",
        ])
        assert r.returncode == 0, r.stderr + r.stdout

        up_files = glob.glob(str(mock_work / "mock_seedvr2_*.mp4"))
        assert len(up_files) == 1
        # Upscale input must still have the original frame count @ 24fps (NOT pre-interpolated to 2x frames!)
        assert jc.count_frames(up_files[0]) == jc.count_frames(c_solo)
        up_info = jc.ffprobe(up_files[0])
        assert abs(up_info["fps"] - 24.0) < 0.2
        assert (up_info["width"], up_info["height"]) == (240, 426)

        # RIFE chunk must be upscaled 240x426 frames (after SeedVR2)
        rife_files = glob.glob(str(mock_work / "mock_rife_chunk_*.mp4"))
        assert len(rife_files) >= 1
        rife_info = jc.ffprobe(rife_files[0])
        assert (rife_info["width"], rife_info["height"]) == (240, 426)

        out_info = jc.ffprobe(out_path)
        assert (out_info["width"], out_info["height"]) == (240, 426)
        assert abs(out_info["fps"] - 48.0) < 0.2
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_comfy_cancel_on_ctrl_c(tmp_path):
    """Verify Ctrl+C (SIGINT) sends /queue delete + /interrupt to ComfyUI and exits cleanly."""
    import signal
    import socket
    import time
    import urllib.request

    c_solo = str(tmp_path / "solo.mp4")
    _make_clip(c_solo, "blue", frames=12, w=160, h=284, fps=24)

    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    mock_proc = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in), "--work-dir", str(mock_work),
            "--delay", "6.0",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    cli_proc = None
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/object_info/SeedVR2VideoUpscalerOffload", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        out_path = str(tmp_path / "aborted.mp4")
        cli_proc = subprocess.Popen(
            [
                sys.executable, os.path.join(REPO, "join_clips.py"),
                "upscale", "--input", c_solo, "--out", out_path,
                "--width", "240", "--height", "426", "--fit", "stretch",
                "--comfy-url", f"http://127.0.0.1:{port}",
                "--comfy-input", str(comfy_in), "--lang", "en", "-y",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

        # Wait until mock ComfyUI actually receives and starts running the prompt
        started = False
        for _ in range(80):
            if cli_proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/mock_stats", timeout=1) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                if st.get("prompts", 0) >= 1 and st.get("running", 0) >= 1:
                    started = True
                    break
            except Exception:
                pass
            time.sleep(0.1)

        assert started, "mock ComfyUI did not receive active prompt in time"

        t0 = time.time()
        cli_proc.send_signal(signal.SIGINT)
        stdout_txt, stderr_txt = cli_proc.communicate(timeout=5)
        elapsed = time.time() - t0

        assert elapsed < 3.0, f"Ctrl+C exit took too long: {elapsed:.2f}s"
        assert cli_proc.returncode == 130
        assert "Traceback" not in stdout_txt
        assert "Traceback" not in stderr_txt
        assert "cancelling ComfyUI job" in stdout_txt

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/mock_stats", timeout=2) as resp:
            stats = json.loads(resp.read().decode("utf-8"))
        assert stats["interrupts"] >= 1
        assert len(stats["queue_deletes"]) >= 1
        assert stats["running"] == 0
        assert not os.path.exists(out_path)
    finally:
        if cli_proc is not None and cli_proc.poll() is None:
            cli_proc.kill()
            cli_proc.wait(timeout=3)
        mock_proc.terminate()
        mock_proc.wait(timeout=5)



def test_batch_smooth_upscale_fps_and_auto_join_video_dir(tmp_path):
    """Batch smooth / upscale / fps keep unrequested dimensions/FPS, skip matching clips, and write to join_video_<N>."""
    in_dir = tmp_path / "batch_clips"
    in_dir.mkdir()
    c1 = str(in_dir / "c1_160_24.mp4")
    c2 = str(in_dir / "c2_240_30.mp4")
    _make_clip(c1, "red", frames=12, w=160, h=284, fps=24)
    _make_clip(c2, "green", frames=15, w=240, h=426, fps=30)

    # 1. Batch upscale to 240x426: c2 is skipped cleanly, c1 is upscaled; both keep their original FPS!
    r_up = _run_cli([
        "upscale", "--input-dir", str(in_dir),
        "--width", "240", "--height", "426", "--upscale", "cpu_cas", "--fit", "stretch",
        "--auto", "--log", "--lang", "en",
    ])
    assert r_up.returncode == 0, r_up.stderr + r_up.stdout
    jv1 = in_dir / "join_video_1"
    assert jv1.is_dir()
    rep_up = json.load(open(str(jv1 / "upscale_batch.report.json"), encoding="utf-8"))
    assert len(rep_up["items"]) == 2
    assert rep_up["items"][0]["report"]["skipped"] is False
    assert rep_up["items"][1]["report"]["skipped"] is True
    i1 = jc.ffprobe(str(jv1 / "c1_160_24.mp4"))
    i2 = jc.ffprobe(str(jv1 / "c2_240_30.mp4"))
    assert (i1["width"], i1["height"]) == (240, 426) and abs(i1["fps"] - 24.0) < 0.2
    assert (i2["width"], i2["height"]) == (240, 426) and abs(i2["fps"] - 30.0) < 0.2

    # 2. Batch fps -> 30 fps (minterpolate): creates join_video_2 (join_video_1 ignored!), c2 skipped, c1 keeps 160x284!
    r_fps = _run_cli([
        "fps", "--input-dir", str(in_dir),
        "--fps", "30", "--interp", "minterpolate",
        "--auto", "--log", "--lang", "en",
    ])
    assert r_fps.returncode == 0, r_fps.stderr + r_fps.stdout
    jv2 = in_dir / "join_video_2"
    assert jv2.is_dir()
    rep_fps = json.load(open(str(jv2 / "fps_batch.report.json"), encoding="utf-8"))
    assert len(rep_fps["items"]) == 2
    assert rep_fps["items"][0]["report"]["skipped"] is False
    assert rep_fps["items"][1]["report"]["skipped"] is True
    f1 = jc.ffprobe(str(jv2 / "c1_160_24.mp4"))
    f2 = jc.ffprobe(str(jv2 / "c2_240_30.mp4"))
    assert (f1["width"], f1["height"]) == (160, 284) and abs(f1["fps"] - 30.0) < 0.2
    assert (f2["width"], f2["height"]) == (240, 426) and abs(f2["fps"] - 30.0) < 0.2

    # 3. Batch smooth into explicit --out-dir -> keeps both resolutions & FPS intact
    out_sm_dir = tmp_path / "sm_out"
    r_sm = _run_cli([
        "smooth", "--input-dir", str(in_dir), "--out-dir", str(out_sm_dir),
        "--auto", "--lang", "en",
    ])
    assert r_sm.returncode == 0, r_sm.stderr + r_sm.stdout
    s1 = jc.ffprobe(str(out_sm_dir / "c1_160_24.mp4"))
    s2 = jc.ffprobe(str(out_sm_dir / "c2_240_30.mp4"))
    assert (s1["width"], s1["height"]) == (160, 284) and abs(s1["fps"] - 24.0) < 0.2
    assert (s2["width"], s2["height"]) == (240, 426) and abs(s2["fps"] - 30.0) < 0.2

    # 4. Read-only input dir fallback for allocate_auto_output_dir
    ro_dir = tmp_path / "ro_clips"
    ro_dir.mkdir()
    ro_clip = str(ro_dir / "ro.mp4")
    _make_clip(ro_clip, "white", frames=6, w=160, h=284, fps=24)
    fallback_cwd = tmp_path / "cwd_fallback"
    fallback_cwd.mkdir()
    old_cwd = os.getcwd()
    try:
        os.chmod(str(ro_dir), 0o555)
        os.chdir(str(fallback_cwd))
        auto_out = jc.allocate_auto_output_dir([ro_clip], input_dir=str(ro_dir))
        if os.geteuid() != 0:
            assert os.path.dirname(auto_out) == str(fallback_cwd)
        assert os.path.basename(auto_out) == "join_video_1"
    finally:
        os.chdir(old_cwd)
        os.chmod(str(ro_dir), 0o755)


def test_exclusive_cli_flags_and_action_dialog_routing(tmp_path):
    """Cross-mode flags are rejected; missing subcommand opens Action Dialog for multi-clip folders too."""
    in_dir = tmp_path / "folder"
    in_dir.mkdir()
    c1 = str(in_dir / "a.mp4")
    c2 = str(in_dir / "b.mp4")
    _make_clip(c1, "red", frames=12, w=160, h=284, fps=24)
    _make_clip(c2, "blue", frames=12, w=160, h=284, fps=24)

    # Exclusive flag checks
    assert _run_cli(["smooth", "--input", c1, "--fps", "48"]).returncode != 0
    assert _run_cli(["upscale", "--input", c1, "--seam-vfi", "film"]).returncode != 0
    assert _run_cli(["fps", "--input", c1, "--upscale", "seedvr2"]).returncode != 0
    # Mutual exclusion --auto + --dialog / --manual
    assert _run_cli(["join", "--input-dir", str(in_dir), "--auto", "--dialog"]).returncode != 0
    assert _run_cli(["upscale", "--input", c1, "--auto", "--manual"]).returncode != 0

    # No subcommand on folder -> Action Dialog -> pick 7 (fps) -> enter 30, interp 4 (dup), Enter for auto folder
    r_act = _run_cli(
        ["--input-dir", str(in_dir), "--lang", "en"],
        stdin_text="7\n30\n4\n\n",
    )
    assert r_act.returncode == 0, r_act.stderr + r_act.stdout
    assert "2. BATCH FOLDER PROCESSING" in r_act.stdout
    jv1 = in_dir / "join_video_1"
    assert (jv1 / "a.mp4").is_file() and (jv1 / "b.mp4").is_file()
    assert abs(jc.ffprobe(str(jv1 / "a.mp4"))["fps"] - 30.0) < 0.2


def test_join_audio_dialog_curves_compensation_and_manual_per_seam(tmp_path):
    """Test join --dialog Audio section, A/V-synced crossfade compensation, dip curve, and manual [u] per-seam audio."""
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    c3 = str(tmp_path / "c3.mp4")
    _make_clip(c1, "red", frames=24, fps=24)
    _make_clip(c2, "blue", frames=24, fps=24)
    _make_clip(c3, "green", frames=24, fps=24)

    # 1. join --dialog -> Format Enter/Enter, Seam 1(auto)->Enter(medium), Audio 2(crossfade)->220ms->4(exp)->Enter(off)
    out_dlg = str(tmp_path / "dlg_audio.mp4")
    r_dlg = _run_cli(
        ["join", "--input", c1, c2, "--out", out_dlg, "--dialog", "--lang", "en", "--log"],
        stdin_text="\n\n1\n\n2\n220\n4\n\n",
    )
    assert r_dlg.returncode == 0, r_dlg.stderr + r_dlg.stdout
    assert "=== Join: Audio settings ===" in r_dlg.stdout
    rep_dlg = json.load(open(str(tmp_path / "dlg_audio.report.json"), encoding="utf-8"))
    assert rep_dlg["audio"]["mode"] == "crossfade"
    assert rep_dlg["audio"]["fade_ms"] == 220
    assert rep_dlg["audio"]["curve"] == "exp"
    assert rep_dlg["seams"][0]["audio"] in ("crossfade", "compensated_crossfade", "exact_crossfade")
    # Zero A/V desync: audio duration must match video duration tightly!
    info_dlg = jc.ffprobe(out_dlg)
    assert abs(info_dlg["duration"] - (rep_dlg["output"]["frames"] / 24.0)) < 0.04

    # 1b. Arbitrary long crossfade on a 0-frame cut triggers WSOLA tempo compensation (zero desync!)
    out_comp = str(tmp_path / "comp_cut_audio.mp4")
    r_comp = _run_cli([
        "join", "--input", c1, c2, "--out", out_comp, "--mode", "cut",
        "--audio-mode", "crossfade", "--audio-fade-ms", "260", "--audio-curve", "exp",
        "--auto", "--log",
    ])
    assert r_comp.returncode == 0, r_comp.stderr + r_comp.stdout
    rep_comp = json.load(open(str(tmp_path / "comp_cut_audio.report.json"), encoding="utf-8"))
    assert rep_comp["seams"][0]["audio"] == "compensated_crossfade"
    comp_info = jc.ffprobe(out_comp)
    assert abs(comp_info["duration"] - (rep_comp["output"]["frames"] / 24.0)) < 0.04

    # 2. join --mode manual -> seam 1 [u] crossfade@200ms:exp -> accept, seam 2 [u] dip@100ms:tri -> accept
    out_man = str(tmp_path / "man_audio.mp4")
    r_man = _run_cli(
        ["join", "--input", c1, c2, c3, "--out", out_man, "--mode", "manual", "--lang", "en", "--log"],
        stdin_text="u\n2\n200\n4\na\nu\n3\n100\n2\na\n",
    )
    assert r_man.returncode == 0, r_man.stderr + r_man.stdout
    assert '--audio-override "1:crossfade@200ms:exp,2:dip@100ms:tri"' in r_man.stdout
    rep_man = json.load(open(str(tmp_path / "man_audio.report.json"), encoding="utf-8"))
    assert rep_man["seams"][0]["audio_detail"]["mode"] == "crossfade"
    assert rep_man["seams"][0]["audio_detail"]["ms"] == 200
    assert rep_man["seams"][0]["audio_detail"]["curve"] == "exp"
    assert rep_man["seams"][1]["audio_detail"]["mode"] == "dip"
    assert rep_man["seams"][1]["audio_detail"]["ms"] == 100
    assert rep_man["seams"][1]["audio_detail"]["curve"] == "tri"

    # 3. Replay --audio-override in --auto mode reproduces exact per-seam audio
    out_rep = str(tmp_path / "rep_audio.mp4")
    r_rep = _run_cli([
        "join", "--input", c1, c2, c3, "--out", out_rep, "--auto",
        "--audio-override", "1:crossfade@200ms:exp,2:dip@100ms:tri", "--log",
    ])
    assert r_rep.returncode == 0, r_rep.stderr + r_rep.stdout
    rep_rep = json.load(open(str(tmp_path / "rep_audio.report.json"), encoding="utf-8"))
    assert rep_rep["seams"][0]["audio_detail"]["curve"] == "exp"
    assert rep_rep["seams"][1]["audio_detail"]["curve"] == "tri"
    assert rep_rep["seams"][1]["audio"] == "dip_fade"
def test_default_dialogs_without_auto_downscale_fit_and_unified_manual(tmp_path):
    """Without --auto, missing WxH/FPS or smaller target dimensions always open dialogs (with fit menu), and --manual is unified."""
    c_hd = str(tmp_path / "hd.mp4")
    c_hd2 = str(tmp_path / "hd2.mp4")
    _make_clip(c_hd, "red", frames=12, w=240, h=432, fps=24)
    _make_clip(c_hd2, "blue", frames=12, w=240, h=432, fps=24)

    # 1. upscale WITHOUT --auto and WITHOUT --width/--height (no --dialog needed!) -> opens WxH & upscale dialog
    out_up_dlg = str(tmp_path / "up_prompted.mp4")
    r_up_def = _run_cli(
        ["upscale", "--input", c_hd, "--out", out_up_dlg, "--lang", "en"],
        stdin_text="480x864\n3\n",
    )
    assert r_up_def.returncode == 0, r_up_def.stderr + r_up_def.stdout
    assert "Target WxH" in r_up_def.stdout
    assert "Choose upscale method:" in r_up_def.stdout
    info_up = jc.ffprobe(out_up_dlg)
    assert (info_up["width"], info_up["height"]) == (480, 864)

    # 2. upscale with smaller --width/--height (SAME aspect ratio 240x426 -> 120x214) without --auto/--fit -> shows fit menu!
    out_shrink = str(tmp_path / "shrunk_same_ar.mp4")
    r_shrink = _run_cli(
        ["upscale", "--input", c_hd, "--out", out_shrink, "--width", "120", "--height", "216", "--lang", "en", "--log"],
        stdin_text="1\n",
    )
    assert r_shrink.returncode == 0, r_shrink.stderr + r_shrink.stdout
    assert "Target aspect/size fit" in r_shrink.stdout
    assert "crop center" in r_shrink.stdout and "stretch" in r_shrink.stdout
    rep_shrink = json.load(open(str(tmp_path / "shrunk_same_ar.report.json"), encoding="utf-8"))
    assert rep_shrink["target"]["fit"] == "crop"
    assert (rep_shrink["output"]["width"], rep_shrink["output"]["height"]) == (120, 216)

    # 3. upscale --auto skips dialog completely
    out_up_auto = str(tmp_path / "up_auto.mp4")
    r_up_auto = _run_cli([
        "upscale", "--input", c_hd, "--out", out_up_auto,
        "--width", "120", "--height", "216", "--auto", "--lang", "en",
    ])
    assert r_up_auto.returncode == 0, r_up_auto.stderr + r_up_auto.stdout
    assert "Target aspect/size fit" not in r_up_auto.stdout

    # 4. join with smaller target dimensions (same aspect ratio 240x426 -> 120x214) -> shows fit menu!
    out_join_shrink = str(tmp_path / "join_shrink.mp4")
    r_j_shrink = _run_cli(
        ["join", "--input", c_hd, c_hd2, "--out", out_join_shrink, "--width", "120", "--height", "216", "--lang", "en", "--log"],
        stdin_text="7\n",
    )
    assert r_j_shrink.returncode == 0, r_j_shrink.stderr + r_j_shrink.stdout
    assert "choose downscale/fit method:" in r_j_shrink.stdout
    rep_js = json.load(open(str(tmp_path / "join_shrink.report.json"), encoding="utf-8"))
    assert rep_js["target"]["fit"] == "stretch"
    assert (rep_js["output"]["width"], rep_js["output"]["height"]) == (120, 216)

    # 5. fps WITHOUT --auto and WITHOUT --fps -> opens FPS & interp dialog
    out_fps_dlg = str(tmp_path / "fps_prompted.mp4")
    r_fps_def = _run_cli(
        ["fps", "--input", c_hd, "--out", out_fps_dlg, "--lang", "en"],
        stdin_text="30\n4\n",
    )
    assert r_fps_def.returncode == 0, r_fps_def.stderr + r_fps_def.stdout
    assert "Target FPS" in r_fps_def.stdout
    assert "FPS upsampling method:" in r_fps_def.stdout
    assert abs(jc.ffprobe(out_fps_dlg)["fps"] - 30.0) < 0.2

    # 6. Unified --manual works cleanly on join without --mode manual; --help avoids duality
    h_en = _run_cli(["--lang", "en", "-h"])
    assert "--mode manual" not in h_en.stdout
    assert "--manual" in h_en.stdout and "--dialog" in h_en.stdout and "--auto" in h_en.stdout

    out_man_u = str(tmp_path / "join_manual_unified.mp4")
    r_man_u = _run_cli(
        ["join", "--input", c_hd, c_hd2, "--out", out_man_u, "--manual", "--lang", "en", "--log"],
        stdin_text="2\nA\n",
    )
    assert r_man_u.returncode == 0, r_man_u.stderr + r_man_u.stdout
    rep_mu = json.load(open(str(tmp_path / "join_manual_unified.report.json"), encoding="utf-8"))
    assert rep_mu["target"]["mode"] == "manual"


def test_vram_oom_recovery_scaled_seam_and_risk_analysis(tmp_path):
    """1080x1920 FILM OOM recovers via /free + downscaled bridge (and CPU seam fallback if all tiers OOM) + risk analysis."""
    import socket, time, urllib.request
    from unittest import mock

    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    seam_vid = str(tmp_path / "seam_ok.mp4")
    _make_clip(c1, "red", frames=15, w=1080, h=1920, fps=24)
    _make_clip(c2, "blue", frames=15, w=1080, h=1920, fps=24)
    _make_clip(seam_vid, "yellow", frames=30, w=720, h=1280, fps=24)

    comfy_in = tmp_path / "comfy_in"
    comfy_in.mkdir()
    mock_work = tmp_path / "mock_work"
    mock_work.mkdir()

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    srv = subprocess.Popen(
        [
            sys.executable, os.path.join(REPO, "mock_comfy.py"), str(port),
            "--input-dir", str(comfy_in),
            "--seam-video", seam_vid,
            "--work-dir", str(mock_work),
            "--oom-max-width", "800",
            "--oom-node", "FILM VFI",
            "--vram-total-gb", "8.0",
            "--vram-free-gb", "4.1",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(40):
            try:
                urllib.request.urlopen(url + "/queue", timeout=0.5).read()
                break
            except Exception:
                time.sleep(0.1)

        # 1. Pre-flight analyze reports VRAM risk & strong jump risk at 1080x1920 FILM on 8GB GPU
        ra = _run_cli([
            "analyze", "--input", c1, c2, "--seam-vfi", "film",
            "--comfy-url", url, "--log", "--lang", "en",
        ])
        assert ra.returncode == 0, ra.stderr + ra.stdout
        assert "risk analysis" in ra.stdout
        assert "VRAM risk (FILM at 1080x1920)" in ra.stdout

        # 2. End-to-end join at 1080x1920: FILM OOM triggers /free + downscale to 720x1280 + restore 1080x1920
        out_ok = str(tmp_path / "joined_1080.mp4")
        rj = _run_cli([
            "join", "--input", c1, c2, "--out", out_ok,
            "--mode", "auto", "--seam-vfi", "film", "--seam-mode", "morph",
            "--comfy-url", url, "--comfy-input", str(comfy_in),
            "--auto", "--log", "--lang", "en",
        ])
        assert rj.returncode == 0, rj.stderr + rj.stdout
        assert "seam VRAM recovery: retrying at 720x1280 (will restore 1080x1920)" in rj.stdout
        assert os.path.exists(out_ok)
        out_info = jc.ffprobe(out_ok)
        assert (out_info["width"], out_info["height"]) == (1080, 1920)
        mstats = json.loads(urllib.request.urlopen(url + "/mock_stats", timeout=2).read().decode())
        assert mstats["frees"] >= 2
    finally:
        srv.terminate()
        srv.wait(timeout=5)

    # 3. If ALL GPU OOM recovery tiers fail on a seam, _assemble_segments_and_audio degrades ONLY that seam to CPU soft_fade
    with mock.patch.object(jc, "run_seam_interpolation", side_effect=RuntimeError("CUDA out of memory: 0 bytes free")):
        out_fb = str(tmp_path / "joined_fb.mp4")
        rep = {"seams": [], "target": {"width": 1080, "height": 1920, "fps": 24}}
        norm_a = str(tmp_path / "na.mp4")
        norm_b = str(tmp_path / "nb.mp4")
        aud_a = str(tmp_path / "na.wav")
        aud_b = str(tmp_path / "nb.wav")
        _make_clip(norm_a, "red", frames=15, w=320, h=180, fps=24)
        _make_clip(norm_b, "blue", frames=15, w=320, h=180, fps=24)
        jc.extract_audio(norm_a, aud_a)
        jc.extract_audio(norm_b, aud_b)
        seams = [{
            "index": 0, "from": "a.mp4", "to": "b.mp4", "class": "same_plan",
            "matched": False, "ssim": 0.62, "zncc": 0.90, "jump_ratio": 25.0, "ssim_drop": 0.42,
        }]
        ns = jc.argparse.Namespace(
            out=out_fb, mode="auto", seam_mode="morph", seam_vfi="film",
            comfy_url="http://127.0.0.1:9", comfy_input=None,
            fade_ms=200, min_morph_frames=4, max_morph_frames=12,
            no_audio_crossfade=False, no_auto_morph=False,
            audio_mode="auto", audio_fade_ms=None, audio_curve=None, audio_override=None,
            dip_ms=60, _dip_ms_explicit=False, morph_audio="auto",
            auto_cut="auto", seam_override=None, user_workflow=None,
            workflow=os.path.join(REPO, "video_join_v4_api.json"),
            keep_temp=False, no_cache=True, interactive=False, lang_resolved="en",
        )
        res_fb = jc._assemble_segments_and_audio(
            [norm_a, norm_b], [aud_a, aud_b], [15, 15], seams, ns, 24.0, 320, 180,
            str((tmp_path / "tmp_fb").mkdir(exist_ok=True) or (tmp_path / "tmp_fb")), REPO, rep,
        )
        assert os.path.exists(res_fb)
        assert seams[0]["fallback"] == "cpu_oom"
        assert seams[0]["action"] == "soft_fade"
        assert rep["risks"]["has_risks"] is True

    # 4. run_rife_interpolation shrinks chunk_frames on CUDA OOM and recovers
    src_fps = str(tmp_path / "fps_src.mp4")
    _make_clip(src_fps, "green", frames=12, w=320, h=180, fps=24)
    seen_chunks = []
    def fake_run_wf(base_wf, comfy_url, workdir, patch, timeout=3600, tag="rife", label=None):
        seen_chunks.append(patch["video"])
        if len(seen_chunks) == 1:
            raise RuntimeError("Allocation on device 0 would exceed allowed memory (out of memory)")
        out_m = str(tmp_path / f"m_{len(seen_chunks)}.mp4")
        ch_path = os.path.join(workdir, "chunk_%05d.mp4" % int(patch["video"].split("_")[2]))
        nf = jc.count_frames(ch_path)
        want_n = (nf - 1) * 2 + 1
        jc.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
            "-i", "color=c=green:s=320x180:r=48", "-vframes", str(want_n),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out_m,
        ])
        return out_m
    with mock.patch.object(jc, "comfy_run_workflow", side_effect=fake_run_wf),          mock.patch.object(jc, "comfy_stage_input", side_effect=lambda p, n, **kw: (n, None)),          mock.patch.object(jc, "comfy_free_memory") as m_free:
        out_r = jc.run_rife_interpolation(
            "http://127.0.0.1:9", os.path.join(REPO, "rife_fps_api.json"),
            None, src_fps, 24.0, 2, 12, str((tmp_path / "tmp_r").mkdir(exist_ok=True) or (tmp_path / "tmp_r")), backend="rife",
        )
    assert os.path.exists(out_r)
    assert m_free.call_count >= 1
    assert len(seen_chunks) >= 3  # 1st failed (12 frames -> chunk halved to 6), then 2 chunks succeeded
def test_smart_black_trim_preserves_dark_fade_and_trims_empty_padding(tmp_path):
    """Smarter black_trim_range keeps dark scenes/fades with bright highlights while trimming empty black tails."""
    # Build clip with: 8 bright blue frames + 6 dark fade frames with glowing yellow core + 8 pure black frames
    seg_bright = str(tmp_path / "s_bright.mp4")
    seg_fade = str(tmp_path / "s_fade.mp4")
    seg_black = str(tmp_path / "s_black.mp4")
    combo = str(tmp_path / "fade_plus_black.mp4")

    jc.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "color=c=blue:s=160x284:r=24", "-vframes", "8",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", seg_bright,
    ])
    # Dark purple/black box (mean < 12) WITH a bright glowing dot in the center (p99/max >> 24)
    jc.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "color=c=#020204:s=160x284:r=24",
        "-vf", "drawbox=x=70:y=130:w=20:h=20:color=#e0a020:t=fill",
        "-vframes", "6", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", seg_fade,
    ])
    jc.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "color=c=black:s=160x284:r=24", "-vframes", "8",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", seg_black,
    ])
    jc.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", seg_bright, "-i", seg_fade, "-i", seg_black,
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", combo,
    ])
    nf = jc.count_frames(combo)
    assert nf == 22
    s0, e0 = jc.black_trim_range(combo, 160, 284, thresh=18.0, frames=nf)
    # 8 bright + 6 dark-with-glow preserved (14 frames total); ONLY the 8 empty black frames trimmed!
    assert (s0, e0) == (0, 14), f"Expected (0, 14) keeping fade glow, got {(s0, e0)}"


def test_nonlinear_seam_length_scaling_and_dialog(tmp_path):
    """--seam-length short/medium/long/extra scales transitions non-linearly without breaking duplicate/steady hard_cut."""
    here = REPO

    def _plan_with(length_mode):
        import types
        a = types.SimpleNamespace(
            fade_ms=400, seam_vfi="film", seam_mode="auto", auto_cut="auto",
            user_workflow=None, seam_multiplier=12, comfy_input=None,
            comfy_url="http://127.0.0.1:8188", _vfi_block_reason=None,
            no_auto_morph=False, seam_preset=None, seam_override=None,
            seam_length=length_mode, rife_k=24,
        )
        seams = [
            {"class": "duplicate", "psnr_db": 45.0},
            {"class": "same_plan", "zncc": 0.99, "ssim": 0.96, "dluma": 1.0, "jump_ratio": 1.1, "ssim_drop": 0.01},
            {"class": "same_plan", "zncc": 0.90, "ssim": 0.60, "dluma": 2.0, "jump_ratio": 10.0, "ssim_drop": 0.36},
            {"class": "different", "zncc": 0.25, "ssim": 0.20, "dluma": 20.0},
        ]
        return jc.plan_seams(seams, a, 24.0, here)

    res = {k: _plan_with(k) for k in ("short", "medium", "long", "extra")}
    for k, pl in res.items():
        assert pl[0]["zone"] == 0 and pl[0]["action"] == "drop_duplicate"
        assert pl[1]["zone"] == 0 and pl[1]["action"] == "hard_cut"

    # same_plan jump grows conservatively: short=3, medium=5, long=8, extra=11
    same_z = [res[k][2]["zone"] for k in ("short", "medium", "long", "extra")]
    assert same_z == [3, 5, 8, 11], f"Unexpected same_plan zones: {same_z}"
    # different scene morph grows steeper non-linearly: short=5 (M=6), medium=11 (M=12), long=19 (M=20), extra=31 (M=32)
    diff_z = [res[k][3]["zone"] for k in ("short", "medium", "long", "extra")]
    assert diff_z == [5, 11, 19, 31], f"Unexpected different zones: {diff_z}"

    # Verify CLI join --dialog picks extra (4) cleanly and saves seam_length="extra"
    c1 = str(tmp_path / "c1.mp4")
    c2 = str(tmp_path / "c2.mp4")
    _make_clip(c1, "red", frames=48, fps=24)
    _make_clip(c2, "blue", frames=48, fps=24)
    out = str(tmp_path / "out_extra.mp4")
    r = _run_cli(
        ["join", "--input", c1, c2, "--out", out, "--dialog", "--lang", "en", "--log"],
        stdin_text="\n\n1\n4\n1\n1\n",
    )
    assert r.returncode == 0, r.stderr + r.stdout
    rep = json.load(open(str(tmp_path / "out_extra.report.json"), encoding="utf-8"))
    assert rep["seam_length"] == "extra"
    assert rep["seams"][0]["zone"] >= 14  # > medium (8 for same_plan / 15 for different)


def test_audio_silence_bridge_without_cutting_video(tmp_path):
    """--audio-silence bridge pulls active audio over trailing/leading pauses with zero video frame cuts and zero A/V drift."""
    import wave, struct, math
    c1 = str(tmp_path / "a1.mp4")
    c2 = str(tmp_path / "a2.mp4")
    # c1: 48 frames (2.0s) red video; sound in [0.0..1.35s], silence in [1.36..2.0s] (0.64s trailing silence)
    jc.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=red:s=160x284:r=24:d=2.0",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.0",
        "-af", "afade=t=out:st=1.35:d=0.01",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", c1,
    ])
    # c2: 48 frames (2.0s) blue video; silence in [0.0..0.45s], sound in [0.46..2.0s] (0.45s leading silence)
    jc.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=blue:s=160x284:r=24:d=2.0",
        "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=2.0",
        "-af", "afade=t=in:st=0.45:d=0.01",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", c2,
    ])

    out_off = str(tmp_path / "sil_off.mp4")
    out_br = str(tmp_path / "sil_bridge.mp4")
    r_off = _run_cli([
        "join", "--input", c1, c2, "--out", out_off,
        "--mode", "cut", "--audio-silence", "off", "--auto", "--log", "--lang", "en",
    ])
    r_br = _run_cli([
        "join", "--input", c1, c2, "--out", out_br,
        "--mode", "cut", "--audio-silence", "bridge", "--auto", "--log", "--lang", "en",
    ])
    assert r_off.returncode == 0, r_off.stderr + r_off.stdout
    assert r_br.returncode == 0, r_br.stderr + r_br.stdout

    rep_off = json.load(open(str(tmp_path / "sil_off.report.json"), encoding="utf-8"))
    rep_br = json.load(open(str(tmp_path / "sil_bridge.report.json"), encoding="utf-8"))
    # Exact video preservation: both outputs keep all 96 frames!
    assert rep_off["output"]["frames"] == 96
    assert rep_br["output"]["frames"] == 96
    assert abs(jc.ffprobe(out_br)["duration"] - 4.0) < 0.04
    assert rep_br["audio"]["audio_silence"] == "bridge"
    assert rep_br["seams"][0]["audio"] == "silence_bridge"
    assert rep_br["seams"][0]["audio_detail"]["silence_bridged_ms"] >= 500

    # Measure RMS in [1.75s .. 2.25s] around seam (t=2.0s): [off] is silent (~0), [bridge] is active (> 0.05)!
    def _seam_rms(mp4):
        w = str(tmp_path / (os.path.basename(mp4) + ".wav"))
        jc.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vn",
                "-af", "aresample=48000,aformat=channel_layouts=stereo", "-c:a", "pcm_s16le", w])
        with wave.open(w, "rb") as wf:
            sr, ch = wf.getframerate(), wf.getnchannels()
            wf.setpos(int(1.75 * sr))
            raw = wf.readframes(int(0.50 * sr))
        vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
        return math.sqrt(sum(v * v for v in vals) / max(1, len(vals))) / 32768.0

    rms_off = _seam_rms(out_off)
    rms_br = _seam_rms(out_br)
    assert rms_off < 0.01, f"off mode should have silence gap at 1.75..2.25s, got {rms_off}"
    assert rms_br > 0.035 and rms_br > rms_off * 4.0, f"bridge mode should fill silence gap cleanly, got {rms_br} vs off={rms_off}"


def test_upscale_nearest_standard_resolution_and_vertical_fit_menu(tmp_path, capsys):
    """Upscale defaults to nearest standard WxH (720x1310 -> 1080x1920) and fit menu prints 1 choice per line."""
    assert jc._default_upscale_size(720, 1310) == (1080, 1920)
    assert jc._default_upscale_size(1280, 720) == (1920, 1080)
    assert jc._default_upscale_size(1080, 1920) == (1440, 2560)
    assert jc._default_upscale_size(720, 720) == (1080, 1080)

    c_720 = str(tmp_path / "v720x1310.mp4")
    _make_clip(c_720, "green", frames=6, w=240, h=436, fps=24)
    infos = [{"name": "v720.mp4", "width": 720, "height": 1310, "fps": 24.0, "frames": 6}]
    import types
    args = types.SimpleNamespace(
        width=None, height=None, _width_explicit=False, _height_explicit=False,
        upscale="seedvr2", _upscale_explicit=False, fit="pad", _fit_explicit=False,
        crop_anchor="center", _crop_anchor_explicit=False,
    )
    ans = iter(["", "2", "1"])  # Enter -> 1080x1920, 2 -> cpu_cas, 1 -> crop center
    from unittest import mock
    with mock.patch("builtins.input", side_effect=lambda *_: next(ans)):
        w, h = jc.prompt_upscale_dialog(infos, args, REPO, lang="en")
    out = capsys.readouterr().out
    assert (w, h) == (1080, 1920)
    assert "1) 1080x1920" in out
    assert "2) 1080x1964" in out
    # Fit menu strictly 1 item per line (no horizontal grid):
    fit_lines = [ln.strip() for ln in out.splitlines() if any(ln.strip().startswith(f"{k}) ") for k in range(1, 8))]
    for prefix in ("1) crop center", "2) crop top", "3) crop bottom", "4) pad (bars)", "5) blur", "6) stretch"):
        assert any(ln == prefix for ln in fit_lines), f"Expected standalone line '{prefix}' in {fit_lines}"


def test_audio_silence_bridge_fading_tails_and_xfade(tmp_path):
    """Bridge trims gradual exponential fading tails (>0.95s) without stretching valleys, and works in --mode xfade."""
    import wave, struct, math
    c1 = str(tmp_path / "fade_tail.mp4")
    c2 = str(tmp_path / "fade_head.mp4")
    # c1: 72 frames (3.0s) @ 24fps; loud 440Hz until t=1.65s, then 1.35s exponential fade-out tail
    jc.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=red:s=160x284:r=24:d=3.0",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3.0",
        "-af", "volume=2.5,afade=t=out:st=1.65:d=1.35:curve=exp",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", c1,
    ])
    # c2: 72 frames (3.0s) @ 24fps; 1.25s exponential fade-in head from quiet, then loud 554Hz
    jc.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=blue:s=160x284:r=24:d=3.0",
        "-f", "lavfi", "-i", "sine=frequency=554:sample_rate=48000:duration=3.0",
        "-af", "volume=2.5,afade=t=in:st=0.0:d=1.25:curve=exp",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", c2,
    ])

    def _window_min_rms(mp4, t0, t1, bin_s=0.10):
        w = str(tmp_path / (os.path.basename(mp4) + "_chk.wav"))
        jc.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vn",
                "-af", "aresample=48000,aformat=channel_layouts=stereo", "-c:a", "pcm_s16le", w])
        with wave.open(w, "rb") as wf:
            sr, ch = wf.getframerate(), wf.getnchannels()
            wf.setpos(int(t0 * sr))
            raw = wf.readframes(int((t1 - t0) * sr))
        vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
        step = int(bin_s * sr) * ch
        bins = [
            math.sqrt(sum(v * v for v in vals[i * step:(i + 1) * step]) / max(1, 32768.0 * 32768.0 * step))
            for i in range(max(1, len(vals) // step))
        ]
        return min(bins)

    out_cut_off = str(tmp_path / "f_cut_off.mp4")
    out_cut_br = str(tmp_path / "f_cut_br.mp4")
    out_xf_br = str(tmp_path / "f_xf_br.mp4")

    for cmd, _out in (
        (["join", "--input", c1, c2, "--out", out_cut_off, "--mode", "cut", "--audio-silence", "off", "--auto", "--log", "--lang", "en"], out_cut_off),
        (["join", "--input", c1, c2, "--out", out_cut_br, "--mode", "cut", "--audio-silence", "bridge", "--auto", "--log", "--lang", "en"], out_cut_br),
        (["join", "--input", c1, c2, "--out", out_xf_br, "--mode", "xfade", "--xfade-ms", "125", "--audio-silence", "bridge", "--auto", "--log", "--lang", "en"], out_xf_br),
    ):
        r = _run_cli(cmd)
        assert r.returncode == 0, r.stderr + r.stdout

    rep_cut = json.load(open(str(tmp_path / "f_cut_br.report.json"), encoding="utf-8"))
    rep_xf = json.load(open(str(tmp_path / "f_xf_br.report.json"), encoding="utf-8"))
    # Exact video frames preserved
    assert rep_cut["output"]["frames"] == 144
    assert abs(jc.ffprobe(out_cut_br)["duration"] - 6.0) < 0.04
    assert rep_cut["seams"][0]["audio"] == "silence_bridge"
    assert rep_cut["seams"][0]["audio_detail"]["silence_bridged_ms"] >= 1800
    assert rep_xf["seams"][0]["audio"] == "silence_bridge"
    assert rep_xf["seams"][0]["audio_detail"]["silence_bridged_ms"] >= 1600
    assert abs(jc.ffprobe(out_xf_br)["duration"] - (rep_xf["output"]["frames"] / 24.0)) < 0.05

    min_off = _window_min_rms(out_cut_off, 2.2, 3.8)
    min_cut_br = _window_min_rms(out_cut_br, 2.2, 3.8)
    min_xf_br = _window_min_rms(out_xf_br, 2.2, 3.6)
    assert min_off < 0.03, f"Expected deep fade-tail valley with off, got {min_off}"
    assert min_cut_br > 0.08 and min_cut_br > min_off * 4.0, f"Bridge cut valley remained: {min_cut_br} vs off={min_off}"
    assert min_xf_br > 0.08, f"Bridge xfade valley remained: {min_xf_br}"


def test_audio_silence_bridge_catches_short_30ms_aac_edge_in_auto_and_morph(tmp_path):
    """Auto/morph mode + bridge triggers on >=20ms edge silence (e.g. 30ms AAC priming) and morph_bridge_audio skips micro-silence."""
    import wave, struct, math, types
    c1 = str(tmp_path / "m1.mp4")
    c2 = str(tmp_path / "m2.mp4")
    jc.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=red:s=160x284:r=24:d=2.0",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.0",
        "-af", "volume=2.5",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", c1,
    ])
    # c2 has ~30-40ms dead silence at start (0.00..0.03s), mimicking AAC edge priming (< 50ms)
    jc.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=blue:s=160x284:r=24:d=2.0",
        "-f", "lavfi", "-i", "sine=frequency=554:sample_rate=48000:duration=2.0",
        "-af", "volume=2.5,volume=0:enable=lt(t\\,0.030)",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", c2,
    ])

    # 1. Even build_morph_bridge_audio alone skips <=80ms dead micro-edge instead of reversing silence to seam
    w1, w2 = str(tmp_path / "w1.wav"), str(tmp_path / "w2.wav")
    jc.extract_audio(c1, w1, 2.0)
    jc.extract_audio(c2, w2, 2.0)
    zout = str(tmp_path / "z.wav")
    jc.build_morph_bridge_audio([w1, w2], [(0.0, 2.0), (0.0, 2.0)], 0, 4, 48.0, zout)
    with wave.open(zout, "rb") as wf:
        sr, ch, nf = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(nf)
    vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
    step = int(0.01 * sr) * ch
    zbins = [math.sqrt(sum(v * v for v in vals[i * step:(i + 1) * step]) / max(1, 32768.0 * 32768.0 * step))
             for i in range(max(1, len(vals) // step))]
    assert min(zbins) > 0.08, f"build_morph_bridge_audio dipped on 30ms head silence: {zbins}"

    # 2. Same-plan cut join with --audio-silence bridge catches >=20ms edge silence
    out_cut = str(tmp_path / "cut_30ms.mp4")
    r_cut = _run_cli([
        "join", "--input", c1, c2, "--out", out_cut,
        "--mode", "cut", "--audio-silence", "bridge", "--auto", "--log", "--lang", "en",
    ])
    assert r_cut.returncode == 0, r_cut.stderr + r_cut.stdout
    rep_cut = json.load(open(str(tmp_path / "cut_30ms.report.json"), encoding="utf-8"))
    assert rep_cut["seams"][0]["audio"] == "silence_bridge"
    assert rep_cut["seams"][0]["audio_detail"]["silence_bridged_ms"] >= 20

    # 3. Direct morph seam assembly (mode=auto, action=morph, zone=4 @ 48fps) triggers bridge cleanly
    from unittest import mock
    c1_48, c2_48 = str(tmp_path / "m1_48.mp4"), str(tmp_path / "m2_48.mp4")
    jc.normalize_clip(c1, c1_48, 160, 284, 48.0, "pad", frames=96, interp="dup", src_fps=24.0)
    jc.normalize_clip(c2, c2_48, 160, 284, 48.0, "pad", frames=96, interp="dup", src_fps=24.0)
    zone_src = str(tmp_path / "mock_morph_zone.mp4")
    _make_clip(zone_src, "purple", frames=16, w=160, h=284, fps=48)
    out_morph = str(tmp_path / "morph_30ms.mp4")
    args_m = types.SimpleNamespace(
        mode="auto", seam_mode="auto", seam_vfi="film", auto_cut="auto",
        fade_ms=400, user_workflow=None, seam_multiplier=None,
        comfy_input=None, comfy_url="http://127.0.0.1:8188",
        _vfi_block_reason=None, no_auto_morph=False, seam_preset=None,
        seam_override=None, seam_length="medium", rife_k=24,
        no_audio_crossfade=False, audio_mode="auto", audio_fade_ms=None,
        audio_curve="qsin", dip_ms=60, _dip_ms_explicit=False,
        morph_audio="auto", audio_silence="bridge", audio_override=None,
        out=out_morph, workflow=os.path.join(REPO, "video_join_v4_api.json"), keep_temp=False,
    )
    rep_m = {"seams": []}
    seams_m = [{
        "index": 0, "from": "m1_48.mp4", "to": "m2_48.mp4",
        "matched": False, "a_index": 95, "b_index": 0,
        "zncc": 0.92, "ssim": 0.72, "dluma": 2.0,
        "jump_ratio": 3.0, "ssim_drop": 0.22,
        "class": "same_plan",
    }]
    mtmp = str(tmp_path / "morph_tmp")
    os.makedirs(mtmp, exist_ok=True)
    with mock.patch("join_clips.run_seam_interpolation", return_value=zone_src):
        jc._assemble_segments_and_audio(
            [c1_48, c2_48], [w1, w2], [96, 96], seams_m, args_m, 48.0,
            160, 284, mtmp, REPO, rep_m,
        )
    assert rep_m["seams"][0]["action"] == "morph"
    assert rep_m["seams"][0]["audio"] == "silence_bridge"
    assert rep_m["seams"][0]["audio_detail"]["silence_bridged_ms"] >= 20
    wm = str(tmp_path / "morph_30ms.wav")
    jc.extract_audio(out_morph, wm, None)
    with wave.open(wm, "rb") as wf:
        sr, ch = wf.getframerate(), wf.getnchannels()
        wf.setpos(int(1.85 * sr))
        raw = wf.readframes(int(0.35 * sr))
    vals = struct.unpack("<%dh" % (len(raw) // 2), raw)
    step = int(0.01 * sr) * ch
    mbins = [math.sqrt(sum(v * v for v in vals[i * step:(i + 1) * step]) / max(1, 32768.0 * 32768.0 * step))
             for i in range(max(1, len(vals) // step))]
    assert min(mbins) > 0.08, f"Unexpected dip in morph+bridge seam: min={min(mbins)} bins={mbins}"


def test_clip_overview_and_fps_downsample_optical_blend(tmp_path):
    """Dialogs print numbered clip overview and offer optical/blend/drop FPS downsampling."""
    from contextlib import redirect_stdout
    import unittest.mock as mock

    # 1. Numbered clip overview + mixed-FPS target (48fps between 24fps and 60fps) asks both upsampling and downsampling
    infos = [
        {"name": "clip_60.mp4", "width": 160, "height": 284, "fps": 60.0, "frames": 60, "duration": 1.0},
        {"name": "clip_24.mp4", "width": 160, "height": 284, "fps": 24.0, "frames": 24, "duration": 1.0},
    ]
    a1 = argparse.Namespace(
        width=None, height=None, fps=None, fps_pick="first",
        fit="pad", crop_anchor="center", outpaint_workflow=None,
        upscale="cpu", upscale_workflow=None,
        interp="dup", fps_workflow=None, fps_down="drop",
        mode="auto", interactive=False, overwrite=False,
        _fps_pick_explicit=False, _fit_explicit=False,
        _crop_anchor_explicit=False, _interp_explicit=False,
        _upscale_explicit=False, _fps_down_explicit=False, _fps_explicit=False,
    )
    buf = io.StringIO()
    ans = iter(["48", "2", "1"])  # Target 48 fps, upsampling 2=minterpolate, downsampling 1=optical
    with redirect_stdout(buf), mock.patch("builtins.input", side_effect=lambda _="": next(ans)):
        w, h, fps_val = jc.prompt_target_format(infos, a1, REPO, lang="en")
    out_txt = buf.getvalue()
    assert (w, h, fps_val) == (160, 284, 48.0)
    assert "Input clips (2):" in out_txt
    assert "1) clip_60.mp4  (160x284, 60.0fps, 1.0s)" in out_txt
    assert "2) clip_24.mp4  (160x284, 24.0fps, 1.0s)" in out_txt
    assert "1) optical" in out_txt and "2) blend" in out_txt and "3) drop" in out_txt
    assert a1.interp == "minterpolate"
    assert a1.fps_down == "optical"
    assert "--fps-down optical" in out_txt

    # 2. prompt_fps_dialog prints overview and selects blend when target FPS < max clip FPS
    a2 = argparse.Namespace(
        fps=None, interp="rife", fps_workflow=None, fps_down="drop",
        _fps_explicit=False, _interp_explicit=False, _fps_down_explicit=False,
    )
    buf2 = io.StringIO()
    ans2 = iter(["24", "2"])  # 24 fps (< 60fps), downsampling 2=blend
    with redirect_stdout(buf2), mock.patch("builtins.input", side_effect=lambda _="": next(ans2)):
        f2 = jc.prompt_fps_dialog(infos, a2, REPO, lang="ru")
    out2 = buf2.getvalue()
    assert f2 == 24.0
    assert "Входные ролики (2):" in out2
    assert a2.fps_down == "blend"

    # 3. End-to-end join with --fps-down blend and --fps-down optical on 60fps + 24fps -> 48fps
    c60 = str(tmp_path / "c60.mp4")
    c24 = str(tmp_path / "c24.mp4")
    _make_clip(c60, "red", frames=30, w=160, h=284, fps=60)
    _make_clip(c24, "blue", frames=12, w=160, h=284, fps=24)

    out_blend = str(tmp_path / "joined_blend.mp4")
    r_bld = _run_cli([
        "join", "--input", c60, c24, "--out", out_blend,
        "--fps", "48", "--interp", "dup", "--fps-down", "blend",
        "--mode", "cut", "--auto", "--log", "--lang", "en",
    ])
    assert r_bld.returncode == 0, r_bld.stderr + r_bld.stdout
    rep_bld = json.load(open(str(tmp_path / "joined_blend.report.json"), encoding="utf-8"))
    assert rep_bld["target"]["fps_down"] == "blend"
    assert rep_bld["clips"][0]["fps_conv"]["method"] == "blend"
    assert round(jc.ffprobe(out_blend)["fps"], 1) == 48.0

    # 4. End-to-end fps command with --fps-down optical on single 60fps clip -> 30fps
    out_opt = str(tmp_path / "fps_opt.mp4")
    r_opt = _run_cli([
        "fps", "--input", c60, "--out", out_opt,
        "--fps", "30", "--fps-down", "optical", "--auto", "--log", "--lang", "en",
    ])
    assert r_opt.returncode == 0, r_opt.stderr + r_opt.stdout
    rep_opt = json.load(open(str(tmp_path / "fps_opt.report.json"), encoding="utf-8"))
    assert rep_opt["target"]["fps_down"] == "optical"
    assert rep_opt["target"]["method"] == "optical"
    assert round(jc.ffprobe(out_opt)["fps"], 1) == 30.0


def test_clip_length_aware_auto_audio_no_echo_hum(tmp_path):
    """Clip-length-aware auto audio keeps core of 5-10s clips untouched, routes morphs forward (r >= 0.78), and avoids lowpass/echo hum."""
    import wave, struct, math, types
    from unittest import mock

    # 1. Budget scales cleanly with clip length (5s vs 10s) and protects clips with seams at both ends
    c5_a, c5_b, rt5, rmin5, _ = jc._clip_audio_seam_budget(5.0, 5.0, 0.20, orig_a=5.0, orig_b=5.0)
    c10_a, c10_b, rt10, rmin10, _ = jc._clip_audio_seam_budget(10.0, 10.0, 0.40, orig_a=10.0, orig_b=10.0)
    assert c5_a <= 5.0 * 0.30 and rt5 >= 0.80 and rmin5 >= 0.70
    assert c10_a <= 10.0 * 0.24 and rt10 >= 0.84 and rmin10 >= 0.75
    # Clip whose head already spent 1.4s on previous seam gets tightly bounded tail budget
    c5_tail_rem, _, _, _, _ = jc._clip_audio_seam_budget(3.6, 5.0, 0.20, orig_a=5.0, orig_b=5.0)
    assert c5_tail_rem <= 5.0 * 0.48 - 1.4 + 1e-6

    # 2. 3-clip 5.0s chain @ 60fps with 10-frame morphs (0.167s <= 0.22s): auto routes to forward morph_stretch
    #    (zero areverse echo, zero lowpass=2200 hum, gentle single-stage atempo, middle clip keeps > 50% untouched)
    c1 = str(tmp_path / "m5_1.mp4")
    c2 = str(tmp_path / "m5_2.mp4")
    c3 = str(tmp_path / "m5_3.mp4")
    for cp, col, freq in ((c1, "red", 330), (c2, "green", 523), (c3, "blue", 659)):
        jc.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c={col}:s=160x284:r=60:d=5.0000",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:duration=5.0000",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", cp,
        ])
    w1, w2, w3 = str(tmp_path / "w1.wav"), str(tmp_path / "w2.wav"), str(tmp_path / "w3.wav")
    jc.extract_audio(c1, w1, 5.0)
    jc.extract_audio(c2, w2, 5.0)
    jc.extract_audio(c3, w3, 5.0)
    zone_src = str(tmp_path / "z10.mp4")
    _make_clip(zone_src, "purple", frames=18, w=160, h=284, fps=60)

    out_m = str(tmp_path / "auto_5s_morph.mp4")
    args_m = types.SimpleNamespace(
        mode="auto", seam_mode="auto", seam_vfi="film", auto_cut="auto",
        fade_ms=400, user_workflow=None, seam_multiplier=None,
        comfy_input=None, comfy_url="http://127.0.0.1:8188",
        _vfi_block_reason=None, no_auto_morph=False, seam_preset=None,
        seam_override=None, seam_length="medium", rife_k=10,
        no_audio_crossfade=False, audio_mode="auto", audio_fade_ms=None,
        audio_curve=None, dip_ms=60, _dip_ms_explicit=False,
        morph_audio="auto", audio_silence="off", audio_override=None,
        out=out_m, workflow=os.path.join(REPO, "video_join_v4_api.json"), keep_temp=False,
    )
    rep_m = {"seams": []}
    seams_m = [
        {"index": 0, "from": "m5_1.mp4", "to": "m5_2.mp4", "matched": False, "a_index": 299, "b_index": 0,
         "zncc": 0.92, "ssim": 0.72, "dluma": 2.0, "jump_ratio": 3.0, "ssim_drop": 0.22, "class": "same_plan"},
        {"index": 1, "from": "m5_2.mp4", "to": "m5_3.mp4", "matched": False, "a_index": 299, "b_index": 0,
         "zncc": 0.92, "ssim": 0.72, "dluma": 2.0, "jump_ratio": 3.0, "ssim_drop": 0.22, "class": "different"},
    ]
    mtmp = str(tmp_path / "mtmp")
    os.makedirs(mtmp, exist_ok=True)
    with mock.patch("join_clips.run_seam_interpolation", return_value=zone_src):
        jc._assemble_segments_and_audio(
            [c1, c2, c3], [w1, w2, w3], [300, 300, 300], seams_m, args_m, 60.0,
            160, 284, mtmp, REPO, rep_m,
        )
    assert rep_m["seams"][0]["audio"] == "morph_stretch"
    assert rep_m["seams"][1]["audio"] == "morph_stretch"
    assert rep_m["seams"][0]["audio_detail"]["curve"] == "tri"
    assert rep_m["seams"][1]["audio_detail"]["curve"] == "hsin"

    # Output audio duration matches video & stays smooth without silence dips across all seams
    wm = str(tmp_path / "auto_5s_morph.wav")
    jc.extract_audio(out_m, wm, None)
    with wave.open(wm, "rb") as wf:
        sr, ch, nf_w = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        wf.setpos(int(4.60 * sr))
        raw_s0 = wf.readframes(int(0.95 * sr))
    vals = struct.unpack("<%dh" % (len(raw_s0) // 2), raw_s0)
    step = int(0.02 * sr) * ch
    bins = [math.sqrt(sum(v * v for v in vals[i * step:(i + 1) * step]) / max(1, 32768.0 * 32768.0 * step))
            for i in range(max(1, len(vals) // step))]
    assert min(bins) > 0.038, f"Unexpected audio dip across 5s auto morph seam: {bins}"
    assert max(bins) < 0.085, f"Unexpected +3dB audio bump across 5s auto morph seam: {bins}"

    # 3. Direct build_morph_bridge_audio(warm_lowpass=True) preserves upper mids (4kHz sine not crushed by 2.2kHz lowpass)
    w_hi1 = str(tmp_path / "hi1.wav")
    w_hi2 = str(tmp_path / "hi2.wav")
    jc.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=4000:sample_rate=48000:duration=2.0", "-c:a", "pcm_s16le", w_hi1])
    jc.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=4000:sample_rate=48000:duration=2.0", "-c:a", "pcm_s16le", w_hi2])
    z_amb = str(tmp_path / "z_amb_hi.wav")
    jc.build_morph_bridge_audio([w_hi1, w_hi2], [(0.0, 2.0), (0.0, 2.0)], 0, 12, 24.0, z_amb, tail_cap=0.15, warm_lowpass=True)
    with wave.open(z_amb, "rb") as wf:
        raw_a = wf.readframes(int(0.02 * wf.getframerate()))
    va = struct.unpack("<%dh" % (len(raw_a) // 2), raw_a)
    rms_4k = math.sqrt(sum(v * v for v in va) / max(1, len(va))) / 32768.0
    assert rms_4k > 0.015, f"4kHz content crushed by excessive lowpass in ambient bridge: rms={rms_4k}"


def test_audio_only_mode_and_auto_out_extension(tmp_path):
    """--audio-only and automatic detection from audio --out extensions (.m4a/.wav/.mp3) calculate timeline without video rendering."""
    c60 = str(tmp_path / "clip_60.mp4")
    c24 = str(tmp_path / "clip_24.mp4")
    _make_clip(c60, "red", frames=60, w=160, h=284, fps=60)
    _make_clip(c24, "blue", frames=24, w=320, h=180, fps=24)

    # 1. Explicit join --audio-only without --out -> outputs joined_audio.m4a (audio-only)
    out_dir1 = tmp_path / "out_auto"
    r1 = _run_cli([
        "join", "--input", c60, c24, "--out-dir", str(out_dir1),
        "--audio-only", "--auto", "--log",
    ])
    assert r1.returncode == 0, r1.stderr + r1.stdout
    default_m4a = out_dir1 / "joined_audio.m4a"
    assert default_m4a.is_file()
    info1 = jc.ffprobe(str(default_m4a))
    assert not info1["has_video"] and info1["has_audio"]
    rep1 = json.load(open(str(out_dir1 / "joined_audio.report.json"), encoding="utf-8"))
    assert rep1["audio_only"] is True
    assert rep1["estimated_video_frames"] > 0

    # 2. Smart auto-detection: --out mix.m4a WITHOUT subcommand and WITHOUT --audio-only flag
    mix_m4a = str(tmp_path / "mix.m4a")
    r2 = _run_cli(["--input", c60, c24, "--out", mix_m4a, "--auto", "--log"])
    assert r2.returncode == 0, r2.stderr + r2.stdout
    assert os.path.isfile(mix_m4a)
    info2 = jc.ffprobe(mix_m4a)
    assert not info2["has_video"] and info2["has_audio"]
    rep2 = json.load(open(str(tmp_path / "mix.report.json"), encoding="utf-8"))
    assert rep2["audio_only"] is True and rep2["audio_only_auto"] is True

    # 3. Video timeline dialog with differing FPS (60/24 -> 48fps) + auto + morph (2) + long (3) + audio auto (1):
    #    skips pixel/upscale/interp menus, calculates extra morph frames without ComfyUI, exports audio only!
    dlg_m4a = str(tmp_path / "dlg_morph.m4a")
    r3 = _run_cli(
        ["join", "--input", c60, c24, "--out", dlg_m4a, "--dialog", "--lang", "en", "--log"],
        stdin_text="48\n2\n3\n1\n1\n",
    )
    assert r3.returncode == 0, r3.stderr + r3.stdout
    assert "Target resolution:" not in r3.stdout
    assert "Choose upscale method:" not in r3.stdout
    assert "FPS interpolation" not in r3.stdout
    assert "Target FPS:" in r3.stdout
    assert "=== Join: Video Seam settings ===" in r3.stdout
    assert "=== Join: Audio settings ===" in r3.stdout
    info3 = jc.ffprobe(dlg_m4a)
    assert not info3["has_video"] and info3["has_audio"]
    rep3 = json.load(open(str(tmp_path / "dlg_morph.report.json"), encoding="utf-8"))
    assert rep3["audio_only"] is True and rep3["audio_only_auto"] is True
    assert rep3["target"]["fps"] == 48.0
    assert rep3["estimated_video_frames"] >= 96  # ~2.0s base @ 48fps + morph/seam framing
    assert abs(info3["duration"] - rep3["estimated_video_duration"]) < 0.08

    # 4. xfade mode with .wav output (auto-detected) + pure audio inputs -> .mp3
    xf_wav = str(tmp_path / "xf.wav")
    r4 = _run_cli([
        "join", "--input", c60, c24, "--out", xf_wav,
        "--mode", "xfade", "--xfade-ms", "150", "--auto",
    ])
    assert r4.returncode == 0, r4.stderr + r4.stdout
    info4 = jc.ffprobe(xf_wav)
    assert not info4["has_video"] and info4["has_audio"]

    out_mp3 = str(tmp_path / "pure.mp3")
    r5 = _run_cli(["join", "--input", xf_wav, mix_m4a, "--out", out_mp3, "--auto"])
    assert r5.returncode == 0, r5.stderr + r5.stdout
    info5 = jc.ffprobe(out_mp3)
    assert not info5["has_video"] and info5["has_audio"] and info5["duration"] > 2.5


def test_anchored_atempo_no_zero_dropout_and_pure_audio_auto(tmp_path):
    import math, struct, wave
    wav_a = str(tmp_path / "tone_a.wav")
    wav_b = str(tmp_path / "tone_b.wav")
    jc.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "sine=frequency=220:sample_rate=48000:duration=10.0",
        "-ac", "2", "-c:a", "pcm_s16le", wav_a,
    ])
    jc.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "sine=frequency=330:sample_rate=48000:duration=10.0",
        "-ac", "2", "-c:a", "pcm_s16le", wav_b,
    ])

    def _read_mono(p):
        with wave.open(p, "rb") as w:
            n = w.getnframes(); ch = w.getnchannels(); sr = w.getframerate()
            raw = w.readframes(n)
        vals = struct.unpack("<" + "h" * (n * ch), raw)
        return sr, [sum(vals[i * ch:(i + 1) * ch]) / (ch * 32768.0) for i in range(n)]

    _, sa = _read_mono(wav_a)
    _, sb = _read_mono(wav_b)

    def _check_continuity_and_no_dropout(out_wav, start_a_s, end_b_s):
        sr, sig = _read_mono(out_wav)
        ia = int(round(start_a_s * sr))
        ib = int(round(end_b_s * sr)) - 1
        assert abs(sig[0] - sa[ia]) < 0.002, f"entry mismatch in {out_wav}: {sig[0]} vs {sa[ia]}"
        assert abs(sig[-1] - sb[ib]) < 0.002, f"exit mismatch in {out_wav}: {sig[-1]} vs {sb[ib]}"
        zr = max_zr = 0
        for x in sig:
            if abs(x) < 1e-4:
                zr += 1
                max_zr = max(max_zr, zr)
            else:
                zr = 0
        assert max_zr < 48, f"apad zero dropout run ({max_zr} samples) in {out_wav}"
        rms_10ms = [
            math.sqrt(sum(v * v for v in sig[k:k + 480]) / 480.0)
            for k in range(0, len(sig) - 480, 240)
        ]
        base_rms = math.sqrt(sum(v * v for v in sa[:4800]) / 4800.0)
        assert min(rms_10ms) > 0.45 * base_rms, f"amplitude dip {min(rms_10ms):.4f} vs base {base_rms:.4f} in {out_wav}"

    ms_out = str(tmp_path / "ms.wav")
    jc.build_morph_stretch_audio(wav_a, 10.0, wav_b, 0.0, 1.5, 1.5, 0.8, ms_out)
    _check_continuity_and_no_dropout(ms_out, 8.5, 1.5)

    cp_out = str(tmp_path / "cp.wav")
    _, wa_cp, wb_cp, _ = jc.build_compensated_crossfade_audio(
        wav_a, 10.0, wav_b, 0.0, 0.30, cp_out, avail_a=10.0, avail_b=10.0,
    )
    assert wa_cp <= 1.85 and wb_cp <= 1.85
    _check_continuity_and_no_dropout(cp_out, 10.0 - wa_cp, wb_cp)

    fade_a = str(tmp_path / "fade_a.wav")
    fade_b = str(tmp_path / "fade_b.wav")
    jc.run([
        "ffmpeg", "-y", "-v", "error", "-i", wav_a,
        "-af", "afade=t=out:st=9.1:d=0.9:curve=qsin", "-c:a", "pcm_s16le", fade_a,
    ])
    jc.run([
        "ffmpeg", "-y", "-v", "error", "-i", wav_b,
        "-af", "afade=t=in:st=0.0:d=0.6:curve=qsin", "-c:a", "pcm_s16le", fade_b,
    ])
    _, tb_a, _ = jc.detect_audio_edge_silence(fade_a, 0.0, 10.0)
    hb_b, _, _ = jc.detect_audio_edge_silence(fade_b, 0.0, 10.0)
    br_out = str(tmp_path / "br.wav")
    _, wa_br, wb_br, trim_a_br, trim_b_br = jc.build_silence_bridge_audio(
        fade_a, 10.0, fade_b, 0.0, 0.0, br_out,
        trail_a=tb_a, head_b=hb_b, avail_a=10.0, avail_b=10.0, desired_ov=0.25,
    )
    assert 0.5 <= wa_br <= 2.201 and 0.5 <= wb_br <= 2.201
    assert trim_a_br + trim_b_br > 0.1
    _, br_sig = _read_mono(br_out)
    zr = max_zr = 0
    for x in br_sig:
        if abs(x) < 1e-4:
            zr += 1; max_zr = max(max_zr, zr)
        else:
            zr = 0
    assert max_zr < 48, f"apad zero dropout in bridge output ({max_zr} samples)"

    m4a_a = str(tmp_path / "uneven_a.m4a")
    m4a_b = str(tmp_path / "uneven_b.m4a")
    jc.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "sine=frequency=220:sample_rate=48000:duration=2.514",
        "-ac", "2", "-c:a", "aac", "-b:a", "192k", m4a_a,
    ])
    jc.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", "sine=frequency=330:sample_rate=48000:duration=2.623",
        "-ac", "2", "-c:a", "aac", "-b:a", "192k", m4a_b,
    ])
    pure_out = str(tmp_path / "pure_auto.m4a")
    r = _run_cli(["join", "--input", m4a_a, m4a_b, "--out", pure_out, "--auto", "--log"])
    assert r.returncode == 0, r.stderr + r.stdout
    info_a = jc.ffprobe(m4a_a)
    info_b = jc.ffprobe(m4a_b)
    info_out = jc.ffprobe(pure_out)
    expected_approx = info_a["duration"] + info_b["duration"] - 0.24
    assert abs(info_out["duration"] - expected_approx) < 0.20
    rep = json.load(open(str(tmp_path / "pure_auto.report.json"), encoding="utf-8"))
    assert all(s.get("action") == "crossfade" and s.get("pure_audio") for s in rep["seams"])
