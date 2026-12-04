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
    assert "Join a chain of short video clips" in r_en.stdout
    assert "Subcommand 'join' is optional" in r_en.stdout

    r_ru = _run_cli(["--help"], env_overrides={"LC_ALL": "ru_RU.UTF-8", "LANG": "ru_RU.UTF-8"})
    assert r_ru.returncode == 0
    assert "Сборка цепочки коротких роликов" in r_ru.stdout
    assert "Подкоманда 'join' необязательна" in r_ru.stdout

    # Explicit --lang overrides terminal locale
    r_ov_ru = _run_cli(["--lang", "ru", "join", "--help"], env_overrides={"LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8"})
    assert r_ov_ru.returncode == 0
    assert "Интерактивный режим вопрос-ответ" in r_ov_ru.stdout
    assert "Писать JSON-отчёт только по требованию" in r_ov_ru.stdout

    r_ov_en = _run_cli(["--lang", "en", "join", "--help"], env_overrides={"LC_ALL": "ru_RU.UTF-8", "LANG": "ru_RU.UTF-8"})
    assert r_ov_en.returncode == 0
    assert "Interactive Q&A per seam" in r_ov_en.stdout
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
    # Seam 2: manual ("m") -> choose fade ("3") -> enter "6" frames
    stdin_script = "a\nm\n3\n6\n"
    r = _run_cli(
        ["join", "--input", c1, c2, c3, "--out", out, "--mode", "manual", "--lang", "en", "--log"],
        stdin_text=stdin_script,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "Interactive seam review" in r.stdout
    assert 'Replay manual choices with: --seam-override "2:fade:6"' in r.stdout
    rep = json.load(open(str(tmp_path / "manual_out.report.json"), encoding="utf-8"))
    assert rep["seams"][1]["action"] == "soft_fade"
    assert rep["seams"][1]["zone"] == 6


def test_media_analyze_matches_target_resolution():
    # Support both media/VideoA+VideoB subfolder layout and flat media/ layout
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


def test_auto_cut_flag_overrides_same_plan_decision(tmp_path):
    """--auto-cut hard forces a sharp cut; --auto-cut fade never cuts sharply."""
    def _sample():
        return [
            # smooth continuation -> auto: hard_cut
            {"index": 0, "from": "a.mp4", "to": "b.mp4", "class": "same_plan",
             "psnr_db": 26.0, "zncc": 0.96, "ssim": 0.88, "dluma": 1.0,
             "jump_ratio": 1.4, "ssim_drop": 0.04, "shift_dx": 0, "shift_dy": 0},
            # large motion jump -> auto: soft_fade
            {"index": 1, "from": "a1.mp4", "to": "a2.mp4", "class": "same_plan",
             "psnr_db": 20.5, "zncc": 0.89, "ssim": 0.67, "dluma": 2.8,
             "jump_ratio": 10.24, "ssim_drop": 0.312, "shift_dx": 1, "shift_dy": 1},
        ]

    def _plan(mode):
        seams = _sample()
        args = argparse.Namespace(
            seam_vfi="none", seam_mode="auto", seam_multiplier=None,
            fade_ms=400, no_auto_morph=False, comfy_input=None,
            seam_override=None, rife_k=24, user_workflow=None, auto_cut=mode,
        )
        jc.plan_seams(seams, args, 24.0, REPO)
        return seams

    auto = _plan("auto")
    assert (auto[0]["action"], auto[0]["zone"]) == ("hard_cut", 0)
    assert auto[1]["action"] == "soft_fade"

    hard = _plan("hard")
    for s in hard:
        assert (s["action"], s["zone"]) == ("hard_cut", 0)
    assert "--auto-cut hard" in hard[1]["reason"]

    fade = _plan("fade")
    for s in fade:
        assert s["action"] != "hard_cut"
    assert fade[0]["action"] == "soft_fade"
    assert "--auto-cut fade" in fade[0]["reason"]


def test_manual_mode_offers_vfi_backend_choice(monkeypatch, capsys):
    """Manual mode asks which VFI backend (FILM/RIFE) to use when --seam-vfi is not given."""
    import builtins

    def _args(explicit_none):
        return argparse.Namespace(
            seam_vfi="none", seam_mode="auto", seam_multiplier=None, fade_ms=400,
            no_auto_morph=False, comfy_input=None, comfy_url="http://127.0.0.1:8188",
            seam_override=None, rife_k=24, user_workflow=None, auto_cut="auto",
            interactive=True, mode="manual", lang_resolved="en",
            _seam_vfi_explicit=explicit_none, _vfi_block_reason=None,
        )

    def _seams():
        return [{"index": 0, "from": "a.mp4", "to": "b.mp4", "class": "same_plan",
                 "psnr_db": 20.0, "zncc": 0.90, "ssim": 0.70, "dluma": 2.0,
                 "jump_ratio": 9.0, "ssim_drop": 0.30, "shift_dx": 1, "shift_dy": 1,
                 "action": "soft_fade", "zone": 10, "reason": "test"}]

    # 1) движок не задан -> скрипт спрашивает и применяет выбор
    args = _args(explicit_none=False)
    answers = iter(["m", "5", "2", "5", "4"])   # manual -> morph -> RIFE -> morph -> M=4
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(answers))
    seams = _seams()
    jc.interactive_seam_review(seams, [30, 30], args, 30.0, REPO, lang="en")
    out = capsys.readouterr().out
    assert "VFI backend for this seam" in out
    assert args.seam_vfi == "rife"
    assert seams[0]["action"] == "morph"
    assert seams[0]["multiplier"] == 4
    assert seams[0]["zone"] == 3

    # 2) явный --seam-vfi none -> движок не предлагается (просьба без ComfyUI уважается)
    args2 = _args(explicit_none=True)
    answers2 = iter(["m", "5", "b", "q"])
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(answers2))
    seams2 = _seams()
    try:
        jc.interactive_seam_review(seams2, [30, 30], args2, 30.0, REPO, lang="en")
    except SystemExit:
        pass
    out2 = capsys.readouterr().out
    assert "VFI backend for this seam" not in out2
    assert args2.seam_vfi == "none"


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
            "--comfy-url", f"http://127.0.0.1:{port}", "--log",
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
