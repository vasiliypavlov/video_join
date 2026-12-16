#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mock ComfyUI: отвечает на /prompt, /history, /view - чтобы проверять join_clips.py
без ComfyUI и без GPU.

Что умеет:
  * зона перехода (--rife-seams): отдаёт заранее приготовленный ролик (--seam-video);
  * интерполяция кадров (--interp rife): берёт файл из --input-dir и делает из n кадров
    (n-1)*M+1 кадров - ровно как настоящий RIFE. Оптический поток не считается,
    важна только договорённость о числе кадров и fps.

Запуск:
  python3 mock_comfy.py 8188 --input-dir ./input --seam-video seam.mp4

Требования к ролику для --seam-video: должен быть не короче, чем
(кадров_первого_ролика - K) кадров, и содержать звуковую дорожку
(из него скрипт берёт кусок звука для кросс-фейда на стыке).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

STATE = {"prompts": [], "results": {}, "batch_pending": set(), "history_prompts": {}, "errors": {}, "running": [], "interrupts": 0, "frees": 0, "queue_deletes": [], "interrupted_pids": set(), "lock": threading.Lock()}
ARGS = None


def count_frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                          "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", path],
                         stdout=subprocess.PIPE).stdout
    txt = out.decode().strip().splitlines()
    return int(txt[0].strip()) if txt and txt[0].strip().isdigit() else 0


def has_audio(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=codec_type", "-of", "csv=p=0", path],
                         stdout=subprocess.PIPE).stdout
    return b"audio" in out


def probe_fps(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", path],
                         stdout=subprocess.PIPE).stdout.decode().strip()
    if "/" in out:
        a, b = out.split("/")
        return float(a) / float(b) if float(b) else 0.0
    return float(out or 0)


def emulate_outpaint(src, in_w, in_h, w_scale, h_scale, out_path):
    """Эмулирует ProPainterOutpaint: вписывает вход в in_w x in_h и расширяет до out_w x out_h."""
    out_w = max(16, (int(round(in_w * w_scale)) // 2) * 2)
    out_h = max(16, (int(round(in_h * h_scale)) // 2) * 2)
    vf = (
        "scale=%d:%d:force_original_aspect_ratio=decrease,"
        "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1"
    ) % (in_w, in_h, out_w, out_h)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", src, "-vf", vf,
        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out_path,
    ]
    subprocess.run(cmd, check=True)
    return out_path


def emulate_upscale(src, resolution, max_resolution, out_path):
    """Эмулирует SeedVR2VideoUpscalerOffload: масштабирует до resolution (ограничено max_resolution), сохраняя кадры и FPS."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", src],
        stdout=subprocess.PIPE, check=True,
    ).stdout.decode().strip()
    sw, sh = [int(v) for v in out.split("x")[:2]]
    min_dim = min(sw, sh)
    max_dim = max(sw, sh)
    scale = float(resolution) / float(max(1, min_dim))
    if max_resolution and max_resolution > 0 and max_dim * scale > max_resolution:
        scale = float(max_resolution) / float(max(1, max_dim))
    tw = max(16, int(round(sw * scale / 2.0)) * 2)
    th = max(16, int(round(sh * scale / 2.0)) * 2)
    vf = "scale=%d:%d:flags=lanczos,setsar=1" % (tw, th)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", src, "-vf", vf,
        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out_path,
    ]
    subprocess.run(cmd, check=True)
    return out_path




def emulate_rife(src, multiplier, out_path):
    """n кадров -> (n-1)*M+1 кадров на частоте M*fps."""
    n = count_frames(src)
    src_fps = probe_fps(src)
    want = (n - 1) * multiplier + 1
    out_fps = multiplier * src_fps
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src, "-vf", "fps=%.6f" % out_fps,
           "-frames:v", str(want), "-r", "%.6f" % out_fps,
           "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out_path]
    subprocess.run(cmd, check=True)
    return out_path


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_upload(self, raw, ctype):
        # Minimal multipart/form-data parser without deprecated cgi module
        m = re.search(r'boundary=([^;\s]+)', ctype or "")
        if not m:
            self.send_response(400)
            self.end_headers()
            return
        boundary = m.group(1).strip('"').encode("utf-8")
        delim = b"--" + boundary
        fname = None
        fbytes = None
        for part in raw.split(delim):
            if b"Content-Disposition" not in part:
                continue
            head, sep, body = part.partition(b"\r\n\r\n")
            if not sep:
                continue
            if body.endswith(b"\r\n"):
                body = body[:-2]
            h_txt = head.decode("utf-8", "replace")
            nm = re.search(r'name="([^"]+)"', h_txt)
            fm = re.search(r'filename="([^"]+)"', h_txt)
            if nm and nm.group(1) == "image" and fm:
                fname = os.path.basename(fm.group(1))
                fbytes = body
        if not fname or fbytes is None:
            self.send_response(400)
            self.end_headers()
            return
        os.makedirs(ARGS.input_dir, exist_ok=True)
        dst = os.path.join(ARGS.input_dir, fname)
        with open(dst, "wb") as f:
            f.write(fbytes)
        self._json({"name": fname, "subfolder": "", "type": "input"})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n) if n > 0 else b""
        if u.path.startswith("/upload/"):
            self._handle_upload(raw, self.headers.get("Content-Type", ""))
            return
        if u.path.startswith("/interrupt"):
            try:
                info = json.loads(raw or b"{}")
            except Exception:
                info = {}
            target_pid = info.get("prompt_id") if isinstance(info, dict) else None
            with STATE["lock"]:
                STATE["interrupts"] += 1
                if target_pid:
                    STATE["interrupted_pids"].add(str(target_pid))
                    STATE["running"] = [x for x in STATE["running"] if x[1] != str(target_pid)]
                else:
                    for x in STATE["running"]:
                        STATE["interrupted_pids"].add(str(x[1]))
                    STATE["running"] = []
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if u.path.startswith("/free"):
            with STATE["lock"]:
                STATE["frees"] += 1
            self._json({"ok": True})
            return
        if u.path.startswith("/queue"):
            try:
                info = json.loads(raw or b"{}")
            except Exception:
                info = {}
            with STATE["lock"]:
                if isinstance(info, dict):
                    dels = info.get("delete")
                    if isinstance(dels, list):
                        for p in dels:
                            sp = str(p)
                            STATE["queue_deletes"].append(sp)
                            STATE["interrupted_pids"].add(sp)
                        STATE["running"] = [x for x in STATE["running"] if x[1] not in set(str(d) for d in dels)]
                    if info.get("clear"):
                        STATE["running"] = []
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = json.loads(raw or b"{}")
        prompt = data.get("prompt", {})
        client_id = data.get("client_id")
        with STATE["lock"]:
            STATE["prompts"].append(prompt)
        pid = str(uuid.uuid4())

        video = None
        multiplier = 2
        outpaint_spec = None
        seedvr2_spec = None
        audio_wired = set()
        for _nid, spec in prompt.items():
            for val in (spec.get("inputs") or {}).values():
                if isinstance(val, list) and len(val) == 2 and val[1] == 2:
                    audio_wired.add(str(val[0]))

        loaders = []
        frames_per_batch = 0
        for nid, spec in prompt.items():
            ct = spec.get("class_type")
            ins = spec.get("inputs", {})
            if ct == "VHS_LoadVideo":
                video = ins.get("video")
                if str(nid) in audio_wired:
                    loaders.append(ins.get("video"))
            elif ct == "VHS_BatchManager":
                try:
                    frames_per_batch = int(ins.get("frames_per_batch", 0))
                except Exception:
                    frames_per_batch = 0
            elif ct in ("RIFE VFI", "FILM VFI"):
                try:
                    multiplier = int(ins.get("multiplier", 2))
                except Exception:
                    multiplier = 2
            elif ct in ("ProPainterOutpaint", "ProPainterOutpaintOffload"):
                outpaint_spec = (
                    int(ins.get("width", 720)),
                    int(ins.get("height", 1280)),
                    float(ins.get("width_scale", 1.0)),
                    float(ins.get("height_scale", 1.0)),
                )
            elif ct in ("SeedVR2VideoUpscaler", "SeedVR2VideoUpscalerOffload"):
                seedvr2_spec = (
                    int(ins.get("resolution", 1080)),
                    int(ins.get("max_resolution", 1920)),
                )

        # Настоящий VHS падает на ролике без звуковой дорожки только если слот audio подключён:
        # "Output file does not contain any stream". Повторяем это поведение.
        for name in loaders:
            if not name:
                continue
            path = os.path.join(ARGS.input_dir, str(name))
            if os.path.isfile(path) and not has_audio(path):
                self._json({"error": {"type": "node_error",
                                      "message": "в ролике %s нет звуковой дорожки" % name,
                                      "details": "VHS: Output file does not contain any stream"},
                            "node_errors": {}})
                return

        num_batches = 1
        if frames_per_batch > 0 and video:
            src_v = os.path.join(ARGS.input_dir, str(video))
            if os.path.isfile(src_v):
                nf = count_frames(src_v)
                if nf > frames_per_batch:
                    num_batches = (nf + frames_per_batch - 1) // frames_per_batch
        if frames_per_batch > 0 and ARGS.batch_chunks > num_batches:
            num_batches = ARGS.batch_chunks

        extra_data = {"client_id": client_id} if client_id else {}
        batch_pids = [pid] + [str(uuid.uuid4()) for _ in range(max(0, num_batches - 1))]

        def _run_job():
            for b_idx, cur_pid in enumerate(batch_pids, 1):
                if ARGS.delay > 0:
                    end_t = time.time() + ARGS.delay
                    while time.time() < end_t:
                        with STATE["lock"]:
                            if cur_pid in STATE["interrupted_pids"]:
                                return
                        time.sleep(min(0.05, max(0.0, end_t - time.time())))
                oom_triggered = False
                if getattr(ARGS, "oom_max_width", None) and loaders:
                    for lname in loaders:
                        lpath = os.path.join(ARGS.input_dir, str(lname))
                        if os.path.isfile(lpath):
                            try:
                                pr = json.loads(subprocess.check_output([
                                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                                    "-show_entries", "stream=width", "-of", "json", lpath,
                                ], text=True))
                                w0 = int((pr.get("streams") or [{}])[0].get("width", 0) or 0)
                                if w0 > int(ARGS.oom_max_width):
                                    oom_triggered = True
                                    break
                            except Exception:
                                pass
                if not oom_triggered and getattr(ARGS, "oom_max_width", None) and video:
                    vpath = os.path.join(ARGS.input_dir, str(video))
                    if os.path.isfile(vpath):
                        try:
                            pr = json.loads(subprocess.check_output([
                                "ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=width", "-of", "json", vpath,
                            ], text=True))
                            w0 = int((pr.get("streams") or [{}])[0].get("width", 0) or 0)
                            if w0 > int(ARGS.oom_max_width):
                                oom_triggered = True
                        except Exception:
                            pass
                fail_node_eff = (
                    (getattr(ARGS, "oom_node", None) or "FILM VFI")
                    if oom_triggered
                    else ARGS.fail_node
                )
                fail_this = bool(
                    fail_node_eff
                    and (oom_triggered or ARGS.fail_batch is None or ARGS.fail_batch == b_idx)
                )
                if fail_this:
                    fail_nid = None
                    for k_nid, k_spec in prompt.items():
                        if k_spec.get("class_type") == fail_node_eff:
                            fail_nid = str(k_nid)
                            break
                    if fail_nid is not None:
                        ex_msg = (
                            "Allocation on device 0 would exceed allowed memory. (out of memory) "
                            "(Currently allocated: 3.78 GiB, Requested: 1013.97 MiB, Device limit: 8.00 GiB, "
                            "Free (according to CUDA): 0 bytes)"
                            if oom_triggered
                            else ("Simulated crash in %s" % fail_node_eff)
                        )
                        with STATE["lock"]:
                            STATE["running"] = [x for x in STATE["running"] if x[1] != cur_pid]
                            STATE["history_prompts"][cur_pid] = [len(STATE["prompts"]), cur_pid, prompt, extra_data]
                            STATE["errors"][cur_pid] = {
                                "status_str": "error",
                                "messages": [
                                    ["execution_start", {"prompt_id": cur_pid}],
                                    ["execution_error", {
                                        "prompt_id": cur_pid,
                                        "node_id": fail_nid,
                                        "node_type": fail_node_eff,
                                        "exception_type": "RuntimeError",
                                        "exception_message": ex_msg,
                                    }],
                                ],
                            }
                        return

                if b_idx < len(batch_pids):
                    next_pid = batch_pids[b_idx]
                    with STATE["lock"]:
                        STATE["running"] = [x for x in STATE["running"] if x[1] != cur_pid]
                        STATE["history_prompts"][cur_pid] = [len(STATE["prompts"]), cur_pid, prompt, extra_data]
                        STATE["batch_pending"].add(cur_pid)
                        STATE["running"].append([len(STATE["prompts"]) + b_idx, next_pid, prompt, extra_data])
                    continue

                out_file = None
                if outpaint_spec and video:
                    src = os.path.join(ARGS.input_dir, str(video))
                    work = os.path.join(ARGS.work_dir, "mock_outpaint_%s.mp4" % os.path.splitext(str(video))[0])
                    os.makedirs(ARGS.work_dir, exist_ok=True)
                    emulate_outpaint(src, *outpaint_spec, work)
                    out_file = work
                elif seedvr2_spec and video:
                    src = os.path.join(ARGS.input_dir, str(video))
                    work = os.path.join(ARGS.work_dir, "mock_seedvr2_%s.mp4" % os.path.splitext(str(video))[0])
                    os.makedirs(ARGS.work_dir, exist_ok=True)
                    emulate_upscale(src, *seedvr2_spec, work)
                    out_file = work
                elif video and (str(video).startswith("rife_chunk_") or str(video).startswith("film_chunk_") or str(video).startswith("vfi_chunk_")):
                    src = os.path.join(ARGS.input_dir, str(video))
                    work = os.path.join(ARGS.work_dir, "mock_%s.mp4" % os.path.splitext(str(video))[0])
                    os.makedirs(ARGS.work_dir, exist_ok=True)
                    emulate_rife(src, multiplier, work)
                    out_file = work
                elif ARGS.seam_video:
                    out_file = ARGS.seam_video

                with STATE["lock"]:
                    STATE["running"] = [x for x in STATE["running"] if x[1] != cur_pid]
                    STATE["history_prompts"][cur_pid] = [len(STATE["prompts"]), cur_pid, prompt, extra_data]
                    STATE["results"][cur_pid] = out_file

        num = len(STATE["prompts"])
        if ARGS.drop_job:
            self._json({"prompt_id": pid, "number": num, "node_errors": []})
            return

        if ARGS.crash_after is not None:
            with STATE["lock"]:
                STATE["running"].append([num, pid, prompt, extra_data])
            def _killer():
                time.sleep(ARGS.crash_after)
                os._exit(1)
            threading.Thread(target=_killer, daemon=True).start()
            self._json({"prompt_id": pid, "number": num, "node_errors": []})
            return

        if ARGS.delay > 0 or ARGS.fail_node or getattr(ARGS, "oom_max_width", None) or len(batch_pids) > 1:
            with STATE["lock"]:
                STATE["running"].append([num, pid, prompt, extra_data])
            threading.Thread(target=_run_job, daemon=True).start()
        else:
            _run_job()
        self._json({"prompt_id": pid, "number": num, "node_errors": []})

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/mock_stats"):
            with STATE["lock"]:
                self._json({
                    "prompts": len(STATE["prompts"]),
                    "interrupts": STATE["interrupts"],
                    "frees": STATE["frees"],
                    "queue_deletes": list(STATE["queue_deletes"]),
                    "interrupted_pids": sorted(STATE["interrupted_pids"]),
                    "running": len(STATE["running"]),
                })
            return
        if u.path.startswith("/system_stats"):
            vt = int(round(float(getattr(ARGS, "vram_total_gb", 8.0)) * (1024 ** 3)))
            vf = int(round(float(getattr(ARGS, "vram_free_gb", 6.0)) * (1024 ** 3)))
            self._json({
                "system": {"comfyui_version": "mock"},
                "devices": [{"name": "MockGPU", "vram_total": vt, "vram_free": vf}],
            })
        elif u.path.startswith("/queue"):
            with STATE["lock"]:
                running = list(STATE["running"])
            self._json({"queue_running": running, "queue_pending": []})
        elif u.path.startswith("/history"):
            def _entry_for(hpid):
                err = STATE["errors"].get(hpid)
                f = STATE["results"].get(hpid)
                hp = STATE["history_prompts"].get(hpid)
                if err:
                    out = {"status": err, "outputs": {}}
                elif f:
                    out = {"outputs": {"3": {"gifs": [
                        {"filename": os.path.basename(f), "subfolder": "", "type": "output"}]}}}
                elif hpid in STATE["batch_pending"]:
                    out = {"outputs": {"3": {"gifs": []}}, "status": {"status_str": "success", "messages": []}}
                else:
                    return None
                if hp is not None:
                    out["prompt"] = hp
                return out

            tail = u.path[len("/history"):].strip("/")
            with STATE["lock"]:
                if not tail:
                    all_h = {}
                    for k in list(STATE["history_prompts"].keys()):
                        ent = _entry_for(k)
                        if ent:
                            all_h[k] = ent
                    self._json(all_h)
                    return
                ent = _entry_for(tail)
            self._json({tail: ent} if ent else {})
        elif u.path.startswith("/object_info"):
            # Заглушка /object_info: скрипт проверяет по нему, что нужная нода
            # интерполятора или аутпейнта есть в установленном ComfyUI.
            node = unquote(u.path[len("/object_info/"):].strip("/"))
            if not node:
                node = None
            oi = {}
            if node in (None, "RIFE VFI"):
                oi["RIFE VFI"] = {
                    "input": {"required": {
                        "ckpt_name": [["rife49.pth"], {}],
                        "frames": [["IMAGE"], {}],
                        "clear_cache_after_n_frames": [["INT", {"default": 10}], {}],
                        "multiplier": [["INT", {"default": 2}], {}],
                        "fast_mode": [["BOOLEAN", {"default": True}], {}],
                        "ensemble": [["BOOLEAN", {"default": True}], {}],
                        "scale_factor": [[0.25, 0.5, 1.0, 2.0, 4.0], {"default": 1.0}],
                        "dtype": [["float32", "float16", "bfloat16"], {"default": "float32"}],
                        "torch_compile": [["BOOLEAN", {"default": False}], {}],
                        "batch_size": [["INT", {"default": 1}], {}],
                        "out_dtype": [["float32", "float16"], {"default": "float32"}],
                    }, "optional": {}},
                    "output": ["IMAGE"], "output_name": ["IMAGE"],
                    "output_is_list": [False],
                    "name": "RIFE VFI",
                    "display_name": "RIFE VFI (recommend rife4.25+)",
                }
            if node in (None, "ProPainterOutpaintOffload") and not getattr(ARGS, "no_offload_node", False):
                oi["ProPainterOutpaintOffload"] = {
                    "input": {"required": {
                        "image": [["IMAGE"], {}],
                        "width": [["INT", {"default": 640}], {}],
                        "height": [["INT", {"default": 360}], {}],
                        "width_scale": [["FLOAT", {"default": 1.2}], {}],
                        "height_scale": [["FLOAT", {"default": 1.0}], {}],
                        "mask_dilates": [["INT", {"default": 5}], {}],
                        "flow_mask_dilates": [["INT", {"default": 8}], {}],
                        "ref_stride": [["INT", {"default": 10}], {}],
                        "neighbor_length": [["INT", {"default": 10}], {}],
                        "subvideo_length": [["INT", {"default": 80}], {}],
                        "raft_iter": [["INT", {"default": 20}], {}],
                        "fp16": [[["enable", "disable"]], {"default": "enable"}],
                    }, "optional": {
                        "offload_mode": [[["chunked", "chunked+park", "off", "cpu"]], {"default": "chunked"}],
                        "chunk_size": [["INT", {"default": 12}], {}],
                        "chunk_overlap": [["INT", {"default": 4}], {}],
                        "flow_scale": [["FLOAT", {"default": 1.0}], {}],
                        "model_cache": [["BOOLEAN", {"default": True}], {}],
                    }},
                    "output": ["IMAGE", "MASK", "INT", "INT"],
                    "output_name": ["IMAGE", "OUTPAINT_MASK", "output_width", "output_height"],
                    "output_is_list": [False, False, False, False],
                    "name": "ProPainterOutpaintOffload",
                    "display_name": "ProPainter Outpainting (offload / chunked)",
                }
            if node in (None, "ProPainterOutpaint"):
                oi["ProPainterOutpaint"] = {
                    "input": {"required": {
                        "image": [["IMAGE"], {}],
                        "width": [["INT", {"default": 640}], {}],
                        "height": [["INT", {"default": 360}], {}],
                        "width_scale": [["FLOAT", {"default": 1.0}], {}],
                        "height_scale": [["FLOAT", {"default": 1.0}], {}],
                        "mask_dilates": [["INT", {"default": 5}], {}],
                        "flow_mask_dilates": [["INT", {"default": 8}], {}],
                        "ref_stride": [["INT", {"default": 10}], {}],
                        "neighbor_length": [["INT", {"default": 10}], {}],
                        "subvideo_length": [["INT", {"default": 40}], {}],
                        "raft_iter": [["INT", {"default": 20}], {}],
                        "fp16": [[["enable", "disable"]], {"default": "enable"}],
                    }, "optional": {}},
                    "output": ["IMAGE", "MASK"], "output_name": ["IMAGE", "MASK"],
                    "output_is_list": [False, False],
                    "name": "ProPainterOutpaint",
                    "display_name": "ProPainter Outpaint",
                }
            if node in (None, "VHS_BatchManager"):
                oi["VHS_BatchManager"] = {
                    "input": {"required": {"frames_per_batch": [["INT", {"default": 40}], {}]}, "optional": {}},
                    "output": ["VHS_BatchManager"], "output_name": ["VHS_BatchManager"],
                    "output_is_list": [False],
                    "name": "VHS_BatchManager",
                    "display_name": "Meta Batch Manager",
                }
            if node in (None, "FILM VFI"):
                oi["FILM VFI"] = {
                    "input": {"required": {
                        "ckpt_name": [["film_net_fp32.pt"], {}],
                        "frames": [["IMAGE"], {}],
                        "clear_cache_after_n_frames": [["INT", {"default": 10}], {}],
                        "multiplier": [["INT", {"default": 2, "min": 2}], {}],
                    }, "optional": {}},
                    "output": ["IMAGE"], "output_name": ["IMAGE"],
                    "output_is_list": [False],
                    "name": "FILM VFI",
                    "display_name": "FILM VFI",
                }
            if node in (None, "SeedVR2LoadDiTModel") and not getattr(ARGS, "no_seedvr2_node", False):
                oi["SeedVR2LoadDiTModel"] = {
                    "input": {"required": {"model": [["seedvr2_ema_3b_fp8_e4m3fn.safetensors"], {}]}, "optional": {}},
                    "output": ["SEEDVR2_DIT"], "output_name": ["SEEDVR2_DIT"],
                    "output_is_list": [False],
                    "name": "SeedVR2LoadDiTModel",
                    "display_name": "SeedVR2 Load DiT Model",
                }
            if node in (None, "SeedVR2LoadVAEModel") and not getattr(ARGS, "no_seedvr2_node", False):
                oi["SeedVR2LoadVAEModel"] = {
                    "input": {"required": {"model": [["ema_vae_fp16.safetensors"], {}]}, "optional": {}},
                    "output": ["SEEDVR2_VAE"], "output_name": ["SEEDVR2_VAE"],
                    "output_is_list": [False],
                    "name": "SeedVR2LoadVAEModel",
                    "display_name": "SeedVR2 Load VAE Model",
                }
            if (
                node in (None, "SeedVR2VideoUpscalerOffload")
                and not getattr(ARGS, "no_seedvr2_node", False)
                and not getattr(ARGS, "no_offload_node", False)
            ):
                oi["SeedVR2VideoUpscalerOffload"] = {
                    "input": {"required": {
                        "image": [["IMAGE"], {}],
                        "dit": [["SEEDVR2_DIT"], {}],
                        "vae": [["SEEDVR2_VAE"], {}],
                        "seed": [["INT", {"default": 42}], {}],
                        "resolution": [["INT", {"default": 1080}], {}],
                        "max_resolution": [["INT", {"default": 1920}], {}],
                        "batch_size": [["INT", {"default": 5}], {}],
                        "uniform_batch_size": [["BOOLEAN", {"default": True}], {}],
                        "color_correction": [[["lab", "wavelet", "none"]], {"default": "lab"}],
                    }, "optional": {
                        "chunk_size": [["INT", {"default": 25}], {}],
                        "chunk_overlap": [["INT", {"default": 3}], {}],
                        "sharpen_strength": [["FLOAT", {"default": 0.20}], {}],
                        "sharpen_batch": [["INT", {"default": 8}], {}],
                        "keep_ram_uint8": [["BOOLEAN", {"default": True}], {}],
                    }},
                    "output": ["IMAGE"], "output_name": ["IMAGE"],
                    "output_is_list": [False],
                    "name": "SeedVR2VideoUpscalerOffload",
                    "display_name": "SeedVR2 Video Upscaler (offload / chunked)",
                }
            self._json(oi)
        elif u.path.startswith("/view"):
            q = parse_qs(u.query)
            name = (q.get("filename") or [""])[0]
            path = None
            with STATE["lock"]:
                for f in STATE["results"].values():
                    if f and os.path.basename(f) == name:
                        path = f
                        break
            if path is None and ARGS.seam_video and os.path.basename(ARGS.seam_video) == name:
                path = ARGS.seam_video
            if path is None:
                self.send_response(404)
                self.end_headers()
                return
            with open(path, "rb") as f:
                blob = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)
        else:
            self._json({})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", type=int, default=8188)
    ap.add_argument("--input-dir", default=".")
    ap.add_argument("--seam-video", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--fail-node", default=None)
    ap.add_argument("--crash-after", type=float, default=None)
    ap.add_argument("--drop-job", action="store_true")
    ap.add_argument("--batch-chunks", type=int, default=1)
    ap.add_argument("--fail-batch", type=int, default=None)
    ap.add_argument("--oom-max-width", type=int, default=None)
    ap.add_argument("--oom-node", default="FILM VFI")
    ap.add_argument("--vram-total-gb", type=float, default=8.0)
    ap.add_argument("--vram-free-gb", type=float, default=6.0)
    ap.add_argument("--no-offload-node", action="store_true")
    ap.add_argument("--no-seedvr2-node", action="store_true")
    a = ap.parse_args()
    ARGS = a
    ARGS.work_dir = a.work_dir or os.path.join(a.input_dir, "_mock_out")
    os.makedirs(ARGS.work_dir, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print("mock ComfyUI on", a.port, "input:", os.path.abspath(a.input_dir), flush=True)
    srv.serve_forever()
